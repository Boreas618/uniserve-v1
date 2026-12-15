//! Tests for a deployment's buffer-pool thread: `Completion::Fixed` delivery and
//! snapshot-plus-log replay reaching the predecessor's exact pool image at a handover boundary.

use std::sync::atomic::Ordering;

use storage::protocol::Key;
use storage::queue::Lane;
use storage::runtime::{
    Class, Completion, Context, Group, GroupId, Medium, Open, OwnerId, Page, Region, Request,
    RequestId, VERSIONS,
};
use storage::{QueueDescriptors, QueuePair};

use super::*;
use crate::buffer_pool::log;
use crate::buffer_pool::serde_image;

const DEPLOYMENT: &str = "deployment";

/// The deadlines of the pool's transfers and puts, in nanoseconds: far beyond every clock the
/// log-replay cases tell it, so no tick passes one.
const LIMITS: (u64, u64) = (60_000_000_000, 60_000_000_000);

/// The layout of an engine speaking the buffer pool's interface window up to `newest`: one
/// scheduler of two groups on memories of their own, whose KV class is paged in the arena region
/// `units` of four units of 64 bytes, with host copies in `host`; and a class of latents in
/// `latents`.
fn layout(newest: u32) -> Open {
    let region = |name: &str, tier, reserved, units| Region {
        name: name.to_owned(),
        tier,
        space: name.to_owned(),
        unit_bytes: 64,
        part_bytes: 64,
        reserved,
        units,
        limit: reserved + units,
        segments: Vec::new(),
        memory: String::new(),
    };
    let group = |id, memory: &str, slots| Group {
        id: GroupId(id),
        memory: memory.to_owned(),
        slots,
        regions: vec![vec![0], Vec::new()],
        receives: Vec::new(),
        parts: vec![vec![("host".to_owned(), 0)], vec![("host".to_owned(), 0)]],
    };

    Open {
        oldest: VERSIONS.oldest(),
        newest: Some(newest),
        epoch: 1,
        trial: false,
        regions: vec![
            region("units", Medium::Device, 0, 4),
            region("slots 0", Medium::Device, 1, 2),
            region("slots 1", Medium::Device, 1, 2),
            region("host", Medium::Host, 0, 4),
            region("latents", Medium::Host, 0, 4),
        ],
        classes: vec![
            Class {
                units: 1,
                host: Some((3, 1)),
                tensors: [1; 32],
                encoding: [0; 32],
                context: Some(Context::Appended { positions: 1 }),
                pages: vec![(64, 64)],
            },
            Class {
                units: 0,
                host: Some((4, 0)),
                tensors: [2; 32],
                encoding: [0; 32],
                context: None,
                pages: Vec::new(),
            },
        ],
        trajectory: 1,
        groups: vec![group(0, "g0", 1), group(1, "g1", 2)],
        schedulers: vec![vec![GroupId(0), GroupId(1)]],
    }
}

/// A deployment with one session opened at the current buffer pool interface version.
fn opened(version: u32) -> (Deployment, QueueId) {
    let mut hosted = Deployment::new(DEPLOYMENT, (1_000, 1_000), Duration::ZERO, None);
    let mut open = layout(version);
    open.oldest = version;
    open.newest = Some(version);
    let (client, opened, _descriptors) = hosted
        .open(DEPLOYMENT, &open)
        .expect("the pool admits the layout");
    assert_eq!(opened.version, Some(version));

    (hosted, (client, 0))
}

/// Carries `output`, as the pool produced it, to the deployment's queue pairs.
fn carry(hosted: &mut Deployment, output: Output) {
    let mut produced = Vec::new();
    let mut to = Carry {
        deployment: DEPLOYMENT,
        queues: &mut hosted.queues,
        gate: &mut hosted.gate,
        outstanding: &mut hosted.outstanding,
        refused: &mut hosted.refused,
        task_tokens: &mut hosted.task_tokens,
        produced: &mut produced,
    };
    assert!(to.carry(output).is_none());
}

/// The hot-lane completions written to queue pair `queue` and not yet read by its engine, in order.
fn written(hosted: &Deployment, queue: QueueId) -> Vec<Completion> {
    hosted.queues[&queue]
        .pending_hot
        .iter()
        .map(|record| {
            Completion::decode(record)
                .expect("a record of this build")
                .1
        })
        .collect()
}

/// A current-version session receives `Completion::Fixed` followed by `Completion::Freed` in order.
#[test]
fn fixity_reaches_a_current_version_session() {
    let pages = vec![Page {
        arena: 0,
        offset: 0,
        bytes: 64,
    }];

    let (mut hosted, queue) = opened(VERSIONS.newest());
    carry(
        &mut hosted,
        Output::Fixed {
            queue,
            pages: pages.clone(),
            fixed: true,
        },
    );
    carry(
        &mut hosted,
        Output::Freed {
            queue,
            pages: pages.clone(),
        },
    );

    let expected = vec![
        Completion::Fixed {
            pages: pages.clone(),
            fixed: true,
        },
        Completion::Freed { pages },
    ];
    assert_eq!(written(&hosted, queue), expected);
}

/// A current-version session preserves the target `arena` tag on `Completion::Upcall` records
/// without stripping it to an untagged upcall.
#[test]
fn upcall_preserves_arena_tag_on_current_version_session() {
    let (mut hosted, queue) = opened(VERSIONS.newest());
    carry(
        &mut hosted,
        Output::Completion {
            queue,
            id: RequestId(0),
            completion: Completion::Upcall {
                question: 9,
                migrate: false,
                demands: Vec::new(),
                held: None,
                arena: Some(1),
            },
        },
    );

    assert_eq!(
        written(&hosted, queue),
        vec![Completion::Upcall {
            question: 9,
            migrate: false,
            demands: Vec::new(),
            held: None,
            arena: Some(1),
        }]
    );
}

/// Multiple `Completion::Followed { done: false }` updates keep the request's `in_flight`
/// translation entry alive until the terminal `Completion::Followed { done: true }` arrives.
#[test]
fn streaming_follow_completions_keep_in_flight_mapping_until_done() {
    let (mut hosted, queue) = opened(VERSIONS.newest());
    let pool_id = RequestId(42);
    let engine_id = RequestId(7);
    hosted.gate.take(PoolGateInput::RestoreQueues {
        queues: vec![QueueRestore {
            queue,
            last_engine_id: [engine_id.0, 0],
            next_pool_id: pool_id.0 + 1,
            in_flight: vec![InFlightRecord {
                pool_id: pool_id.0,
                lane: QueueLane::Hot,
                engine_id,
                remaining: 1,
                finish_copy: None,
                set_target_arena: None,
            }],
            active_copies: Vec::new(),
            deferred_hot: Vec::new(),
        }],
        displaced: Vec::new(),
    });

    let page0 = Page {
        arena: 0,
        offset: 0,
        bytes: 64,
    };
    let page1 = Page {
        arena: 0,
        offset: 64,
        bytes: 64,
    };
    carry(
        &mut hosted,
        Output::Completion {
            queue,
            id: pool_id,
            completion: Completion::Followed {
                blocks: vec![(0, 0)],
                pages: vec![page0],
                done: false,
            },
        },
    );
    assert!(
        hosted
            .gate
            .queue_snapshot(queue)
            .unwrap()
            .in_flight
            .iter()
            .any(|entry| entry.pool_id == pool_id.0),
        "intermediate Followed(done=false) must keep in_flight translation alive"
    );

    carry(
        &mut hosted,
        Output::Completion {
            queue,
            id: pool_id,
            completion: Completion::Followed {
                blocks: vec![(0, 1)],
                pages: vec![page1],
                done: true,
            },
        },
    );
    assert!(
        !hosted
            .gate
            .queue_snapshot(queue)
            .unwrap()
            .in_flight
            .iter()
            .any(|entry| entry.pool_id == pool_id.0),
        "terminal Followed(done=true) must retire in_flight translation"
    );

    let decoded: Vec<(RequestId, Completion)> = hosted.queues[&queue]
        .pending_hot
        .iter()
        .map(|record| Completion::decode(record).unwrap())
        .collect();
    assert_eq!(decoded.len(), 2);
    assert_eq!(decoded[0].0, engine_id);
    assert_eq!(decoded[1].0, engine_id);
}

/// A queue pair handed over by a build that states no version beside it (one that spoke version
/// 16 alone) goes on in version 16.
#[test]
fn a_queue_pair_handed_over_without_its_version_goes_on_in_version_16() {
    #[derive(Serialize)]
    struct Unversioned {
        queue: QueueId,
        completed: Vec<(GroupId, u64, u64)>,
        pending: Vec<Vec<u8>>,
        broken: bool,
    }

    let bytes = rmp_serde::to_vec(&Unversioned {
        queue: (1, 0),
        completed: vec![(GroupId(0), 0, 0)],
        pending: Vec::new(),
        broken: false,
    })
    .unwrap();
    let handed: QueueState = rmp_serde::from_slice(&bytes).unwrap();

    assert_eq!(handed.version, 16);
}

/// One group's session over a KV arena of four units and a slot-row region of two.
fn log_layout() -> Open {
    let region = |name: &str, reserved, units| Region {
        name: name.into(),
        tier: Medium::Device,
        space: name.into(),
        unit_bytes: 64,
        part_bytes: 64,
        reserved,
        units,
        limit: units + reserved,
        segments: Vec::new(),
        memory: String::new(),
    };
    Open {
        oldest: VERSIONS.oldest(),
        newest: Some(VERSIONS.newest()),
        epoch: 0,
        trial: false,
        regions: vec![region("units", 0, 4), region("rows", 1, 2)],
        classes: vec![Class {
            units: 1,
            host: None,
            tensors: [0; 32],
            encoding: [0; 32],
            context: Some(Context::Appended { positions: 64 }),
            pages: vec![(64, 64)],
        }],
        trajectory: 0,
        groups: vec![Group {
            id: GroupId(0),
            memory: "gpu0".into(),
            slots: 1,
            regions: vec![vec![0]],
            receives: Vec::new(),
            parts: Vec::new(),
        }],
        schedulers: vec![vec![GroupId(0)]],
    }
}

/// The engine's end of the session's one queue pair.
struct Engine {
    pair: QueuePair,
    completed: usize,
}

impl Engine {
    fn submit(&mut self, number: u64, request: Request) {
        let lane = match request {
            Request::List | Request::Evict { .. } => Lane::Cold,
            _ => Lane::Hot,
        };
        self.submit_on(lane, number, request);
    }

    fn submit_on(&mut self, lane: Lane, number: u64, request: Request) {
        let mut record = Vec::new();
        request.encode(RequestId(number), &mut record);
        assert!(self.pair.submit_on(lane, &record).unwrap());
    }

    /// The next completion the pool wrote (strictly prioritizing `Lane::Hot` over `Lane::Cold`);
    /// the pool's turns ran before it is read.
    fn completion(&mut self) -> (RequestId, Completion) {
        self.completion_with_lane().1
    }

    fn completion_with_lane(&mut self) -> (Lane, (RequestId, Completion)) {
        let mut record = Vec::new();
        let lane = self
            .pair
            .next_completion_prioritized(&mut record)
            .unwrap()
            .expect("no completion was written");
        (lane, Completion::decode(&record).unwrap())
    }

    /// The question the pool asked the allocator, under request number 0.
    fn question(&mut self) -> u64 {
        match self.completion() {
            (RequestId(0), Completion::Upcall { question, .. }) => question,
            other => panic!("the pool wrote {other:?}"),
        }
    }

    /// The workers completed the group's batch `batch`.
    fn complete(&mut self, batch: u64) {
        self.pair
            .register(self.completed)
            .store(batch, Ordering::Release);
        self.pair.notify_registers();
    }
}

/// Opens the session; returns the engine's end.
fn open(hosted: &mut Deployment) -> Engine {
    let (_, opened, descriptors) = hosted.open(DEPLOYMENT, &log_layout()).unwrap();
    let mut descriptors = descriptors.into_iter();
    let pair = QueuePair::open(QueueDescriptors::take(&mut descriptors).unwrap(), true).unwrap();
    Engine {
        pair,
        completed: opened.registers[0].completed[0] as usize,
    }
}

/// The pool's thread turns with the clock at `now` until a turn finds no work.
fn settle(hosted: &mut Deployment, now: u64) {
    loop {
        let (busy, _) = hosted.turn(DEPLOYMENT, now);
        let _ = hosted.deliver(DEPLOYMENT);
        if !busy {
            return;
        }
    }
}

/// The snapshot of `hosted`'s pool a successor of this build restores: its image in the newest
/// format, from which its log goes on ([`Deployment::snapshot`]).
fn newest_snapshot(hosted: &mut Deployment) -> Vec<u8> {
    let mut notices = Vec::new();
    hosted
        .snapshot(
            DEPLOYMENT,
            crate::buffer_pool::FORMATS.newest(),
            &mut notices,
        )
        .unwrap()
        .expect("the newest image format states every pool")
}

fn image(pool: &crate::buffer_pool::BufferPool) -> Vec<u8> {
    serde_image::to_newest(pool).unwrap()
}

/// The successor that restores the snapshot and replays the log's batches holds the predecessor's
/// pool at the boundary, image for image: the ledger's answered and unanswered questions, a commit
/// that waited for its batch, and the clock of a tick no input followed.
#[test]
fn a_snapshot_and_its_log_reach_the_pool_at_the_boundary() {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::ZERO, None);
    let mut engine = open(&mut hosted);
    engine.submit(
        1,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    engine.submit(
        2,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 64)])],
        },
    );
    settle(&mut hosted, 10);
    assert_eq!(
        engine.completion(),
        (RequestId(1), Completion::Attached { slot: 1 })
    );
    let first = engine.question();

    // The snapshot holds the first question open.
    let snapshot = newest_snapshot(&mut hosted);

    let answer = |question, offset| Request::Reply {
        question,
        offsets: vec![Some(offset)],
        moves: Vec::new(),
    };
    engine.submit(3, answer(first, 0));
    settle(&mut hosted, 20);
    assert!(matches!(
        engine.completion(),
        (RequestId(2), Completion::Place { .. })
    ));
    engine.submit(
        4,
        Request::Commit {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            key: Key([7; 32]),
            tokens: 64,
            after: vec![(GroupId(0), 2)],
        },
    );
    engine.submit(
        5,
        Request::Grow {
            group: GroupId(0),
            stamp: 2,
            items: vec![(OwnerId(1), vec![(0, 128)])],
        },
    );
    settle(&mut hosted, 30);
    let second = engine.question();
    // A batch of the log taken while the pool serves.
    let batch = hosted.take_log();
    assert!(!batch.is_empty());

    // The commit takes effect at its batch; the second question stays unanswered.
    engine.complete(2);
    settle(&mut hosted, 40);
    assert_eq!(engine.completion(), (RequestId(4), Completion::Committed));
    // The pool is told the time, and no input follows before the boundary.
    settle(&mut hosted, 50);
    assert_eq!(hosted.pool.now(), 50);
    let rest = hosted.close_log(DEPLOYMENT).unwrap();

    let (mut pool, mut held) = log::restore(&snapshot, LIMITS).unwrap();
    log::replay(&mut pool, &mut held, &batch).unwrap();
    log::replay(&mut pool, &mut held, &rest).unwrap();
    assert_eq!(pool.now(), 50);
    assert!(
        image(&pool) == image(&hosted.pool),
        "the replayed pool differs from the predecessor's"
    );

    // The successor answers the question the predecessor left open, as the predecessor would.
    let mut reply = Vec::new();
    answer(second, 64).encode(RequestId(6), &mut reply);
    let queue = (1, 0);
    let input = crate::buffer_pool::trace::Input::Request(queue, usize::MAX, reply);
    log::apply(&mut pool, &mut held, &input).unwrap();
    let placed = std::iter::from_fn(|| pool.next_completion()).any(|(_, id, completion)| {
        id == RequestId(5) && matches!(completion, Completion::Place { .. })
    });
    assert!(
        placed,
        "the successor's pool did not place the page the open question asked"
    );
}

/// No boundary is placed on a pool no snapshot started a log of.
#[test]
fn a_log_closes_only_after_a_snapshot() {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::ZERO, None);
    assert!(hosted.close_log(DEPLOYMENT).is_err());
    newest_snapshot(&mut hosted);
    hosted.close_log(DEPLOYMENT).unwrap();
    // A closed log records no more: the next boundary needs a snapshot of its own.
    assert!(hosted.close_log(DEPLOYMENT).is_err());
}

/// Generates `count` distinct deterministic keys for batch maintenance tests.
fn keys(count: usize, seed: u8) -> Vec<Key> {
    (0..count)
        .map(|i| {
            let mut bytes = [0_u8; 32];
            bytes[0] = seed;
            bytes[1..9].copy_from_slice(&(i as u64).to_le_bytes());
            Key(bytes)
        })
        .collect()
}

/// A cold-lane maintenance request (`Request::Evict`) spans multiple turns under a zero-slice
/// budget (`step_maintenance(1)` per turn), keeps the polling loop busy (`busy == true`,
/// `arm_queues() == false`, `is_quiet() == false`), lets interleaved `Lane::Hot` online requests
/// (`Attach`, `Detach`) complete in O(1) on `Lane::Hot` ahead of maintenance, and delivers
/// `Completion::Evicted` on `Lane::Cold`.
#[test]
fn bounded_maintenance_yields_between_turns_and_interleaves_online_requests() {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::ZERO, None);
    let mut engine = open(&mut hosted);

    // Submit a 3-key cold Evict (takes 3 single-entry turns under `Duration::ZERO`) alongside a
    // hot Attach.
    engine.submit(1, Request::Evict { keys: keys(3, 1) });
    engine.submit(
        2,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );

    // Turn 1: under `Duration::ZERO`, hot Attach drains immediately on `Lane::Hot` and yields
    // before admitting cold Evict.
    let (busy, _) = hosted.turn(DEPLOYMENT, 10);
    assert!(busy);
    assert_eq!(
        engine.completion_with_lane(),
        (Lane::Hot, (RequestId(2), Completion::Attached { slot: 1 }))
    );

    // Turn 2: hot lane is empty so cold Evict is admitted, advances 1 key, and yields.
    let (busy, _) = hosted.turn(DEPLOYMENT, 15);
    assert!(busy, "pending maintenance must keep polling thread awake");
    assert!(hosted.pool.has_pending_maintenance());
    assert!(!hosted.arm_queues());
    assert!(!hosted.is_quiet(DEPLOYMENT, &BTreeSet::new()));
    let mut probe = Vec::new();
    assert!(
        engine
            .pair
            .next_completion_prioritized(&mut probe)
            .unwrap()
            .is_none(),
        "Evict must not finish in a single bounded slice"
    );

    // Turn 3: a newly arriving hot Detach still interleaves ahead of Evict's next slice.
    engine.submit(
        3,
        Request::Detach {
            owner: OwnerId(1),
            after: Vec::new(),
        },
    );
    let (busy, _) = hosted.turn(DEPLOYMENT, 20);
    assert!(busy);
    assert!(hosted.pool.has_pending_maintenance());
    assert_eq!(
        engine.completion_with_lane(),
        (Lane::Hot, (RequestId(3), Completion::Done))
    );

    // Turn 4: final key completes Evict, quiesces maintenance, and emits Evicted on `Lane::Cold`.
    let (busy, _) = hosted.turn(DEPLOYMENT, 30);
    assert!(!busy);
    assert!(!hosted.pool.has_pending_maintenance());
    assert!(hosted.is_quiet(DEPLOYMENT, &BTreeSet::new()));
    assert_eq!(
        engine.completion_with_lane(),
        (
            Lane::Cold,
            (RequestId(1), Completion::Evicted { keys: Vec::new() })
        )
    );
}

/// Taking a switchover snapshot drains any mid-flight bounded maintenance first so `snapshot()`
/// succeeds cleanly, and while the switchover log records (`watching() == true`), subsequent
/// maintenance continues executing on the exact same segmented path (`budget = 0` + recorded
/// `Input::StepMaintenance` slices) so `log::replay` reproduces the exact predecessor image.
#[test]
fn snapshot_drains_pending_maintenance_and_keeps_log_replay_identical() {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::ZERO, None);
    let mut engine = open(&mut hosted);

    engine.submit(1, Request::Evict { keys: keys(3, 2) });
    let (busy, _) = hosted.turn(DEPLOYMENT, 10);
    assert!(busy);
    assert!(hosted.pool.has_pending_maintenance());

    // Snapshot drains the remaining slices before serializing and starting the switchover log.
    let snapshot = newest_snapshot(&mut hosted);
    assert!(!hosted.pool.has_pending_maintenance());
    let (busy, _) = hosted.turn(DEPLOYMENT, 15);
    assert!(!busy);
    assert_eq!(
        engine.completion_with_lane(),
        (
            Lane::Cold,
            (RequestId(1), Completion::Evicted { keys: Vec::new() })
        )
    );

    // While the switchover log is recording, a cold Evict and hot Attach still execute on the
    // unified segmented path under `Duration::ZERO`: Turn 1 serves hot Attach on `Lane::Hot`,
    // Turn 2 admits cold Evict with `budget = 0` and steps 1 slice before yielding, subsequent
    // turns finish via recorded `Input::StepMaintenance` slices, and `log::replay` reproduces the
    // exact predecessor pool image.
    engine.submit(2, Request::Evict { keys: keys(3, 3) });
    engine.submit(
        3,
        Request::Attach {
            owner: OwnerId(2),
            group: GroupId(0),
        },
    );
    let (busy, _) = hosted.turn(DEPLOYMENT, 20);
    assert!(busy);
    assert_eq!(
        engine.completion_with_lane(),
        (Lane::Hot, (RequestId(3), Completion::Attached { slot: 1 }))
    );

    let (busy, _) = hosted.turn(DEPLOYMENT, 22);
    assert!(busy);
    assert!(
        hosted.pool.has_pending_maintenance(),
        "watching cold Evict must remain segmented rather than running synchronously"
    );

    settle(&mut hosted, 25);
    assert!(!hosted.pool.has_pending_maintenance());
    assert_eq!(
        engine.completion_with_lane(),
        (
            Lane::Cold,
            (RequestId(2), Completion::Evicted { keys: Vec::new() })
        )
    );

    let rest = hosted.close_log(DEPLOYMENT).unwrap();
    let (mut pool, mut held) = log::restore(&snapshot, LIMITS).unwrap();
    log::replay(&mut pool, &mut held, &rest).unwrap();
    assert!(
        image(&pool) == image(&hosted.pool),
        "replayed pool after segmented maintenance differs from predecessor"
    );
}

/// Closing a session with cached blocks enqueues maintenance in O(1) (`budget = 0`), drains across
/// turns under `Duration::ZERO`, serves sibling sessions' `Lane::Hot` online requests immediately
/// on subsequent turns while hiding closed-region blocks, and executes the exact same segmented
/// drain under `watching() == true` so switchover log replay reproduces the exact predecessor
/// image.
#[test]
fn bounded_close_drains_across_turns_interleaves_online_requests_and_keeps_replay_identical() {
    let custom_layout = |epoch: u64, kv_name: &str, rows_name: &str, units: u32| -> Open {
        let mut open = log_layout();
        open.epoch = epoch;
        open.regions[0].name = kv_name.into();
        open.regions[0].space = kv_name.into();
        open.regions[0].units = units;
        open.regions[0].limit = units;
        open.regions[1].name = rows_name.into();
        open.regions[1].space = rows_name.into();
        open.classes[0].context = Some(Context::Appended { positions: 1 });
        open
    };
    let open_with = |hosted: &mut Deployment, layout: &Open| -> (ClientId, Engine) {
        let (client, opened, descriptors) = hosted.open(DEPLOYMENT, layout).unwrap();
        let mut descriptors = descriptors.into_iter();
        let pair =
            QueuePair::open(QueueDescriptors::take(&mut descriptors).unwrap(), true).unwrap();
        let completed = opened.registers[0].completed[0] as usize;
        (client, Engine { pair, completed })
    };
    let populate_blocks =
        |hosted: &mut Deployment, engine: &mut Engine, count: u32, key_tag: u8| {
            let mut req = 1u64;
            let mut next = || {
                let n = req;
                req += 1;
                n
            };
            engine.submit(
                next(),
                Request::Attach {
                    owner: OwnerId(1),
                    group: GroupId(0),
                },
            );
            settle(hosted, 10);
            assert!(matches!(
                engine.completion(),
                (_, Completion::Attached { .. })
            ));
            engine.submit(
                next(),
                Request::Grow {
                    group: GroupId(0),
                    stamp: 1,
                    items: vec![(OwnerId(1), vec![(0, count)])],
                },
            );
            settle(hosted, 20);
            let q = engine.question();
            let offsets: Vec<Option<u64>> = (0..count).map(|i| Some(u64::from(i) * 64)).collect();
            engine.submit(
                next(),
                Request::Reply {
                    question: q,
                    offsets,
                    moves: Vec::new(),
                },
            );
            settle(hosted, 30);
            assert!(matches!(engine.completion(), (_, Completion::Place { .. })));
            let batch_keys = keys(count as usize, key_tag);
            for (pos, k) in batch_keys.into_iter().enumerate() {
                engine.submit(
                    next(),
                    Request::Commit {
                        owner: OwnerId(1),
                        class: 0,
                        at: pos as u32,
                        key: k,
                        tokens: 16,
                        after: Vec::new(),
                    },
                );
                if pos % 64 == 63 || pos + 1 == count as usize {
                    settle(hosted, 40);
                    let mut record = Vec::new();
                    while engine.pair.next_completion(&mut record).unwrap() {}
                }
            }
            engine.submit(
                next(),
                Request::Detach {
                    owner: OwnerId(1),
                    after: Vec::new(),
                },
            );
            settle(hosted, 50);
            let mut record = Vec::new();
            while engine.pair.next_completion(&mut record).unwrap() {}
        };

    let block_count = 4u32;
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::ZERO, None);
    let (client1, mut engine1) = open_with(
        &mut hosted,
        &custom_layout(1, "kv-e1", "rows-e1", block_count),
    );
    populate_blocks(&mut hosted, &mut engine1, block_count, 0x11);

    let (_client2, mut engine2) = open_with(&mut hosted, &custom_layout(2, "kv-e2", "rows-e2", 16));

    // Close session 1 while not watching: enqueues region drain in O(1) (`budget = 0`) so the
    // polling thread stays awake and serves sibling session 2 immediately.
    let (closed, _) = hosted.close(DEPLOYMENT, client1);
    assert!(closed);
    assert!(hosted.pool.has_pending_maintenance());
    assert!(!hosted.arm_queues());
    assert!(!hosted.is_quiet(DEPLOYMENT, &BTreeSet::new()));

    // Sibling session 2 submits Attach + Pin (for closed session 1 keys) + Detach mid-drain.
    let closed_keys = keys(block_count as usize, 0x11);
    engine2.submit(
        1,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    engine2.submit(
        2,
        Request::Pin {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            keys: vec![closed_keys[0], closed_keys[block_count as usize - 1]],
        },
    );
    engine2.submit(
        3,
        Request::Detach {
            owner: OwnerId(1),
            after: Vec::new(),
        },
    );

    // With `maintenance_slice == Duration::ZERO`, each turn serves one hot round-robin sweep and
    // advances one maintenance block without stalling or looping infinitely.
    let (busy, _) = hosted.turn(DEPLOYMENT, 60);
    assert!(busy);
    assert!(hosted.pool.has_pending_maintenance());
    assert_eq!(
        engine2.completion(),
        (RequestId(1), Completion::Attached { slot: 1 })
    );

    let (busy, _) = hosted.turn(DEPLOYMENT, 61);
    assert!(busy);
    assert!(hosted.pool.has_pending_maintenance());
    match engine2.completion() {
        (RequestId(2), Completion::Pinned { blocks, .. }) => {
            assert!(
                blocks.is_empty(),
                "closed session 1 blocks must be immediately invisible to sibling session 2"
            );
        }
        other => panic!("expected empty Pinned completion, got {other:?}"),
    }

    let (busy, _) = hosted.turn(DEPLOYMENT, 62);
    assert!(busy);
    assert!(hosted.pool.has_pending_maintenance());
    assert_eq!(engine2.completion(), (RequestId(3), Completion::Done));

    // Subsequent turns finish draining the remaining blocks cleanly.
    settle(&mut hosted, 70);
    assert!(!hosted.pool.has_pending_maintenance());
    assert!(hosted.is_quiet(DEPLOYMENT, &BTreeSet::new()));

    // Take a snapshot (enters `watching() == true`) and verify closing a session STILL enqueues
    // bounded maintenance (`budget = 0`), interleaves sibling online traffic mid-drain, drains
    // across recorded `StepMaintenance` turns, and replays to the exact predecessor pool image.
    let snapshot = newest_snapshot(&mut hosted);
    let watch_blocks = 4u32;
    let (client3, mut engine3) = open_with(
        &mut hosted,
        &custom_layout(3, "kv-e3", "rows-e3", watch_blocks),
    );
    populate_blocks(&mut hosted, &mut engine3, watch_blocks, 0x33);
    let (closed3, _) = hosted.close(DEPLOYMENT, client3);
    assert!(closed3);
    assert!(
        hosted.pool.has_pending_maintenance(),
        "watching close must use the unified segmented drain path"
    );

    // Interleave a hot sibling Attach + Pin (closed keys invisible) + Detach mid-drain while
    // recording.
    let closed3_keys = keys(watch_blocks as usize, 0x33);
    engine2.submit(
        4,
        Request::Attach {
            owner: OwnerId(2),
            group: GroupId(0),
        },
    );
    engine2.submit(
        5,
        Request::Pin {
            owner: OwnerId(2),
            class: 0,
            at: 0,
            keys: vec![closed3_keys[0], closed3_keys[watch_blocks as usize - 1]],
        },
    );
    engine2.submit(
        6,
        Request::Detach {
            owner: OwnerId(2),
            after: Vec::new(),
        },
    );
    let (busy, _) = hosted.turn(DEPLOYMENT, 80);
    assert!(busy);
    assert!(hosted.pool.has_pending_maintenance());
    assert_eq!(
        engine2.completion(),
        (RequestId(4), Completion::Attached { slot: 1 })
    );
    let (busy, _) = hosted.turn(DEPLOYMENT, 81);
    assert!(busy);
    assert!(hosted.pool.has_pending_maintenance());
    match engine2.completion() {
        (RequestId(5), Completion::Pinned { blocks, .. }) => {
            assert!(
                blocks.is_empty(),
                "closed session 3 blocks must remain invisible during watched segmented drain"
            );
        }
        other => panic!("expected empty Pinned completion, got {other:?}"),
    }
    let (busy, _) = hosted.turn(DEPLOYMENT, 82);
    assert!(busy);
    assert_eq!(engine2.completion(), (RequestId(6), Completion::Done));

    settle(&mut hosted, 90);
    assert!(!hosted.pool.has_pending_maintenance());

    let rest = hosted.close_log(DEPLOYMENT).unwrap();
    let (mut pool, mut held) = log::restore(&snapshot, LIMITS).unwrap();
    log::replay(&mut pool, &mut held, &rest).unwrap();
    assert!(
        image(&pool) == image(&hosted.pool),
        "replayed pool after segmented watching close differs from predecessor"
    );
}

/// Bulk cold maintenance submissions (`List`, `Evict`) on `Lane::Cold` never block `Lane::Hot`
/// step requests: hot requests drain strictly before cold ones, `Lane::Cold` serves at most one
/// request per turn, and completions route to their respective rings (`HotComp` vs `ColdComp`).
#[test]
fn dual_lane_isolates_cold_maintenance_from_hot_requests_and_completions() {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::from_millis(10), None);
    let mut engine = open(&mut hosted);

    // Enqueue 3 cold maintenance requests first, then 2 hot step requests.
    engine.submit(1, Request::List);
    engine.submit(2, Request::Evict { keys: keys(2, 9) });
    engine.submit(3, Request::List);
    engine.submit(
        4,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    engine.submit(
        5,
        Request::Detach {
            owner: OwnerId(1),
            after: Vec::new(),
        },
    );

    // Turn 1: drains BOTH hot requests ahead of all 3 cold requests, plus takes at most 1 cold
    // request (`List` #1).
    let (busy, _) = hosted.turn(DEPLOYMENT, 10);
    assert!(busy);
    assert_eq!(
        engine.completion_with_lane(),
        (Lane::Hot, (RequestId(4), Completion::Attached { slot: 1 }))
    );
    assert_eq!(
        engine.completion_with_lane(),
        (Lane::Hot, (RequestId(5), Completion::Done))
    );
    assert_eq!(
        engine.completion_with_lane(),
        (
            Lane::Cold,
            (RequestId(1), Completion::Listing { keys: Vec::new() })
        )
    );
    let mut probe = Vec::new();
    assert!(
        engine
            .pair
            .next_completion_prioritized(&mut probe)
            .unwrap()
            .is_none(),
        "only one cold request should be admitted per turn"
    );

    // Subsequent turns drain remaining cold requests #2 and #3 on `Lane::Cold`.
    settle(&mut hosted, 20);
    assert_eq!(
        engine.completion_with_lane(),
        (
            Lane::Cold,
            (RequestId(2), Completion::Evicted { keys: Vec::new() })
        )
    );
    assert_eq!(
        engine.completion_with_lane(),
        (
            Lane::Cold,
            (RequestId(3), Completion::Listing { keys: Vec::new() })
        )
    );

    // Non-monotonic RequestId on `Lane::Cold` is refused on `Lane::Cold` (R1 per-lane check)
    // without disturbing `Lane::Hot`.
    engine.submit(2, Request::List);
    settle(&mut hosted, 30);
    assert_eq!(
        engine.completion_with_lane(),
        (
            Lane::Cold,
            (
                RequestId(2),
                Completion::Refused {
                    cause: Cause::Request,
                }
            )
        )
    );
}

/// Multi-class layouts sharing one host region pass each class's exact `Context::Appended`
/// block token count into `Notice::StartTask` (even across handover `Boundary`/`take_over`),
/// leave `task_tokens` clean after start or refusal, and clean `host_units` on synchronous
/// `retire_region`.
#[test]
fn shared_host_region_prefetch_uses_exact_class_tokens_and_retire_clears_host_units() {
    let region = |name: &str, tier, reserved, units| Region {
        name: name.to_owned(),
        tier,
        space: name.to_owned(),
        unit_bytes: 64,
        part_bytes: 64,
        reserved,
        units,
        limit: reserved + units,
        segments: Vec::new(),
        memory: String::new(),
    };
    let open_spec = Open {
        oldest: VERSIONS.oldest(),
        newest: Some(VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: vec![
            region("units", Medium::Device, 0, 4),
            region("slots", Medium::Device, 1, 2),
            region("shared-host", Medium::Host, 0, 8),
        ],
        classes: vec![
            Class {
                units: 1,
                host: Some((2, 1)),
                tensors: [1; 32],
                encoding: [0; 32],
                context: Some(Context::Appended { positions: 16 }),
                pages: vec![(64, 64)],
            },
            Class {
                units: 1,
                host: Some((2, 1)),
                tensors: [2; 32],
                encoding: [0; 32],
                context: Some(Context::Overwritten),
                pages: vec![(64, 64)],
            },
            Class {
                units: 1,
                host: Some((2, 1)),
                tensors: [3; 32],
                encoding: [0; 32],
                context: Some(Context::Appended { positions: 128 }),
                pages: vec![(64, 64)],
            },
        ],
        trajectory: 1,
        groups: vec![Group {
            id: GroupId(0),
            memory: "gpu0".into(),
            slots: 1,
            regions: vec![vec![0], vec![0], vec![0]],
            receives: Vec::new(),
            parts: vec![
                vec![("shared-host".into(), 0)],
                vec![("shared-host".into(), 0)],
                vec![("shared-host".into(), 0)],
            ],
        }],
        schedulers: vec![vec![GroupId(0)]],
    };

    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::from_millis(10), None);
    let (client, opened, descriptors) = hosted.open(DEPLOYMENT, &open_spec).unwrap();
    let mut descriptors = descriptors.into_iter();
    let pair = QueuePair::open(QueueDescriptors::take(&mut descriptors).unwrap(), true).unwrap();
    let mut engine = Engine {
        pair,
        completed: opened.registers[0].completed[0] as usize,
    };
    assert_eq!(
        hosted.segments(DEPLOYMENT, "shared-host", None, 1).unwrap(),
        (Vec::new(), Some(8), 0)
    );

    let k = keys(5, 0x51);
    let run_prefetch =
        |dep: &mut Deployment, eng: &mut Engine, id: u64, class: u8, key: Key| -> u16 {
            eng.submit(
                id,
                Request::Prefetch {
                    group: GroupId(0),
                    class,
                    units: 0,
                    keys: vec![key],
                    deadline: 1_000_000,
                },
            );
            let (_, notices) = dep.turn(DEPLOYMENT, 10);
            let (task, tokens) = notices
                .into_iter()
                .find_map(|notice| match notice {
                    Notice::StartTask { task, copies, .. } => {
                        assert_eq!(copies.len(), 1);
                        Some((task, copies[0].tokens))
                    }
                    _ => None,
                })
                .expect("expected StartTask notice for Prefetch");
            assert!(
                dep.task_tokens.is_empty(),
                "task_tokens must be consumed once StartTask is emitted"
            );
            dep.ended(DEPLOYMENT, task, false);
            settle(dep, 20);
            assert_eq!(
                eng.completion(),
                (RequestId(id), Completion::Prefetched { found: 0 })
            );
            tokens
        };

    // Class 0 (16), Class 1 (Overwritten -> 0), and Class 2 (128) all share "shared-host" without
    // clobbering one another's token count.
    assert_eq!(run_prefetch(&mut hosted, &mut engine, 1, 0, k[0]), 16);
    assert_eq!(run_prefetch(&mut hosted, &mut engine, 2, 1, k[1]), 0);
    assert_eq!(run_prefetch(&mut hosted, &mut engine, 3, 2, k[2]), 128);

    // Refused Prefetch must not leak `task_tokens`.
    engine.submit(
        4,
        Request::Prefetch {
            group: GroupId(1),
            class: 0,
            units: 0,
            keys: vec![k[3]],
            deadline: 1_000_000,
        },
    );
    settle(&mut hosted, 30);
    assert_eq!(
        engine.completion(),
        (
            RequestId(4),
            Completion::Refused {
                cause: Cause::Group,
            }
        )
    );
    assert!(hosted.task_tokens.is_empty());

    // Handover preserves `session_class_tokens` so successor prefetches keep exact tokens.
    let snapshot = newest_snapshot(&mut hosted);
    let mut handed_fds = Vec::new();
    let mut notices = Vec::new();
    let boundary = hosted
        .boundary(DEPLOYMENT, &mut handed_fds, &mut notices)
        .unwrap();
    let restored = log::restore(&snapshot, LIMITS).unwrap();
    let mut successor = Deployment::take_over(
        DEPLOYMENT,
        restored,
        boundary,
        &mut handed_fds.into_iter(),
        LIMITS,
        Duration::from_millis(10),
    )
    .unwrap();
    assert_eq!(run_prefetch(&mut successor, &mut engine, 5, 0, k[3]), 16);
    assert_eq!(run_prefetch(&mut successor, &mut engine, 6, 2, k[4]), 128);

    // Handover preserves live host units via `BufferPool::host_units_of`.
    assert_eq!(
        successor
            .segments(DEPLOYMENT, "shared-host", None, 1)
            .unwrap(),
        (Vec::new(), Some(8), 0)
    );
    // Closing the session and retiring the host region synchronously clears live host units.
    let (closed, _) = successor.close(DEPLOYMENT, client);
    assert!(closed);
    settle(&mut successor, 40);
    assert!(successor.retire_region(DEPLOYMENT, "shared-host").0);
    assert_eq!(
        successor
            .segments(DEPLOYMENT, "shared-host", None, 1)
            .unwrap(),
        (Vec::new(), None, 0),
        "synchronous retire_region must stop reporting retired host region units"
    );
}

/// After a hot-over-cold reorder forces `pool_id > engine_id`, multi-item `Request::Grow` keeps
/// its `in_flight` mapping across every `Place`/`Shortage` completion (including across a
/// handover `Boundary`/`take_over`), refused `Grow` clears immediately, and empty `Grow` never
/// leaks `in_flight` whether admitted or refused.
#[test]
fn multi_item_grow_and_empty_grow_after_hot_over_cold_reorder_preserve_wire_ids_across_boundary() {
    let mut spec = log_layout();
    // 3 slot units in region 1 ("rows") so 3 owners can attach concurrently in Group 0.
    spec.regions[1].units = 3;
    spec.regions[1].limit = 4;

    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::from_millis(10), None);
    let (client, opened, descriptors) = hosted.open(DEPLOYMENT, &spec).unwrap();
    let queue = (client, 0);
    let mut descriptors = descriptors.into_iter();
    let pair = QueuePair::open(QueueDescriptors::take(&mut descriptors).unwrap(), true).unwrap();
    let mut engine = Engine {
        pair,
        completed: opened.registers[0].completed[0] as usize,
    };

    // Force `pool_id > engine_id` by submitting Cold #1 before Hot #2..#4.
    engine.submit(1, Request::List);
    for owner in 1..=3u64 {
        engine.submit(
            owner + 1,
            Request::Attach {
                owner: OwnerId(owner),
                group: GroupId(0),
            },
        );
    }
    settle(&mut hosted, 10);
    for owner in 1..=3u64 {
        assert_eq!(
            engine.completion_with_lane(),
            (
                Lane::Hot,
                (
                    RequestId(owner + 1),
                    Completion::Attached { slot: owner as u32 }
                )
            )
        );
    }
    assert_eq!(
        engine.completion_with_lane(),
        (
            Lane::Cold,
            (RequestId(1), Completion::Listing { keys: Vec::new() })
        )
    );
    // `pool_id` for Cold #1 was 5, so `next_pool_id == 6 > last_engine_id[Hot] == 4`.
    let snap = hosted.gate.queue_snapshot(queue).unwrap();
    assert!(snap.next_pool_id > 5);
    assert!(snap.in_flight.is_empty());

    // 1) Empty `Grow` with valid group emits 0 completions and must not leak `in_flight`.
    engine.submit(
        5,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: Vec::new(),
        },
    );
    settle(&mut hosted, 20);
    let mut probe = Vec::new();
    assert!(
        engine
            .pair
            .next_completion_prioritized(&mut probe)
            .unwrap()
            .is_none()
    );
    assert!(
        hosted
            .gate
            .queue_snapshot(queue)
            .unwrap()
            .in_flight
            .is_empty()
    );

    // 2) Empty `Grow` with invalid group returns `Refused` with exact wire `RequestId(6)` and
    // leaves `in_flight` empty.
    engine.submit(
        6,
        Request::Grow {
            group: GroupId(1),
            stamp: 1,
            items: Vec::new(),
        },
    );
    settle(&mut hosted, 30);
    assert_eq!(
        engine.completion_with_lane(),
        (
            Lane::Hot,
            (
                RequestId(6),
                Completion::Refused {
                    cause: Cause::Group,
                }
            )
        )
    );
    assert!(
        hosted
            .gate
            .queue_snapshot(queue)
            .unwrap()
            .in_flight
            .is_empty()
    );

    // 3) Refused multi-item `Grow` returns one `Refused` with exact wire `RequestId(7)` and
    // removes `in_flight` immediately.
    engine.submit(
        7,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 64)]), (OwnerId(999), vec![(0, 64)])],
        },
    );
    settle(&mut hosted, 40);
    assert_eq!(
        engine.completion_with_lane(),
        (
            Lane::Hot,
            (
                RequestId(7),
                Completion::Refused {
                    cause: Cause::Owner,
                }
            )
        )
    );
    assert!(
        hosted
            .gate
            .queue_snapshot(queue)
            .unwrap()
            .in_flight
            .is_empty()
    );

    // 4) Admitted 3-item `Grow` (`RequestId(8)` -> `pool_id > 8`):
    //    - Owner 1 asks for 0 positions -> immediate `Place` (decrements remaining 3 -> 2).
    //    - Owners 2 and 3 wait on allocator upcall across a handover `Boundary`/`take_over`.
    //    - On successor, answering `[None, Some(0)]` emits `Shortage` for Owner 2 and `Place` for
    //      Owner 3, ALL carrying wire `RequestId(8)` (never internal `pool_id`).
    engine.submit(
        8,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![
                (OwnerId(1), Vec::new()),
                (OwnerId(2), vec![(0, 64)]),
                (OwnerId(3), vec![(0, 64)]),
            ],
        },
    );
    settle(&mut hosted, 50);
    let mut immediate_place = false;
    let mut question = None;
    for _ in 0..2 {
        match engine.completion_with_lane() {
            (
                Lane::Hot,
                (
                    RequestId(8),
                    Completion::Place {
                        owner: OwnerId(1),
                        blocks,
                        ..
                    },
                ),
            ) => {
                assert!(blocks.is_empty());
                immediate_place = true;
            }
            (Lane::Hot, (RequestId(0), Completion::Upcall { question: q, .. })) => {
                question = Some(q);
            }
            other => panic!("unexpected completion before handover: {other:?}"),
        }
    }
    assert!(immediate_place);
    let question = question.expect("expected allocator upcall for Owners 2 and 3");
    let pre_snap = hosted.gate.queue_snapshot(queue).unwrap();
    assert_eq!(pre_snap.in_flight.len(), 1);
    assert_eq!(pre_snap.in_flight[0].remaining, 2);

    let snapshot = newest_snapshot(&mut hosted);
    let mut handed_fds = Vec::new();
    let mut notices = Vec::new();
    let boundary = hosted
        .boundary(DEPLOYMENT, &mut handed_fds, &mut notices)
        .unwrap();
    let restored = log::restore(&snapshot, LIMITS).unwrap();
    let mut successor = Deployment::take_over(
        DEPLOYMENT,
        restored,
        boundary,
        &mut handed_fds.into_iter(),
        LIMITS,
        Duration::from_millis(10),
    )
    .unwrap();
    let post_snap = successor.gate.queue_snapshot(queue).unwrap();
    assert_eq!(post_snap.in_flight.len(), 1);
    assert_eq!(post_snap.in_flight[0].remaining, 2);

    // Answer on successor: Owner 2 gets `None`, Owner 3 gets `Some(0)`. Because Owner 3 holds a
    // movable page, the arena ledger emits `Place` for Owner 3 (`remaining`: 2 -> 1) and follows
    // up with migration/re-allocation upcalls for Owner 2 before emitting `Shortage`.
    engine.submit(
        9,
        Request::Reply {
            question,
            offsets: vec![None, Some(0)],
            moves: Vec::new(),
        },
    );
    settle(&mut successor, 60);

    let mut saw_place = false;
    let mut saw_shortage = false;
    let mut now = 65u64;
    for next_reply_id in 10u64..18 {
        let mut follow_up = None;
        let mut probe = Vec::new();
        while let Some(lane) = engine.pair.next_completion_prioritized(&mut probe).unwrap() {
            match (lane, Completion::decode(&probe).unwrap()) {
                (
                    Lane::Hot,
                    (
                        RequestId(8),
                        Completion::Place {
                            owner: OwnerId(3),
                            blocks,
                            ..
                        },
                    ),
                ) => {
                    assert_eq!(blocks.len(), 1);
                    saw_place = true;
                }
                (
                    Lane::Hot,
                    (
                        RequestId(8),
                        Completion::Shortage {
                            owner: Some(OwnerId(2)),
                            ..
                        },
                    ),
                ) => saw_shortage = true,
                (
                    Lane::Hot,
                    (
                        RequestId(0),
                        Completion::Upcall {
                            question: q,
                            demands,
                            ..
                        },
                    ),
                ) => follow_up = Some((q, demands.len())),
                other => panic!("unexpected completion after handover: {other:?}"),
            }
        }
        if saw_place && saw_shortage {
            break;
        }
        let (q, count) =
            follow_up.expect("expected follow-up upcall before Owner 2 settles with Shortage");
        assert_eq!(
            successor.gate.queue_snapshot(queue).unwrap().in_flight[0].remaining,
            1
        );
        engine.submit(
            next_reply_id,
            Request::Reply {
                question: q,
                offsets: vec![None; count],
                moves: Vec::new(),
            },
        );
        settle(&mut successor, now);
        now += 5;
    }
    assert!(saw_place && saw_shortage);
    assert!(
        successor
            .gate
            .queue_snapshot(queue)
            .unwrap()
            .in_flight
            .is_empty(),
        "in_flight must be empty once all Grow items complete"
    );
}

/// Worker copies (`Store` -> `Completion::Copy` -> `Request::Finish`) remove `in_flight` as soon
/// as `Completion::Copy` is emitted, retain `active_copies` across refused `Request::Finish`
/// attempts (and handover `Boundary`/`take_over`) so retries succeed with translated `pool_copy`,
/// and leave both `in_flight` and `active_copies` empty once `Finish` settles.
#[test]
fn worker_copy_and_finish_cleanup_and_refusal_retry_after_reorder() {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::from_millis(10), None);
    let (client, opened, descriptors) =
        hosted.open(DEPLOYMENT, &layout(VERSIONS.newest())).unwrap();
    let queue = (client, 0);
    let mut descriptors = descriptors.into_iter();
    let pair = QueuePair::open(QueueDescriptors::take(&mut descriptors).unwrap(), true).unwrap();
    let mut engine = Engine {
        pair,
        completed: opened.registers[0].completed[0] as usize,
    };

    // Force `pool_id > engine_id` by 2 so even after an unnumbered `Request::Reply`, `Store`'s
    // internal `pool_id` strictly exceeds its wire `engine_id`: Cold #1 & #2 before Hot #3.
    engine.submit(1, Request::List);
    engine.submit(2, Request::List);
    engine.submit(
        3,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    settle(&mut hosted, 10);
    assert_eq!(
        engine.completion_with_lane(),
        (Lane::Hot, (RequestId(3), Completion::Attached { slot: 1 }))
    );
    assert_eq!(
        engine.completion_with_lane(),
        (
            Lane::Cold,
            (RequestId(1), Completion::Listing { keys: Vec::new() })
        )
    );
    assert_eq!(
        engine.completion_with_lane(),
        (
            Lane::Cold,
            (RequestId(2), Completion::Listing { keys: Vec::new() })
        )
    );
    assert!(hosted.gate.queue_snapshot(queue).unwrap().next_pool_id >= 6);

    // Grow and commit one device block so we can submit a Host worker copy (`Store`).
    engine.submit(
        4,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 1)])],
        },
    );
    settle(&mut hosted, 20);
    let q = engine.question();
    engine.submit(
        5,
        Request::Reply {
            question: q,
            offsets: vec![Some(0)],
            moves: Vec::new(),
        },
    );
    settle(&mut hosted, 30);
    assert!(matches!(
        engine.completion(),
        (RequestId(4), Completion::Place { .. })
    ));

    let key = Key([0x42; 32]);
    engine.submit(
        6,
        Request::Commit {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            key,
            tokens: 1,
            after: Vec::new(),
        },
    );
    settle(&mut hosted, 40);
    assert_eq!(engine.completion(), (RequestId(6), Completion::Committed));

    // Submit worker copy (`Store` to Host) at wire `RequestId(7)` (internal `pool_id == 8 > 7`).
    engine.submit(
        7,
        Request::Store {
            group: GroupId(0),
            keys: vec![key],
            tier: Medium::Host,
            reservation: None,
        },
    );
    settle(&mut hosted, 50);
    assert!(matches!(
        engine.completion_with_lane(),
        (Lane::Hot, (RequestId(7), Completion::Copy { .. }))
    ));
    // `in_flight` must already be empty (no leak!), while `active_copies` maps `7 -> pool_copy`.
    let snap = hosted.gate.queue_snapshot(queue).unwrap();
    assert!(
        snap.in_flight.is_empty(),
        "Completion::Copy must immediately remove its entry from in_flight"
    );
    let pool_copy = snap
        .active_copies
        .iter()
        .find_map(|&(eng, pool)| (eng == 7).then_some(pool))
        .expect("active_copies must record wire copy id -> pool copy id");
    assert!(pool_copy > 7);

    // Refused `Request::Finish` (unknown group in `after`) must keep `active_copies[7]` intact.
    engine.submit(
        8,
        Request::Finish {
            copy: RequestId(7),
            ok: true,
            after: vec![(GroupId(2), 1)],
        },
    );
    settle(&mut hosted, 60);
    assert_eq!(
        engine.completion_with_lane(),
        (
            Lane::Hot,
            (
                RequestId(8),
                Completion::Refused {
                    cause: Cause::Group,
                }
            )
        )
    );
    let snap = hosted.gate.queue_snapshot(queue).unwrap();
    assert!(snap.in_flight.is_empty());
    assert_eq!(
        snap.active_copies
            .iter()
            .find_map(|&(eng, pool)| (eng == 7).then_some(pool)),
        Some(pool_copy)
    );

    // Hand over while the copy is still active, then retry `Request::Finish` on the successor.
    let snapshot = newest_snapshot(&mut hosted);
    let mut handed_fds = Vec::new();
    let mut notices = Vec::new();
    let boundary = hosted
        .boundary(DEPLOYMENT, &mut handed_fds, &mut notices)
        .unwrap();
    let restored = log::restore(&snapshot, LIMITS).unwrap();
    let mut successor = Deployment::take_over(
        DEPLOYMENT,
        restored,
        boundary,
        &mut handed_fds.into_iter(),
        LIMITS,
        Duration::from_millis(10),
    )
    .unwrap();
    assert_eq!(
        successor
            .gate
            .queue_snapshot(queue)
            .unwrap()
            .active_copies
            .iter()
            .find_map(|&(eng, pool)| (eng == 7).then_some(pool)),
        Some(pool_copy)
    );

    engine.submit(
        9,
        Request::Finish {
            copy: RequestId(7),
            ok: true,
            after: Vec::new(),
        },
    );
    settle(&mut successor, 70);
    assert_eq!(
        engine.completion_with_lane(),
        (
            Lane::Hot,
            (RequestId(9), Completion::Stored { keys: Vec::new() })
        )
    );
    let final_snap = successor.gate.queue_snapshot(queue).unwrap();
    assert!(final_snap.in_flight.is_empty());
    assert!(
        final_snap.active_copies.is_empty(),
        "successful Finish must remove active_copies entry"
    );
}

/// A zero `maintenance_slice` bounds `Phase::HotRequests` to one round-robin sweep per turn (never
/// spinning indefinitely), and completions always return on the lane on which their request was
/// submitted (`orig_lane` symmetry for both single-lane and dual-lane callers).
#[test]
fn zero_maintenance_slice_bounds_hot_drain_and_preserves_orig_lane_symmetry() {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::ZERO, None);
    let mut engine = open(&mut hosted);

    // Submit 3 requests on `Lane::Hot` (including a legacy `Request::List` on `Lane::Hot`) and
    // 1 `Request::List` on `Lane::Cold`.
    engine.submit_on(Lane::Hot, 1, Request::List);
    engine.submit_on(
        Lane::Hot,
        2,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    engine.submit_on(
        Lane::Hot,
        3,
        Request::Detach {
            owner: OwnerId(1),
            after: Vec::new(),
        },
    );
    engine.submit_on(Lane::Cold, 1, Request::List);

    // Turn 1: takes ONLY 1 hot request (`List` #1), yields before taking #2/#3 or Cold #1, and
    // returns `Completion::Listing` on `Lane::Hot` (matching submission lane!).
    let (busy, _) = hosted.turn(DEPLOYMENT, 10);
    assert!(busy);
    assert_eq!(
        engine.completion_with_lane(),
        (
            Lane::Hot,
            (RequestId(1), Completion::Listing { keys: Vec::new() })
        )
    );
    let mut probe = Vec::new();
    assert!(
        engine
            .pair
            .next_completion_prioritized(&mut probe)
            .unwrap()
            .is_none(),
        "zero maintenance_slice must yield after one hot round-robin sweep"
    );

    // Turns 2 & 3 drain Hot #2 and Hot #3 one per turn; Turn 4 drains Cold #1 on `Lane::Cold`.
    let (busy, _) = hosted.turn(DEPLOYMENT, 20);
    assert!(busy);
    assert_eq!(
        engine.completion_with_lane(),
        (Lane::Hot, (RequestId(2), Completion::Attached { slot: 1 }))
    );

    let (busy, _) = hosted.turn(DEPLOYMENT, 30);
    assert!(busy);
    assert_eq!(
        engine.completion_with_lane(),
        (Lane::Hot, (RequestId(3), Completion::Done))
    );

    let (busy, _) = hosted.turn(DEPLOYMENT, 40);
    assert!(busy);
    assert_eq!(
        engine.completion_with_lane(),
        (
            Lane::Cold,
            (RequestId(1), Completion::Listing { keys: Vec::new() })
        )
    );
}

/// `Request::SetTarget` and `Completion::Resized` travel on `Lane::Hot` strictly in FIFO order
/// with `Completion::Upcall` (`Allocate`/`Publish`/`Migrate`), so a shrink `SetTarget` followed
/// immediately by a `Grow` upcall delivers `Completion::Resized` strictly ahead of
/// `Completion::Upcall` (preventing hot-lane upcalls from starving shrink updates and causing
/// stale-capacity `Output::Refused`).
#[test]
fn set_target_and_resized_travel_on_hot_lane_ahead_of_subsequent_upcalls() {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::from_secs(1), None);
    let mut engine = open(&mut hosted);

    // Attach an owner and submit a shrink `SetTarget` followed immediately by a `Grow` on the
    // same hot lane.
    engine.submit(
        1,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let (busy, _) = hosted.turn(DEPLOYMENT, 10);
    assert!(busy);
    assert_eq!(
        engine.completion_with_lane(),
        (Lane::Hot, (RequestId(1), Completion::Attached { slot: 1 }))
    );

    // Shrink arena 0 from 4 units (256 bytes) to 2 units (128 bytes), then immediately ask for a
    // block allocation via `Grow`.
    engine.submit(
        2,
        Request::SetTarget {
            arena: 0,
            bytes: 128,
        },
    );
    engine.submit(
        3,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 1)])],
        },
    );

    let (busy, _) = hosted.turn(DEPLOYMENT, 20);
    assert!(busy);

    // First completion read via `next_completion_prioritized` MUST be `Completion::Resized { 128 }`
    // on `Lane::Hot`, strictly BEFORE `Completion::Upcall` for `Grow` #3.
    assert_eq!(
        engine.completion_with_lane(),
        (
            Lane::Hot,
            (RequestId(2), Completion::Resized { bytes: 128 })
        )
    );
    let (lane, (id, upcall)) = engine.completion_with_lane();
    assert_eq!(lane, Lane::Hot);
    assert_eq!(id, RequestId(0));
    let question = match upcall {
        Completion::Upcall {
            question,
            migrate: false,
            demands,
            ..
        } => {
            assert_eq!(demands.len(), 1);
            question
        }
        other => panic!("expected Allocate upcall after Resized, got {other:?}"),
    };

    // Because the allocator already observed `Resized { bytes: 128 }`, it places inside `[0, 128)`
    // and the pool records zero refusals.
    engine.submit(
        4,
        Request::Reply {
            question,
            offsets: vec![Some(0)],
            moves: Vec::new(),
        },
    );
    let (busy, _) = hosted.turn(DEPLOYMENT, 30);
    assert!(busy);
    assert!(matches!(
        engine.completion_with_lane(),
        (Lane::Hot, (RequestId(3), Completion::Place { .. }))
    ));
    assert_eq!(hosted.refused, 0);
}

/// A `Request::SetTarget` shrink arriving while an allocator `Upcall` on the same arena is still
/// open and awaiting `Request::Reply` must NOT shrink the arena out from under that in-flight
/// reply: it defers behind the `Reply` without head-of-line blocking `HotSub`, lets the allocator's
/// pre-shrink offset succeed with zero `Output::Refused`, and executes immediately once the open
/// question settles.
#[test]
fn set_target_shrink_defers_until_open_upcall_reply_settles_with_zero_refusals() {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::from_secs(1), None);
    let mut engine = open(&mut hosted);

    engine.submit(
        1,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let (busy, _) = hosted.turn(DEPLOYMENT, 10);
    assert!(busy);
    assert_eq!(
        engine.completion_with_lane(),
        (Lane::Hot, (RequestId(1), Completion::Attached { slot: 1 }))
    );

    // Trigger an open `Allocate` upcall on arena 0 (currently 256 bytes).
    engine.submit(
        2,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 1)])],
        },
    );
    let (busy, _) = hosted.turn(DEPLOYMENT, 20);
    assert!(busy);
    let question = match engine.completion_with_lane() {
        (
            Lane::Hot,
            (
                RequestId(0),
                Completion::Upcall {
                    question,
                    migrate: false,
                    ..
                },
            ),
        ) => question,
        other => panic!("expected open Allocate upcall, got {other:?}"),
    };

    // Race: `SetTarget(arena: 0, bytes: 128)` arrives on `HotSub` AHEAD of `Reply(question)` which
    // places the block at offset 192 (valid under pre-shrink 256, past post-shrink 128!).
    engine.submit(
        3,
        Request::SetTarget {
            arena: 0,
            bytes: 128,
        },
    );
    engine.submit(
        4,
        Request::Reply {
            question,
            offsets: vec![Some(192)],
            moves: Vec::new(),
        },
    );

    let (busy, _) = hosted.turn(DEPLOYMENT, 30);
    assert!(busy);

    // `Reply` must settle FIRST against the pre-shrink 256-byte arena with ZERO refusals, then
    // `SetTarget(128)` runs and reports `Resized { bytes: 256 }` (held at 256 because offset 192
    // is live at [192, 256)).
    assert!(matches!(
        engine.completion_with_lane(),
        (Lane::Hot, (RequestId(2), Completion::Place { .. }))
    ));
    assert_eq!(
        engine.completion_with_lane(),
        (
            Lane::Hot,
            (RequestId(3), Completion::Resized { bytes: 256 })
        )
    );
    assert_eq!(hosted.refused, 0);
}

/// Regression for Round 1 P0-1 (`deferred_hot` R1 monotonicity, strict `HotSub` FIFO, zero
/// starvation under continuous load, and `is_quiet` accounting):
/// While `Q1` is open on arena 0, interleaving `[SetTarget(shrink 128), Grow_2, Cold List,
/// SetTarget(grow 256), Grow_3, Reply(Q1)]` must:
/// 1. execute `Cold List` without breaking R1 monotonic `pool_id` assignment for deferred hot
///    requests (zero `Cause::Request` refusals),
/// 2. report `is_quiet() == false` while `deferred_hot` is non-empty,
/// 3. settle `Reply(Q1)` immediately with zero `Output::Refused`,
/// 4. run `SetTarget(128)` strictly BEFORE `Grow_2` (preventing continuous `Grow` upcalls from
///    starving `SetTarget`),
/// 5. hold `SetTarget(256)` + `Grow_3` behind `Grow_2`'s `Q2` in strict FIFO (preventing `Grow_3`
///    from overtaking `SetTarget(256)` and causing a spurious shortage), and
/// 6. execute `SetTarget(256)` strictly BEFORE `Grow_3` once `Reply(Q2)` settles.
#[test]
fn deferred_set_target_interleaved_with_grow_and_cold_list_preserves_monotonic_ids_fifo_and_zero_starvation()
 {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::from_secs(1), None);
    let mut engine = open(&mut hosted);

    engine.submit(
        1,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    engine.submit(
        2,
        Request::Attach {
            owner: OwnerId(2),
            group: GroupId(0),
        },
    );
    let (busy, _) = hosted.turn(DEPLOYMENT, 10);
    assert!(busy);
    assert_eq!(
        engine.completion_with_lane(),
        (Lane::Hot, (RequestId(1), Completion::Attached { slot: 1 }))
    );
    assert_eq!(
        engine.completion_with_lane(),
        (Lane::Hot, (RequestId(2), Completion::Attached { slot: 2 }))
    );

    // Open Q1 on arena 0 via Grow_1.
    engine.submit(
        3,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 1)])],
        },
    );
    let (busy, _) = hosted.turn(DEPLOYMENT, 20);
    assert!(busy);
    let q1 = engine.question();

    // Interleave: SetTarget(shrink 128), Grow_2 (same arena 0), Cold List (Lane::Cold),
    // SetTarget(grow 256), Grow_3 (same arena 0), WITHOUT sending Reply(Q1) yet.
    engine.submit(
        4,
        Request::SetTarget {
            arena: 0,
            bytes: 128,
        },
    );
    engine.submit(
        5,
        Request::Grow {
            group: GroupId(0),
            stamp: 2,
            items: vec![(OwnerId(2), vec![(0, 1)])],
        },
    );
    engine.submit(6, Request::List);
    engine.submit(
        7,
        Request::SetTarget {
            arena: 0,
            bytes: 256,
        },
    );
    engine.submit(
        8,
        Request::Grow {
            group: GroupId(0),
            stamp: 3,
            items: vec![(OwnerId(1), vec![(0, 65)])],
        },
    );

    // Turn before Reply(Q1): Cold List advances `BufferPool::numbered` (`req_max`), while all 4
    // Hot requests stay buffered in `deferred_hot` (`is_quiet() == false`) without pre-allocating
    // stale `pool_id`s.
    let (busy, _) = hosted.turn(DEPLOYMENT, 30);
    assert!(busy);
    assert!(
        !hosted.is_quiet(DEPLOYMENT, &BTreeSet::new()),
        "deployment with deferred_hot requests must not report quiet"
    );
    assert_eq!(
        engine.completion_with_lane(),
        (
            Lane::Cold,
            (RequestId(6), Completion::Listing { keys: Vec::new() })
        )
    );

    // Now send Reply(Q1) placing Owner 1's first block at offset 0 (inside [0, 128)).
    // Turn must settle Q1, immediately run SetTarget(128) BEFORE Grow_2 (no Cause::Request and no
    // starvation!), then run Grow_2 which opens Q2 while holding SetTarget(256) and Grow_3 in FIFO.
    engine.submit(
        9,
        Request::Reply {
            question: q1,
            offsets: vec![Some(0)],
            moves: Vec::new(),
        },
    );
    let (busy, _) = hosted.turn(DEPLOYMENT, 40);
    assert!(busy);
    assert!(matches!(
        engine.completion_with_lane(),
        (Lane::Hot, (RequestId(3), Completion::Place { .. }))
    ));
    assert_eq!(
        engine.completion_with_lane(),
        (
            Lane::Hot,
            (RequestId(4), Completion::Resized { bytes: 128 })
        )
    );
    let q2 = engine.question();
    assert!(
        !hosted.is_quiet(DEPLOYMENT, &BTreeSet::new()),
        "SetTarget(256) and Grow_3 must remain buffered behind Q2"
    );

    // Answer Q2 at offset 64 (valid under 128 bytes): SetTarget(256) MUST run strictly ahead of
    // Grow_3's Upcall(Q3), both with fresh monotonic pool_ids (zero Cause::Request).
    engine.submit(
        10,
        Request::Reply {
            question: q2,
            offsets: vec![Some(64)],
            moves: Vec::new(),
        },
    );
    let (busy, _) = hosted.turn(DEPLOYMENT, 50);
    assert!(busy);
    assert!(matches!(
        engine.completion_with_lane(),
        (Lane::Hot, (RequestId(5), Completion::Place { .. }))
    ));
    assert_eq!(
        engine.completion_with_lane(),
        (
            Lane::Hot,
            (RequestId(7), Completion::Resized { bytes: 256 })
        )
    );
    let q3 = engine.question();

    // Answer Q3 at offset 192 (only valid because SetTarget(256) ran BEFORE Grow_3!).
    engine.submit(
        11,
        Request::Reply {
            question: q3,
            offsets: vec![Some(192)],
            moves: Vec::new(),
        },
    );
    let (busy, _) = hosted.turn(DEPLOYMENT, 60);
    assert!(busy);
    assert!(matches!(
        engine.completion_with_lane(),
        (Lane::Hot, (RequestId(8), Completion::Place { .. }))
    ));
    assert_eq!(hosted.refused, 0);
    assert!(hosted.is_quiet(DEPLOYMENT, &BTreeSet::new()));
}

/// Regression for Round 1 P0-1 (`Request::Lease` takeover clearing stale questions):
/// When Session A has an unanswered allocator `Upcall` on arena 0 and Session B takes over the
/// lease via `Request::Lease { arena: 0 }`, `Outstanding` must clear Session A's displaced
/// question (matching `Arenas::lease`) so a later lease re-acquisition + `SetTarget` on Session A
/// completes immediately instead of wedging forever in `deferred_hot`.
#[test]
fn lease_takeover_clears_previous_lessee_open_question_so_later_set_target_never_wedges() {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::from_secs(1), None);
    let mut session_a = open(&mut hosted);
    let mut session_b = open(&mut hosted);

    session_a.submit(
        1,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let (busy, _) = hosted.turn(DEPLOYMENT, 10);
    assert!(busy);
    assert_eq!(
        session_a.completion_with_lane(),
        (Lane::Hot, (RequestId(1), Completion::Attached { slot: 1 }))
    );

    // Session A opens Q1 on arena 0 and never answers it before Session B steals the lease.
    session_a.submit(
        2,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 1)])],
        },
    );
    let (busy, _) = hosted.turn(DEPLOYMENT, 20);
    assert!(busy);
    let _displaced_q1 = session_a.question();

    // Session B acquires the lease on arena 0 (`Arenas::lease` drops Session A's open question).
    session_b.submit(1, Request::Lease { arena: 0 });
    let (busy, _) = hosted.turn(DEPLOYMENT, 30);
    assert!(busy);
    assert_eq!(
        session_b.completion_with_lane(),
        (Lane::Hot, (RequestId(1), Completion::Done))
    );
    assert!(matches!(
        session_a.completion_with_lane(),
        (Lane::Hot, (RequestId(2), Completion::Shortage { .. }))
    ));

    // Session A re-acquires the lease and submits `SetTarget(128)`: must NOT wedge behind
    // `_displaced_q1`!
    session_a.submit(3, Request::Lease { arena: 0 });
    session_a.submit(
        4,
        Request::SetTarget {
            arena: 0,
            bytes: 128,
        },
    );
    let (busy, _) = hosted.turn(DEPLOYMENT, 40);
    assert!(busy);
    assert_eq!(
        session_a.completion_with_lane(),
        (Lane::Hot, (RequestId(3), Completion::Done))
    );
    assert_eq!(
        session_a.completion_with_lane(),
        (
            Lane::Hot,
            (RequestId(4), Completion::Resized { bytes: 128 })
        )
    );
    assert_eq!(hosted.refused, 0);
    assert!(hosted.is_quiet(DEPLOYMENT, &BTreeSet::new()));
}

/// Regression for the `fig2` switch warning (`a scheduler replied to nothing the buffer pool
/// asked; the reply is dropped` at `deployment.rs:1453`): when Session A has an open allocator
/// `Upcall` on arena 0, Session B takes over the lease via `Request::Lease { arena: 0 }`, and
/// Session A's already-in-flight `Request::Reply` for that displaced question arrives on the next
/// turn, `Outstanding` absorbs the late displaced reply cleanly once (`hosted.refused == 0`)
/// while still refusing a duplicate or forged `Request::Reply` (`hosted.refused == 1`).
#[test]
fn displaced_lessee_late_reply_after_lease_takeover_is_absorbed_without_refusal() {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::from_secs(1), None);
    let mut session_a = open(&mut hosted);
    let mut session_b = open(&mut hosted);

    session_a.submit(
        1,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let _ = hosted.turn(DEPLOYMENT, 10);
    assert_eq!(
        session_a.completion_with_lane(),
        (Lane::Hot, (RequestId(1), Completion::Attached { slot: 1 }))
    );

    // Session A receives an open allocator upcall Q1 on arena 0.
    session_a.submit(
        2,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 1)])],
        },
    );
    let _ = hosted.turn(DEPLOYMENT, 20);
    let displaced_q1 = session_a.question();

    // Session B steals the lease on arena 0 (`clear_other_lessee_questions` records `displaced_q1`).
    session_b.submit(1, Request::Lease { arena: 0 });
    let _ = hosted.turn(DEPLOYMENT, 30);
    assert_eq!(
        session_b.completion_with_lane(),
        (Lane::Hot, (RequestId(1), Completion::Done))
    );
    assert!(matches!(
        session_a.completion_with_lane(),
        (Lane::Hot, (RequestId(2), Completion::Shortage { .. }))
    ));

    // Session A's already-in-flight reply to `displaced_q1` arrives after takeover: absorbed cleanly.
    session_a.submit(
        3,
        Request::Reply {
            question: displaced_q1,
            offsets: vec![Some(0)],
            moves: Vec::new(),
        },
    );
    let _ = hosted.turn(DEPLOYMENT, 40);
    assert_eq!(
        hosted.refused, 0,
        "legitimate displaced late reply must not increment protocol refusals"
    );

    // A second duplicate reply to the already-consumed `displaced_q1` (or any forged question ID)
    // must still be counted as a protocol refusal.
    session_a.submit(
        4,
        Request::Reply {
            question: displaced_q1,
            offsets: vec![Some(0)],
            moves: Vec::new(),
        },
    );
    let _ = hosted.turn(DEPLOYMENT, 50);
    assert_eq!(
        hosted.refused, 1,
        "duplicate/forged reply after single displaced absorption must still be refused"
    );
    assert!(hosted.is_quiet(DEPLOYMENT, &BTreeSet::new()));
}

/// Waiting `Request::List` and shortage `Request::Evict` submitted on `Lane::Hot` must execute
/// synchronously via `Machine::take` and overtake an already in-progress `Lane::Cold` maintenance
/// operation without waiting in `BufferPool`'s maintenance queue (`HANDOFF.md:494-505`).
#[test]
fn hot_lane_list_and_evict_execute_synchronously_ahead_of_cold_maintenance() {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::ZERO, None);
    let mut engine = open(&mut hosted);

    // Start a multi-key `Lane::Cold` background `Evict` (id 1). With `maintenance_slice = ZERO`,
    // one turn enqueues it via `take_budgeted(..., 0)` and steps only 1 key, leaving id 1 active
    // in `BufferPool`'s maintenance queue.
    let cold_keys: Vec<Key> = (1u8..=6).map(|b| Key([b; 32])).collect();
    engine.submit_on(Lane::Cold, 1, Request::Evict { keys: cold_keys });
    let (busy, _) = hosted.turn(DEPLOYMENT, 10);
    assert!(busy);

    // Submit waiting `Lane::Hot` `List` (id 2) and shortage `Lane::Hot` `Evict` (id 3) while id 1
    // is still pending in maintenance. Each must complete synchronously on `Lane::Hot` in its turn
    // ahead of id 1 (on the old code, both would queue behind id 1 in `pending_maintenance`).
    engine.submit_on(Lane::Hot, 2, Request::List);
    engine.submit_on(
        Lane::Hot,
        3,
        Request::Evict {
            keys: vec![Key([9u8; 32])],
        },
    );

    let (busy, _) = hosted.turn(DEPLOYMENT, 20);
    assert!(busy);
    assert_eq!(
        engine.completion_with_lane(),
        (
            Lane::Hot,
            (RequestId(2), Completion::Listing { keys: Vec::new() })
        )
    );

    let (busy, _) = hosted.turn(DEPLOYMENT, 30);
    assert!(busy);
    assert_eq!(
        engine.completion_with_lane(),
        (
            Lane::Hot,
            (RequestId(3), Completion::Evicted { keys: Vec::new() })
        )
    );

    // Now let the remaining slices of `Lane::Cold` id 1 finish and confirm it returns on
    // `Lane::Cold`.
    settle(&mut hosted, 40);
    assert_eq!(
        engine.completion_with_lane(),
        (
            Lane::Cold,
            (RequestId(1), Completion::Evicted { keys: Vec::new() })
        )
    );
}

/// Cold-lane batch `Request::EvictHost` (e.g. detaching a 94K-block temporary switch-time host
/// region) must enqueue with zero inline budget and advance in bounded `StepMaintenance` slices so
/// concurrent online `Lane::Hot` requests never freeze behind a monolithic `EvictHost` sweep.
#[test]
fn cold_lane_evict_host_progresses_in_bounded_maintenance_slices() {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::ZERO, None);
    let mut engine = open(&mut hosted);

    let cold_keys: Vec<Key> = (1u8..=8).map(|b| Key([b; 32])).collect();
    engine.submit_on(Lane::Cold, 1, Request::EvictHost { keys: cold_keys });

    // Turn 1 admits id 1 with `budget = 0` and steps only 1 key under `maintenance_slice = ZERO`.
    let (busy, _) = hosted.turn(DEPLOYMENT, 10);
    assert!(busy);
    assert!(
        drain_completions(&mut engine).is_empty(),
        "multi-key cold EvictHost must not sweep synchronously in one turn"
    );

    // An online `Lane::Hot` request overtakes the still-pending cold `EvictHost` immediately.
    engine.submit_on(
        Lane::Hot,
        2,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let (busy, _) = hosted.turn(DEPLOYMENT, 20);
    assert!(busy);
    assert!(matches!(
        engine.completion_with_lane(),
        (Lane::Hot, (RequestId(2), Completion::Attached { .. }))
    ));

    // Remaining slices complete `EvictHost` cleanly on `Lane::Cold`.
    settle(&mut hosted, 30);
    assert_eq!(
        engine.completion_with_lane(),
        (
            Lane::Cold,
            (RequestId(1), Completion::Evicted { keys: Vec::new() })
        )
    );
}

/// One group's session over a KV arena of `units` 64-byte units and a slot-row region of two,
/// parameterized by `units` so bounded shrink tests populate multiple unheld tail blocks.
fn arena_layout(units: u32) -> Open {
    let mut open = log_layout();
    open.regions[0].units = units;
    open.regions[0].limit = units;
    open.regions[1].units = 4;
    open.regions[1].limit = 5;
    open
}

fn open_with_layout(hosted: &mut Deployment, layout: &Open) -> Engine {
    let (_, opened, descriptors) = hosted.open(DEPLOYMENT, layout).unwrap();
    let mut descriptors = descriptors.into_iter();
    let pair = QueuePair::open(QueueDescriptors::take(&mut descriptors).unwrap(), true).unwrap();
    Engine {
        pair,
        completed: opened.registers[0].completed[0] as usize,
    }
}

/// Drains all currently readable completions from `engine` without blocking.
fn drain_completions(engine: &mut Engine) -> Vec<(Lane, (RequestId, Completion))> {
    let mut out = Vec::new();
    let mut record = Vec::new();
    while let Some(lane) = engine
        .pair
        .next_completion_prioritized(&mut record)
        .unwrap()
    {
        out.push((lane, Completion::decode(&record).unwrap()));
    }
    out
}

/// Populates `count` unheld cached blocks in arena 0 at offsets `64, 128, ..., 64 * count`
/// (leaving `[0, 64)` free below `target_bytes = 64` and declining any compaction `Migrate`
/// upcall so arena 0 has zero open questions and all `count` tail blocks remain past `64`),
/// returning the next unused engine wire id.
fn populate_unheld_tail_blocks(hosted: &mut Deployment, engine: &mut Engine, count: usize) -> u64 {
    let total = count;
    let mut next_id = 1u64;
    engine.submit(
        next_id,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    next_id += 1;
    settle(hosted, 10);
    assert_eq!(
        engine.completion(),
        (RequestId(1), Completion::Attached { slot: 1 })
    );

    let grow_id = next_id;
    engine.submit(
        grow_id,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0u8, (total as u32) * 64)])],
        },
    );
    next_id += 1;
    settle(hosted, 20);
    let question = engine.question();

    let offsets: Vec<Option<u64>> = (1..=total).map(|i| Some((i as u64) * 64)).collect();
    engine.submit(
        next_id,
        Request::Reply {
            question,
            offsets,
            moves: Vec::new(),
        },
    );
    next_id += 1;
    settle(hosted, 30);
    let placed = drain_completions(engine);
    assert_eq!(placed.len(), 1);
    assert!(matches!(
        &placed[0],
        (Lane::Hot, (id, Completion::Place { .. })) if *id == RequestId(grow_id)
    ));

    let commit_keys = keys(total, 0x5A);
    for (at, key) in commit_keys.into_iter().enumerate() {
        engine.submit(
            next_id,
            Request::Commit {
                owner: OwnerId(1),
                class: 0,
                at: at as u32,
                key,
                tokens: 64,
                after: vec![(GroupId(0), 1)],
            },
        );
        next_id += 1;
    }
    engine.complete(1);
    settle(hosted, 40);
    let commit_events = drain_completions(engine);
    let committed_count = commit_events
        .iter()
        .filter(|(_, (_, comp))| matches!(comp, Completion::Committed))
        .count();
    assert_eq!(committed_count, total);
    for (_, (_, comp)) in commit_events {
        if let Completion::Upcall {
            question,
            migrate: true,
            ..
        } = comp
        {
            engine.submit(
                next_id,
                Request::Reply {
                    question,
                    offsets: Vec::new(),
                    moves: Vec::new(),
                },
            );
            next_id += 1;
            settle(hosted, 45);
            let _ = drain_completions(engine);
        }
    }

    // Detach owner 1 and advance the completed batch so every committed block is unheld.
    let detach_id = next_id;
    engine.submit(
        detach_id,
        Request::Detach {
            owner: OwnerId(1),
            after: vec![(GroupId(0), 2)],
        },
    );
    next_id += 1;
    engine.complete(2);
    settle(hosted, 50);
    let detached = drain_completions(engine);
    assert!(
        detached
            .iter()
            .any(|(_, (id, comp))| *id == RequestId(detach_id) && matches!(comp, Completion::Done))
    );
    for (_, (_, comp)) in detached {
        if let Completion::Upcall {
            question,
            migrate: true,
            ..
        } = comp
        {
            engine.submit(
                next_id,
                Request::Reply {
                    question,
                    offsets: Vec::new(),
                    moves: Vec::new(),
                },
            );
            next_id += 1;
            settle(hosted, 55);
            let _ = drain_completions(engine);
        }
    }
    assert!(
        !hosted.gate.has_open_question_for((1, 0), 0),
        "arena 0 must have no open question before starting SetTarget shrink"
    );
    next_id
}

/// A large shrinking `Request::SetTarget` must progress through bounded maintenance slices across
/// turns instead of sweeping synchronously inside one `turn()`:
/// 1. concurrent `Lane::Hot` online requests from another session interleave and complete in O(1)
///    while the shrink is still converging,
/// 2. subsequent `Lane::Hot` requests on the shrinking queue stay deferred in FIFO order so
///    `Completion::Resized` is strictly delivered ahead of any subsequent `Completion::Upcall`
///    (`ResizeBeforeUpcall`), and
/// 3. completing the final shrink slice keeps the polling loop awake (`busy == true`,
///    `arm_queues() == false`) so deferred hot requests drain immediately without sleeping.
#[test]
fn shrinking_set_target_progresses_in_bounded_slices_without_blocking_peer_hot_lane_or_violating_resize_before_upcall()
 {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::ZERO, None);
    let layout = arena_layout(16);
    let mut engine_a = open_with_layout(&mut hosted, &layout);
    let mut engine_b = open_with_layout(&mut hosted, &layout);

    let mut next_a = populate_unheld_tail_blocks(&mut hosted, &mut engine_a, 10);

    // Attach a fresh owner on `engine_a` ahead of the shrink so we can queue an immediate `Grow`
    // directly behind `SetTarget(64)`.
    let attach_a = next_a;
    next_a += 1;
    engine_a.submit(
        attach_a,
        Request::Attach {
            owner: OwnerId(2),
            group: GroupId(0),
        },
    );
    settle(&mut hosted, 60);
    assert_eq!(
        engine_a.completion_with_lane(),
        (
            Lane::Hot,
            (RequestId(attach_a), Completion::Attached { slot: 1 })
        )
    );

    // Submit a 10-block shrinking `SetTarget(64)` followed immediately by a `Grow` on `engine_a`,
    // alongside a concurrent online `Attach` on `engine_b`.
    let shrink_id = next_a;
    next_a += 1;
    engine_a.submit(
        shrink_id,
        Request::SetTarget {
            arena: 0,
            bytes: 64,
        },
    );
    let grow_id = next_a;
    next_a += 1;
    engine_a.submit(
        grow_id,
        Request::Grow {
            group: GroupId(0),
            stamp: 2,
            items: vec![(OwnerId(2), vec![(0, 64)])],
        },
    );
    engine_b.submit(
        1,
        Request::Attach {
            owner: OwnerId(10),
            group: GroupId(0),
        },
    );

    // Turn 1: `SetTarget` must NOT sweep all 10 blocks synchronously; maintenance stays pending,
    // `engine_b`'s online `Attach` completes immediately, and `engine_a` emits no `Upcall` ahead
    // of `Resized`.
    let (busy, _) = hosted.turn(DEPLOYMENT, 70);
    assert!(busy, "bounded shrink must keep polling thread awake");
    assert!(
        hosted.pool.has_pending_maintenance(),
        "large SetTarget shrink must progress through bounded maintenance rather than sweeping synchronously in one turn"
    );
    assert!(!hosted.arm_queues());
    assert!(!hosted.is_quiet(DEPLOYMENT, &BTreeSet::new()));
    assert_eq!(
        engine_b.completion_with_lane(),
        (Lane::Hot, (RequestId(1), Completion::Attached { slot: 2 }))
    );

    let mut engine_a_events = drain_completions(&mut engine_a);
    assert!(
        !engine_a_events.iter().any(|(_, (_, comp))| matches!(
            comp,
            Completion::Resized { .. } | Completion::Upcall { .. }
        )),
        "neither Resized nor post-shrink Upcall may finish synchronously on Turn 1: {engine_a_events:?}"
    );

    // Turn 2: another peer online `Lane::Hot` request (`Detach` on `engine_b`) still completes
    // immediately while `engine_a`'s shrink is mid-flight.
    engine_b.submit(
        2,
        Request::Detach {
            owner: OwnerId(10),
            after: Vec::new(),
        },
    );
    let (busy, _) = hosted.turn(DEPLOYMENT, 80);
    assert!(busy);
    assert!(hosted.pool.has_pending_maintenance());
    assert_eq!(
        engine_b.completion_with_lane(),
        (Lane::Hot, (RequestId(2), Completion::Done))
    );
    engine_a_events.extend(drain_completions(&mut engine_a));
    assert!(
        !engine_a_events
            .iter()
            .any(|(_, (_, comp))| matches!(comp, Completion::Upcall { .. })),
        "Grow on engine_a must remain deferred until SetTarget emits Resized"
    );

    // Step turn-by-turn until `Completion::Resized { bytes: 64 }` arrives, verifying bounded
    // multi-turn progression and verifying that the turn completing `Resized` keeps `busy == true`
    // and `arm_queues() == false` because `engine_a`'s deferred `Grow` is now ready.
    let mut shrink_turns = 2usize;
    let mut now = 90u64;
    loop {
        let (turn_busy, _) = hosted.turn(DEPLOYMENT, now);
        now += 10;
        shrink_turns += 1;
        let batch = drain_completions(&mut engine_a);
        let saw_resized = batch.iter().any(|(lane, (id, comp))| {
            *lane == Lane::Hot
                && *id == RequestId(shrink_id)
                && *comp == Completion::Resized { bytes: 64 }
        });
        engine_a_events.extend(batch);
        if saw_resized {
            assert!(
                turn_busy,
                "turn that unblocks deferred_hot must return busy=true so polling does not sleep"
            );
            assert!(
                !hosted.arm_queues(),
                "arm_queues must refuse sleep while ready deferred_hot requests wait"
            );
            break;
        }
        assert!(turn_busy, "incomplete shrink must remain busy");
        assert!(shrink_turns < 32, "shrink did not converge within 32 turns");
    }
    assert!(
        shrink_turns >= 4,
        "10-block shrink under Duration::ZERO should span multiple bounded turns (took {shrink_turns})"
    );

    // Next turn immediately drains the deferred `Grow` and emits `Completion::Upcall` strictly
    // AFTER `Completion::Resized { bytes: 64 }`.
    let (busy, _) = hosted.turn(DEPLOYMENT, now);
    assert!(busy);
    engine_a_events.extend(drain_completions(&mut engine_a));

    let resized_pos = engine_a_events
        .iter()
        .position(|(lane, (id, comp))| {
            *lane == Lane::Hot
                && *id == RequestId(shrink_id)
                && *comp == Completion::Resized { bytes: 64 }
        })
        .expect("engine_a must receive Resized(64) on Lane::Hot");
    let upcall_pos = engine_a_events
        .iter()
        .position(|(lane, (id, comp))| {
            *lane == Lane::Hot && *id == RequestId(grow_id)
                || (*lane == Lane::Hot
                    && *id == RequestId(0)
                    && matches!(comp, Completion::Upcall { migrate: false, .. }))
        })
        .expect("engine_a must receive Allocate Upcall for deferred Grow");
    assert!(
        resized_pos < upcall_pos,
        "ResizeBeforeUpcall violated: Resized at {resized_pos}, Upcall at {upcall_pos}"
    );

    let question = match &engine_a_events[upcall_pos] {
        (Lane::Hot, (RequestId(0), Completion::Upcall { question, .. })) => *question,
        other => panic!("expected Allocate Upcall, got {other:?}"),
    };
    engine_a.submit(
        next_a,
        Request::Reply {
            question,
            offsets: vec![Some(0)],
            moves: Vec::new(),
        },
    );
    settle(&mut hosted, now + 10);
    let placed = drain_completions(&mut engine_a);
    assert!(
        placed.iter().any(|(lane, (id, comp))| {
            *lane == Lane::Hot
                && *id == RequestId(grow_id)
                && matches!(comp, Completion::Place { .. })
        }),
        "expected Place completion for deferred Grow on Lane::Hot, got {placed:?}"
    );
    assert_eq!(hosted.refused, 0);
    assert!(hosted.is_quiet(DEPLOYMENT, &BTreeSet::new()));
}

/// A growing `Request::SetTarget` submitted directly behind an in-flight bounded shrinking
/// `Request::SetTarget` on the same queue must stay in strict wire FIFO order so the later grow
/// never overtakes the shrink and gets clobbered when the shrink finishes; meanwhile a switchover
/// snapshot drains pending shrink maintenance cleanly and preserves exact log replay.
#[test]
fn shrinking_set_target_preserves_fifo_against_subsequent_grow_set_target_and_snapshot_replay() {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::ZERO, None);
    let layout = arena_layout(16);
    let mut engine = open_with_layout(&mut hosted, &layout);

    let mut next_id = populate_unheld_tail_blocks(&mut hosted, &mut engine, 8);

    let shrink_id = next_id;
    next_id += 1;
    engine.submit(
        shrink_id,
        Request::SetTarget {
            arena: 0,
            bytes: 64,
        },
    );
    let regrow_id = next_id;
    next_id += 1;
    engine.submit(
        regrow_id,
        Request::SetTarget {
            arena: 0,
            bytes: 512,
        },
    );

    // Turn 1: shrink starts in bounded maintenance; regrow must NOT overtake it!
    let (busy, _) = hosted.turn(DEPLOYMENT, 70);
    assert!(busy);
    assert!(hosted.pool.has_pending_maintenance());
    let early = drain_completions(&mut engine);
    assert!(
        !early
            .iter()
            .any(|(_, (_, comp))| matches!(comp, Completion::Resized { .. })),
        "subsequent grow SetTarget must not overtake an in-flight bounded shrink: {early:?}"
    );

    // Settle all bounded turns and verify strict FIFO: Resized(64) strictly BEFORE Resized(512).
    settle(&mut hosted, 80);
    let settled = drain_completions(&mut engine);
    let resized: Vec<(RequestId, u64)> = settled
        .iter()
        .filter_map(|(lane, (id, comp))| match comp {
            Completion::Resized { bytes } => {
                assert_eq!(*lane, Lane::Hot);
                Some((*id, *bytes))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        resized,
        vec![(RequestId(shrink_id), 64), (RequestId(regrow_id), 512)]
    );
    assert_eq!(hosted.refused, 0);
    assert!(hosted.is_quiet(DEPLOYMENT, &BTreeSet::new()));

    // Verify watch/log replay executes shrinking SetTarget on the exact same bounded path,
    // preserves strict FIFO against a subsequent grow SetTarget, and replays identically.
    let snapshot = newest_snapshot(&mut hosted);
    let mut watched_next = next_id;
    let watched_owner = OwnerId(2);
    engine.submit(
        watched_next,
        Request::Attach {
            owner: watched_owner,
            group: GroupId(0),
        },
    );
    watched_next += 1;
    settle(&mut hosted, 90);
    assert!(matches!(
        engine.completion(),
        (_, Completion::Attached { .. })
    ));
    engine.submit(
        watched_next,
        Request::Grow {
            group: GroupId(0),
            stamp: 2,
            items: vec![(watched_owner, vec![(0, 7 * 64)])],
        },
    );
    watched_next += 1;
    settle(&mut hosted, 91);
    let q = engine.question();
    engine.submit(
        watched_next,
        Request::Reply {
            question: q,
            offsets: (1..=7u64).map(|i| Some(i * 64)).collect(),
            moves: Vec::new(),
        },
    );
    watched_next += 1;
    settle(&mut hosted, 92);
    let _ = drain_completions(&mut engine);
    for (pos, k) in keys(7, 0x66).into_iter().enumerate() {
        engine.submit(
            watched_next,
            Request::Commit {
                owner: watched_owner,
                class: 0,
                at: pos as u32,
                key: k,
                tokens: 64,
                after: vec![(GroupId(0), 2)],
            },
        );
        watched_next += 1;
    }
    engine.complete(2);
    settle(&mut hosted, 93);
    for (_, (_, comp)) in drain_completions(&mut engine) {
        if let Completion::Upcall {
            question,
            migrate: true,
            ..
        } = comp
        {
            engine.submit(
                watched_next,
                Request::Reply {
                    question,
                    offsets: Vec::new(),
                    moves: Vec::new(),
                },
            );
            watched_next += 1;
        }
    }
    engine.submit(
        watched_next,
        Request::Detach {
            owner: watched_owner,
            after: Vec::new(),
        },
    );
    watched_next += 1;
    settle(&mut hosted, 94);
    for (_, (_, comp)) in drain_completions(&mut engine) {
        if let Completion::Upcall {
            question,
            migrate: true,
            ..
        } = comp
        {
            engine.submit(
                watched_next,
                Request::Reply {
                    question,
                    offsets: Vec::new(),
                    moves: Vec::new(),
                },
            );
            watched_next += 1;
        }
    }
    settle(&mut hosted, 94);
    let _ = drain_completions(&mut engine);

    let watched_shrink_id = watched_next;
    watched_next += 1;
    engine.submit(
        watched_shrink_id,
        Request::SetTarget {
            arena: 0,
            bytes: 64,
        },
    );
    let watched_regrow_id = watched_next;
    engine.submit(
        watched_regrow_id,
        Request::SetTarget {
            arena: 0,
            bytes: 384,
        },
    );
    let (busy, _) = hosted.turn(DEPLOYMENT, 95);
    assert!(busy);
    assert!(
        hosted.pool.has_pending_maintenance(),
        "watching shrinking SetTarget must remain bounded"
    );
    let early_watched = drain_completions(&mut engine);
    assert!(
        !early_watched
            .iter()
            .any(|(_, (_, comp))| matches!(comp, Completion::Resized { .. })),
        "watched regrow SetTarget must not overtake in-flight bounded shrink: {early_watched:?}"
    );
    settle(&mut hosted, 100);
    let watched_resized: Vec<(RequestId, u64)> = drain_completions(&mut engine)
        .iter()
        .filter_map(|(lane, (id, comp))| match comp {
            Completion::Resized { bytes } => {
                assert_eq!(*lane, Lane::Hot);
                Some((*id, *bytes))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        watched_resized,
        vec![
            (RequestId(watched_shrink_id), 64),
            (RequestId(watched_regrow_id), 384),
        ]
    );
    let records = hosted.close_log(DEPLOYMENT).unwrap();
    let (mut replayed, mut held) = log::restore(&snapshot, LIMITS).unwrap();
    log::replay(&mut replayed, &mut held, &records).unwrap();
    assert_eq!(image(&replayed), image(&hosted.pool));
}

/// Publishing a trial epoch (`Deployment::commit_update`) promotes every trial-committed entry
/// synchronously even under `maintenance_slice = Duration::ZERO`, so a `Lane::Hot` `Request::Pin`
/// submitted immediately after publish hits on the very first turn without racing background
/// maintenance slices.
#[test]
fn commit_update_publishes_trial_entries_before_next_hot_pin() {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::ZERO, None);
    let serving_layout = log_layout();
    let mut serving = open_with_layout(&mut hosted, &serving_layout);
    let mut trial_layout = log_layout();
    trial_layout.epoch = 2;
    trial_layout.trial = true;
    let mut trial = open_with_layout(&mut hosted, &trial_layout);

    // Trial epoch commits a block on the shared region.
    let key = keys(1, 0x5A)[0];
    trial.submit(
        1,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    settle(&mut hosted, 10);
    assert!(matches!(
        trial.completion(),
        (_, Completion::Attached { .. })
    ));

    trial.submit(
        2,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 1)])],
        },
    );
    settle(&mut hosted, 20);
    // `serving` opened the shared region first and is its allocator lessee, so the allocator
    // upcall for `trial`'s `Grow` arrives on `serving` and `trial` receives `Completion::Place`.
    let question = serving.question();
    serving.submit(
        1,
        Request::Reply {
            question,
            offsets: vec![Some(0)],
            moves: Vec::new(),
        },
    );
    settle(&mut hosted, 30);
    assert!(matches!(trial.completion(), (_, Completion::Place { .. })));
    assert!(matches!(
        serving.completion(),
        (RequestId(0), Completion::Fixed { fixed: true, .. })
    ));

    trial.submit(
        4,
        Request::Commit {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            key,
            tokens: 16,
            after: Vec::new(),
        },
    );
    settle(&mut hosted, 40);
    assert_eq!(trial.completion(), (RequestId(4), Completion::Committed));

    // Before publish, the serving epoch must not observe the trial entry (R8).
    serving.submit(
        2,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    settle(&mut hosted, 50);
    let attached = serving.completion();
    assert!(
        matches!(attached, (RequestId(2), Completion::Attached { .. })),
        "unexpected completion for serving Attach: {attached:?}"
    );

    let pin = Request::Pin {
        owner: OwnerId(1),
        class: 0,
        at: 0,
        keys: vec![key],
    };
    serving.submit(3, pin.clone());
    settle(&mut hosted, 60);
    assert_eq!(
        serving.completion(),
        (
            RequestId(3),
            Completion::Pinned {
                blocks: Vec::new(),
                host: 0,
            }
        )
    );

    // Publish epoch 2, then immediately submit a `Lane::Hot` `Pin` BEFORE any maintenance turn.
    let _notices = hosted.commit_update(DEPLOYMENT, 2);
    assert!(
        !hosted.pool.has_pending_maintenance(),
        "commit_update must promote trial entries synchronously before Publish returns"
    );
    serving.submit_on(Lane::Hot, 4, pin);
    let _ = hosted.turn(DEPLOYMENT, 70);
    assert!(
        matches!(
            serving.completion_with_lane(),
            (Lane::Hot, (RequestId(4), Completion::Pinned { blocks, .. })) if blocks.len() == 1
        ),
        "serving epoch must observe trial-committed entry on the very first turn after commit_update"
    );
}

/// Regression for Defect 4a (same-turn race): when a paged streaming-follow `Request::Import`
/// completes allocator placement (`Reply`) earlier in a `Deployment::turn()` and its importing
/// owner is detached (`Request::Detach`) later in the **same** turn, `Deployment::turn()` must
/// settle the orphaned import inside the pool without emitting `Notice::StartImport` (which would
/// otherwise observe no owner / empty destination memory) or a stray `Notice::StopTask`, while
/// delivering `Completion::Followed { done: true }` in that same turn and preserving handover log
/// replay equivalence.
#[test]
fn same_turn_import_start_and_owner_detach_settles_without_start_import_notice() {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::from_millis(5), None);
    let (client, opened, descriptors) = hosted
        .open(DEPLOYMENT, &layout(VERSIONS.newest()))
        .expect("open deployment");
    assert_eq!(opened.version, Some(VERSIONS.newest()));
    let mut descriptors = descriptors.into_iter();
    let pair = QueuePair::open(QueueDescriptors::take(&mut descriptors).unwrap(), true).unwrap();
    let mut engine = Engine {
        pair,
        completed: opened.registers[0].completed[0] as usize,
    };

    // Attach lender owner 1 on group 0 and follower owner 2 on group 1, grow + commit block 0 on
    // owner 1.
    engine.submit(
        1,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    engine.submit(
        2,
        Request::Attach {
            owner: OwnerId(2),
            group: GroupId(1),
        },
    );
    engine.submit(
        3,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0u8, 1)])],
        },
    );
    settle(&mut hosted, 10);
    assert!(matches!(
        engine.completion(),
        (RequestId(1), Completion::Attached { .. })
    ));
    assert!(matches!(
        engine.completion(),
        (RequestId(2), Completion::Attached { .. })
    ));
    let q_lender = engine.question();
    engine.submit(
        4,
        Request::Reply {
            question: q_lender,
            offsets: vec![Some(0)],
            moves: Vec::new(),
        },
    );
    engine.submit(
        5,
        Request::Commit {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            key: Key([0xAB; 32]),
            tokens: 1,
            after: Vec::new(),
        },
    );
    settle(&mut hosted, 20);
    let commit_comps = drain_completions(&mut engine);
    assert!(
        commit_comps
            .iter()
            .any(|(_, (id, c))| *id == RequestId(5) && *c == Completion::Committed),
        "lender Commit must complete before streaming follow starts: {commit_comps:?}"
    );

    // Start handover log right before the same-turn Reply + Detach race to verify deterministic
    // replay equivalence across exec switchover.
    let snapshot = newest_snapshot(&mut hosted);

    // Submit streaming follow Import on owner 2; it waits on allocator Upcall.
    let follow_id = 6u64;
    engine.submit(
        follow_id,
        Request::Import {
            owner: OwnerId(2),
            tables: vec![(0, 0, 1)],
            lender: storage::runtime::Lender {
                endpoint: None,
                session: client,
                owner: OwnerId(1),
            },
            follow: true,
            transport: storage::runtime::TransportCode(0),
            trace: 7,
        },
    );
    let (_, notices_pre) = hosted.turn(DEPLOYMENT, 30);
    assert!(
        notices_pre.is_empty(),
        "paged follow must await Reply before starting (got {} notices)",
        notices_pre.len()
    );
    let q_follow = engine.question();

    // Same-turn race: queue BOTH `Reply(Place)` (pushing the follow task into `started` while
    // owner 2 is still attached) AND `Detach(owner 2)` (removing owner 2 later in the same turn).
    let detach_id = 8u64;
    engine.submit(
        7,
        Request::Reply {
            question: q_follow,
            offsets: vec![Some(64)],
            moves: Vec::new(),
        },
    );
    engine.submit(
        detach_id,
        Request::Detach {
            owner: OwnerId(2),
            after: Vec::new(),
        },
    );
    let (_, notices) = hosted.turn(DEPLOYMENT, 40);
    assert!(
        !notices.iter().any(|n| matches!(
            n,
            Notice::StartImport { .. } | Notice::StartTask { .. } | Notice::StopTask { .. }
        )),
        "same-turn detached import must settle internally without StartImport/StartTask/StopTask"
    );

    let comps = drain_completions(&mut engine);
    assert!(
        comps
            .iter()
            .any(|(_, (id, c))| *id == RequestId(detach_id) && *c == Completion::Done),
        "Detach must complete Done: {comps:?}"
    );
    assert!(
        comps.iter().any(|(_, (id, c))| {
            *id == RequestId(follow_id)
                && matches!(
                    c,
                    Completion::Followed {
                        blocks,
                        pages,
                        done: true,
                    } if blocks.is_empty() && pages.is_empty()
                )
        }),
        "same-turn settled follow must deliver terminal Followed(done=true) in the same turn: {comps:?}"
    );
    assert_eq!(hosted.refused, 0);
    assert!(hosted.is_quiet(DEPLOYMENT, &BTreeSet::new()));

    let records = hosted.close_log(DEPLOYMENT).unwrap();
    let (mut replayed, mut held) = log::restore(&snapshot, LIMITS).unwrap();
    log::replay(&mut replayed, &mut held, &records).unwrap();
    assert_eq!(image(&replayed), image(&hosted.pool));
}

/// Regression for the permanent switchover boundary leak: when a session stalls on a paged
/// `Request::Import` allocator upcall past its transfer deadline (`Deadline::Passed`) and is then
/// closed on rollback, `Deployment` must settle the unstarted import cleanly, leave zero copies in
/// flight or retired blocks, return `is_quiet == true` (with `busy_reason == None`), and replay
/// bit-identically across a switchover log.
#[test]
fn closing_session_with_paged_import_in_placing_and_expired_deadline_stays_quiet_and_replays() {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::from_millis(5), None);
    let (client, opened, descriptors) = hosted
        .open(DEPLOYMENT, &layout(VERSIONS.newest()))
        .expect("open deployment");
    let mut descriptors = descriptors.into_iter();
    let pair = QueuePair::open(QueueDescriptors::take(&mut descriptors).unwrap(), true).unwrap();
    let mut engine = Engine {
        pair,
        completed: opened.registers[0].completed[0] as usize,
    };

    engine.submit(
        1,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    engine.submit(
        2,
        Request::Attach {
            owner: OwnerId(2),
            group: GroupId(1),
        },
    );
    engine.submit(
        3,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0u8, 1)])],
        },
    );
    settle(&mut hosted, 10);
    assert!(matches!(
        engine.completion(),
        (RequestId(1), Completion::Attached { .. })
    ));
    assert!(matches!(
        engine.completion(),
        (RequestId(2), Completion::Attached { .. })
    ));
    let q_lender = engine.question();
    engine.submit(
        4,
        Request::Reply {
            question: q_lender,
            offsets: vec![Some(0)],
            moves: Vec::new(),
        },
    );
    engine.submit(
        5,
        Request::Commit {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            key: Key([0xCD; 32]),
            tokens: 1,
            after: Vec::new(),
        },
    );
    settle(&mut hosted, 20);
    let _ = drain_completions(&mut engine);

    let snapshot = newest_snapshot(&mut hosted);

    // Submit paged Import on owner 2 and leave its allocator Upcall unanswered.
    engine.submit(
        6,
        Request::Import {
            owner: OwnerId(2),
            tables: vec![(0, 0, 1)],
            lender: storage::runtime::Lender {
                endpoint: None,
                session: client,
                owner: OwnerId(1),
            },
            follow: false,
            transport: storage::runtime::TransportCode(0),
            trace: 17,
        },
    );
    let (_, notices_pre) = hosted.turn(DEPLOYMENT, 30);
    assert!(
        notices_pre.is_empty(),
        "paged import must wait for Reply before starting"
    );
    let _q_unanswered = engine.question();

    // Stall past the transfer deadline so `BufferPool::tick` transitions the pending import to
    // `Deadline::Passed`, then close the session without answering the allocator upcall.
    let (_, _) = hosted.turn(DEPLOYMENT, 30 + LIMITS.0 + 100);
    let (closed, _) = hosted.close(DEPLOYMENT, client);
    assert!(closed, "open session must close");
    settle(&mut hosted, 30 + LIMITS.0 + 200);

    assert!(
        hosted.is_quiet(DEPLOYMENT, &BTreeSet::new()),
        "deployment must be quiet after closing a session with an unstarted paged import: {:?}",
        hosted.busy_reason(DEPLOYMENT, &BTreeSet::new())
    );
    assert!(
        hosted.busy_reason(DEPLOYMENT, &BTreeSet::new()).is_none(),
        "quiet deployment must report no busy_reason"
    );
    assert!(
        hosted.listing(DEPLOYMENT).copies.is_empty(),
        "closed session must leave zero copies in flight: {:?}",
        hosted.listing(DEPLOYMENT).copies
    );

    let records = hosted.close_log(DEPLOYMENT).unwrap();
    let (mut replayed, mut held) = log::restore(&snapshot, LIMITS).unwrap();
    log::replay(&mut replayed, &mut held, &records).unwrap();
    assert_eq!(image(&replayed), image(&hosted.pool));
}

/// Regression for a closed-session server task still queued in `outbox.started`: if a server task
/// (`Request::Prefetch` with a deadline) enters `outbox.started` before `Deployment::close` runs
/// and is then drained by `Deployment::turn`, `Deployment::turn` must settle it inside the pool
/// rather than dropping it in `Deployment::start` when `pool.epoch(client)` returns `None`.
#[test]
fn closed_session_task_in_outbox_started_settles_on_turn_without_leaking() {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::from_millis(5), None);
    let (client, opened, descriptors) = hosted
        .open(DEPLOYMENT, &layout(VERSIONS.newest()))
        .expect("open deployment");
    let mut descriptors = descriptors.into_iter();
    let pair = QueuePair::open(QueueDescriptors::take(&mut descriptors).unwrap(), true).unwrap();
    let _engine = Engine {
        pair,
        completed: opened.registers[0].completed[0] as usize,
    };

    let snapshot = newest_snapshot(&mut hosted);

    // Queue a deadline-bearing Prefetch task directly into `pool` (leaving it unpopped in
    // `outbox.started`) and close the session before `Deployment::turn` drains `outbox.started`.
    let prefetch_id = RequestId(1);
    let request = Request::Prefetch {
        group: GroupId(0),
        class: 0,
        units: 0,
        keys: vec![Key([0xEF; 32])],
        deadline: 500,
    };
    let mut record = Vec::new();
    request.encode(prefetch_id, &mut record);
    hosted.watch.acted(DEPLOYMENT, || {
        Input::Request((client, 0), usize::MAX, record)
    });
    Machine::take(
        &mut hosted.pool,
        PoolInput::Request {
            queue: (client, 0),
            id: prefetch_id,
            request,
            budget: usize::MAX,
        },
    );
    let (closed, _) = hosted.close(DEPLOYMENT, client);
    assert!(closed, "open session must close");

    let (_, notices) = hosted.turn(DEPLOYMENT, 50);
    assert!(
        !notices.iter().any(|n| matches!(
            n,
            Notice::StartTask { .. } | Notice::StartImport { .. } | Notice::StopTask { .. }
        )),
        "closed-session unstarted task must settle without emitting StartTask/StopTask"
    );
    settle(&mut hosted, 60);

    assert!(
        hosted.is_quiet(DEPLOYMENT, &BTreeSet::new()),
        "deployment must be quiet after settling a closed-session task from outbox.started: {:?}",
        hosted.busy_reason(DEPLOYMENT, &BTreeSet::new())
    );
    assert!(
        hosted.listing(DEPLOYMENT).copies.is_empty(),
        "settled task must leave zero copies in flight: {:?}",
        hosted.listing(DEPLOYMENT).copies
    );

    let records = hosted.close_log(DEPLOYMENT).unwrap();
    let (mut replayed, mut held) = log::restore(&snapshot, LIMITS).unwrap();
    log::replay(&mut replayed, &mut held, &records).unwrap();
    assert_eq!(image(&replayed), image(&hosted.pool));
}

/// End-to-end segmented maintenance regression under live `Trace` + switchover `Log`:
/// cold `Evict` with interleaved hot traffic, bounded shrinking `SetTarget` with deferred grow,
/// bounded `roll_back` sweep, and a mid-drain `close` flushed by `boundary()` all execute on the
/// single segmented path, record `Input::StepMaintenance`, replay bit-identically via `log::replay`,
/// and (under `--features verification`) replay cleanly via `replay::replay` with every completion
/// matching and `step-maintenance` transitions emitted.
#[test]
fn segmented_maintenance_trace_and_log_replay_identical_across_slices_and_boundary() {
    let trace_dir = tempfile::tempdir().unwrap();
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::ZERO, Some(trace_dir.path()));

    // Open serving epoch 1 with 16 KV units and populate 8 cached blocks.
    let layout_e1 = arena_layout(16);
    let mut engine1 = open_with_layout(&mut hosted, &layout_e1);
    let mut next_id = populate_unheld_tail_blocks(&mut hosted, &mut engine1, 8);

    // 1) Cold batch Evict spanning multiple turns with interleaved hot Attach/Detach.
    let evict_id = next_id;
    next_id += 1;
    engine1.submit(
        evict_id,
        Request::Evict {
            keys: keys(3, 0x91),
        },
    );
    let attach_id = next_id;
    next_id += 1;
    engine1.submit(
        attach_id,
        Request::Attach {
            owner: OwnerId(10),
            group: GroupId(0),
        },
    );
    let (busy, _) = hosted.turn(DEPLOYMENT, 100);
    assert!(busy);
    assert_eq!(
        engine1.completion_with_lane(),
        (
            Lane::Hot,
            (RequestId(attach_id), Completion::Attached { slot: 1 })
        )
    );
    let (busy, _) = hosted.turn(DEPLOYMENT, 101);
    assert!(busy);
    assert!(hosted.pool.has_pending_maintenance());
    let detach_id = next_id;
    next_id += 1;
    engine1.submit(
        detach_id,
        Request::Detach {
            owner: OwnerId(10),
            after: Vec::new(),
        },
    );
    let (busy, _) = hosted.turn(DEPLOYMENT, 102);
    assert!(busy);
    assert_eq!(
        engine1.completion_with_lane(),
        (Lane::Hot, (RequestId(detach_id), Completion::Done))
    );
    settle(&mut hosted, 105);
    assert_eq!(
        engine1.completion_with_lane(),
        (
            Lane::Cold,
            (
                RequestId(evict_id),
                Completion::Evicted { keys: Vec::new() }
            )
        )
    );

    // 2) Start switchover snapshot + log while Trace is also active.
    let snapshot = newest_snapshot(&mut hosted);

    // 3) Bounded shrinking SetTarget + deferred regrow SetTarget under both Trace and Log.
    let shrink_id = next_id;
    next_id += 1;
    engine1.submit(
        shrink_id,
        Request::SetTarget {
            arena: 0,
            bytes: 64,
        },
    );
    let regrow_id = next_id;
    engine1.submit(
        regrow_id,
        Request::SetTarget {
            arena: 0,
            bytes: 512,
        },
    );
    let (busy, _) = hosted.turn(DEPLOYMENT, 110);
    assert!(busy);
    assert!(hosted.pool.has_pending_maintenance());
    settle(&mut hosted, 120);
    let resized: Vec<(RequestId, u64)> = drain_completions(&mut engine1)
        .iter()
        .filter_map(|(lane, (id, comp))| match comp {
            Completion::Resized { bytes } => {
                assert_eq!(*lane, Lane::Hot);
                Some((*id, *bytes))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        resized,
        vec![(RequestId(shrink_id), 64), (RequestId(regrow_id), 512)]
    );

    // Take an intermediate log batch mid-session.
    let batch = hosted.take_log();
    assert!(!batch.is_empty());

    // 4) Open a trial epoch 2 sharing its own KV region, populate 4 trial blocks, close it
    // (`budget = 0`) and immediately call `roll_back(2)` (`budget = 0`) so both `CloseRegion` and
    // `RollBackSweep` are queued; step one turn, then place the handover boundary while
    // maintenance is actively pending so `boundary()` drains via recorded
    // `Input::StepMaintenance(usize::MAX)`.
    let mut layout_e2 = arena_layout(8);
    layout_e2.epoch = 2;
    layout_e2.trial = true;
    layout_e2.regions[0].name = "units-e2".into();
    layout_e2.regions[0].space = "units-e2".into();
    layout_e2.regions[1].name = "slots-e2".into();
    layout_e2.regions[1].space = "slots-e2".into();
    let (client2, opened2, descriptors2) = hosted.open(DEPLOYMENT, &layout_e2).unwrap();
    let mut descriptors2 = descriptors2.into_iter();
    let pair2 = QueuePair::open(QueueDescriptors::take(&mut descriptors2).unwrap(), true).unwrap();
    let mut engine2 = Engine {
        pair: pair2,
        completed: opened2.registers[0].completed[0] as usize,
    };
    let _ = populate_unheld_tail_blocks(&mut hosted, &mut engine2, 4);

    // Close trial session 2 (`budget = 0`), then roll back trial epoch 2 (`budget = 0`), step one
    // bounded maintenance slice, and place the handover boundary mid-drain.
    let (closed, _) = hosted.close(DEPLOYMENT, client2);
    assert!(closed);
    assert!(hosted.pool.has_pending_maintenance());
    hosted.roll_back(DEPLOYMENT, 2);
    assert!(hosted.pool.has_pending_maintenance());
    let (busy, _) = hosted.turn(DEPLOYMENT, 130);
    assert!(busy);
    assert!(hosted.pool.has_pending_maintenance());

    let mut fds = Vec::new();
    let mut notices = Vec::new();
    let boundary = hosted.boundary(DEPLOYMENT, &mut fds, &mut notices).unwrap();
    assert!(
        !hosted.pool.has_pending_maintenance(),
        "boundary must drain queued maintenance via recorded StepMaintenance"
    );

    // Verify switchover log replay reproduces the exact predecessor pool image.
    let (mut replayed, mut held) = log::restore(&snapshot, LIMITS).unwrap();
    log::replay(&mut replayed, &mut held, &batch).unwrap();
    log::replay(&mut replayed, &mut held, &boundary.records).unwrap();
    assert_eq!(
        image(&replayed),
        image(&hosted.pool),
        "log replay after segmented maintenance + boundary drain diverged"
    );

    // Flush the Trace and verify recorded `Input::StepMaintenance` slices (both bounded and drain).
    hosted.flush_watch(DEPLOYMENT);
    let (inputs_path, _) = crate::buffer_pool::trace::files(trace_dir.path(), DEPLOYMENT);
    let raw = std::fs::read(&inputs_path).unwrap();
    let mut saw_bounded_step = false;
    let mut saw_drain_step = false;
    for (_, kind, body) in crate::buffer_pool::trace::frames(&raw).unwrap() {
        if kind == crate::buffer_pool::trace::CLOCK {
            continue;
        }
        if let crate::buffer_pool::trace::Input::StepMaintenance(budget) =
            crate::buffer_pool::trace::Input::decode(kind, body).unwrap()
        {
            if budget == usize::MAX {
                saw_drain_step = true;
            } else if budget > 0 {
                saw_bounded_step = true;
            }
        }
    }
    assert!(
        saw_bounded_step,
        "trace must record bounded Input::StepMaintenance slices"
    );
    assert!(
        saw_drain_step,
        "trace must record Input::StepMaintenance(usize::MAX) boundary drain"
    );

    #[cfg(feature = "verification")]
    {
        let mut states = Vec::new();
        let (replayed_steps, _) =
            crate::buffer_pool::replay::replay(&inputs_path, Some(&mut states)).unwrap();
        assert!(replayed_steps > 0);
        let text = String::from_utf8(states).unwrap();
        assert!(
            text.contains(" step-maintenance budget="),
            "replay states must emit step-maintenance steps"
        );
    }
}

/// One group's session over a KV arena of eight 64-byte units and a slot-row region of eight: the
/// layout of each session of an update, the serving epoch's and its target's alike.
fn update_layout() -> Open {
    let mut open = arena_layout(8);
    open.regions[1].units = 8;
    open.regions[1].limit = 9;
    open
}

/// A deployment in the preparation of an update, with the hot time budget `slice`: two importing
/// sessions, opened first so a hot pass reads their queue pairs before the serving session's,
/// each with two owners attached (11 and 12, 21 and 22); and the serving session, which holds the
/// arena's lease, so its allocator is asked for every page, and whose owner 1 holds one committed
/// block that an import may read while the owner runs. Returns the deployment, the importing
/// engines, the serving engine and the serving session's number.
fn preparing_update(slice: Duration) -> (Deployment, [Engine; 2], Engine, ClientId) {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, slice, None);
    let layout = update_layout();
    let mut importers = [
        open_with_layout(&mut hosted, &layout),
        open_with_layout(&mut hosted, &layout),
    ];
    let serving_client = hosted.next;
    let mut serving = open_with_layout(&mut hosted, &layout);

    serving.submit(1, Request::Lease { arena: 0 });
    serving.submit(
        2,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    serving.submit(
        3,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 1)])],
        },
    );
    settle(&mut hosted, 10);
    let asked = questions(&drain_completions(&mut serving));
    assert_eq!(asked.len(), 1, "the serving step's page is asked for");
    serving.submit(
        4,
        Request::Reply {
            question: asked[0].0,
            offsets: vec![Some(0)],
            moves: Vec::new(),
        },
    );
    serving.submit(
        5,
        Request::Commit {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            key: Key([0xC0; 32]),
            tokens: 64,
            after: Vec::new(),
        },
    );
    settle(&mut hosted, 20);
    assert!(
        drain_completions(&mut serving).iter().any(
            |(_, (id, completion))| *id == RequestId(5) && *completion == Completion::Committed
        ),
        "the serving owner's block is committed before any import reads it"
    );

    for (importer, owners) in importers.iter_mut().zip([[11, 12], [21, 22]]) {
        for (number, owner) in (1..).zip(owners) {
            importer.submit(
                number,
                Request::Attach {
                    owner: OwnerId(owner),
                    group: GroupId(0),
                },
            );
        }
    }
    settle(&mut hosted, 30);
    for importer in &mut importers {
        let attached = drain_completions(importer);
        assert!(
            attached.len() == 2
                && attached
                    .iter()
                    .all(|(_, (_, completion))| matches!(completion, Completion::Attached { .. })),
            "the importing owners attach: {attached:?}"
        );
    }

    (hosted, importers, serving, serving_client)
}

/// The import of the serving owner's committed block into `owner`'s table.
fn import_of(serving_client: ClientId, owner: u64) -> Request {
    Request::Import {
        owner: OwnerId(owner),
        tables: vec![(0, 0, 1)],
        lender: storage::runtime::Lender {
            endpoint: None,
            session: serving_client,
            owner: OwnerId(1),
        },
        follow: false,
        transport: storage::runtime::TransportCode(0),
        trace: 0,
    }
}

/// An import of a lend that does not stand, which the pool fails as it takes it.
fn failing_import(serving_client: ClientId, owner: u64) -> Request {
    Request::Import {
        owner: OwnerId(owner),
        tables: vec![(0, 0, 1)],
        lender: storage::runtime::Lender {
            endpoint: None,
            session: serving_client,
            owner: OwnerId(99),
        },
        follow: false,
        transport: storage::runtime::TransportCode(0),
        trace: 0,
    }
}

/// The allocator questions among `completions`, in order, each with the owners of every demand it
/// asks for (a coalesced `Upcall` may carry multiple demands in FIFO order).
fn questions(completions: &[(Lane, (RequestId, Completion))]) -> Vec<(u64, Vec<OwnerId>)> {
    completions
        .iter()
        .filter_map(|(_, (_, completion))| match completion {
            Completion::Upcall {
                question, demands, ..
            } => Some((
                *question,
                demands.iter().map(|demand| demand.owner).collect(),
            )),
            _ => None,
        })
        .collect()
}

/// Answers the lessee's questions until the pool asks no more, the first being `asked`, each
/// demand with the next free page of the arena. The ledger asks questions in the order the pool
/// took the requests behind them (coalescing consecutive same-arena queued demands), so the owners
/// across the questions, returned with the number of imports started, are those requests in the
/// exact order the pool took them.
fn answer_questions(
    hosted: &mut Deployment,
    serving: &mut Engine,
    asked: Vec<(u64, Vec<OwnerId>)>,
) -> (Vec<OwnerId>, usize) {
    let mut waiting: VecDeque<(u64, Vec<OwnerId>)> = asked.into();
    let mut order = Vec::new();
    let mut started = 0;
    let mut number = 100;
    let mut offset = 64;

    while let Some((question, owners)) = waiting.pop_front() {
        let mut offsets = Vec::with_capacity(owners.len());
        for owner in owners {
            order.push(owner);
            offsets.push(Some(offset));
            offset += 64;
        }
        serving.submit(
            number,
            Request::Reply {
                question,
                offsets,
                moves: Vec::new(),
            },
        );
        number += 1;

        loop {
            let (busy, notices) = hosted.turn(DEPLOYMENT, 1_000);
            started += notices
                .iter()
                .filter(|notice| matches!(notice, Notice::StartImport { .. }))
                .count();
            if !busy {
                break;
            }
        }
        waiting.extend(questions(&drain_completions(serving)));
    }

    (order, started)
}

/// While an update's target imports, a serving step's `Grow` is taken before every import that
/// waits, on whichever queue pairs they were submitted and however early a hot pass reads those:
/// the allocator is asked for the step's page first, then for the imports' pages, the importing
/// queue pairs taking turns and each in the order of its submissions; and every import starts.
#[test]
fn an_online_request_is_taken_before_the_imports_that_wait() {
    let (mut hosted, mut importers, mut serving, serving_client) =
        preparing_update(Duration::from_secs(1));

    importers[0].submit(3, import_of(serving_client, 11));
    importers[0].submit(4, import_of(serving_client, 12));
    importers[1].submit(3, import_of(serving_client, 21));
    importers[1].submit(4, import_of(serving_client, 22));
    serving.submit(
        6,
        Request::Grow {
            group: GroupId(0),
            stamp: 2,
            // Past the 64 positions of the owner's first block: the step needs a second one.
            items: vec![(OwnerId(1), vec![(0, 65)])],
        },
    );
    let (busy, _) = hosted.turn(DEPLOYMENT, 40);
    assert!(busy);

    let completions = drain_completions(&mut serving);
    let asked = questions(&completions);
    assert_eq!(
        asked
            .iter()
            .flat_map(|(_, owners)| owners.iter().copied())
            .collect::<Vec<_>>(),
        [OwnerId(1)],
        "the first question asks for the serving step's page: {completions:?}"
    );
    let (order, started) = answer_questions(&mut hosted, &mut serving, asked);
    assert_eq!(
        order,
        [1, 11, 21, 12, 22].map(OwnerId),
        "the imports follow the serving step, their queue pairs in turn"
    );
    assert_eq!(started, 4, "every import starts once its page is placed");
    assert_eq!(hosted.refused, 0);
}

/// With the hot time budget spent (a zero slice spends it at once), a turn takes one import. An
/// online request submitted while the pool worked on that import is taken at the next turn before
/// any other import: only the import already taken stands before it, although both importing
/// queue pairs still hold imports and a hot pass reads them first.
#[test]
fn only_an_import_already_taken_stands_before_an_online_request() {
    let (mut hosted, mut importers, mut serving, serving_client) = preparing_update(Duration::ZERO);

    importers[0].submit(3, import_of(serving_client, 11));
    importers[0].submit(4, import_of(serving_client, 12));
    importers[1].submit(3, import_of(serving_client, 21));
    importers[1].submit(4, import_of(serving_client, 22));
    let (busy, _) = hosted.turn(DEPLOYMENT, 40);
    assert!(busy, "the imports that wait keep the thread awake");
    let asked = questions(&drain_completions(&mut serving));
    assert_eq!(
        asked
            .iter()
            .flat_map(|(_, owners)| owners.iter().copied())
            .collect::<Vec<_>>(),
        [OwnerId(11)],
        "the turn takes the first import"
    );

    serving.submit(
        6,
        Request::Grow {
            group: GroupId(0),
            stamp: 2,
            // Past the 64 positions of the owner's first block: the step needs a second one.
            items: vec![(OwnerId(1), vec![(0, 65)])],
        },
    );
    let (order, started) = answer_questions(&mut hosted, &mut serving, asked);
    assert_eq!(
        order,
        [11, 1, 21, 12, 22].map(OwnerId),
        "the serving step follows the one import taken before it"
    );
    assert_eq!(started, 4);
    assert_eq!(hosted.refused, 0);
}

/// Imports alone advance as fast as the hot time budget lets requests: with no online request,
/// one turn takes every import that waits, and each is answered in the order its queue pair
/// submitted it.
#[test]
fn imports_alone_are_taken_within_the_hot_time_budget() {
    let (mut hosted, mut importers, _serving, serving_client) =
        preparing_update(Duration::from_secs(1));

    importers[0].submit(3, failing_import(serving_client, 11));
    importers[0].submit(4, failing_import(serving_client, 12));
    importers[1].submit(3, failing_import(serving_client, 21));
    let (busy, _) = hosted.turn(DEPLOYMENT, 40);
    assert!(busy);

    assert_eq!(
        drain_completions(&mut importers[0]),
        [
            (Lane::Hot, (RequestId(3), Completion::Failed)),
            (Lane::Hot, (RequestId(4), Completion::Failed)),
        ]
    );
    assert_eq!(
        drain_completions(&mut importers[1]),
        [(Lane::Hot, (RequestId(3), Completion::Failed))]
    );
}

/// Online requests that never pause do not starve the imports: with the hot time budget spent at
/// every turn and an online request taken at every turn, each turn still takes one import that
/// waits, and the requests a queue pair submitted behind an import are answered after it, in the
/// queue pair's order.
#[test]
fn imports_advance_under_online_requests_that_never_pause() {
    let (mut hosted, mut importers, mut serving, serving_client) = preparing_update(Duration::ZERO);

    importers[0].submit(3, failing_import(serving_client, 11));
    importers[0].submit(
        4,
        Request::Detach {
            owner: OwnerId(12),
            after: Vec::new(),
        },
    );
    importers[0].submit(5, failing_import(serving_client, 11));
    importers[1].submit(3, failing_import(serving_client, 21));
    importers[1].submit(4, failing_import(serving_client, 22));

    let mut answered: [Vec<(RequestId, Completion)>; 2] = [Vec::new(), Vec::new()];
    for turn in 0..4 {
        serving.submit(6 + turn, Request::Lease { arena: 0 });
        let (busy, _) = hosted.turn(DEPLOYMENT, 40 + turn);
        assert!(busy);
        assert_eq!(
            drain_completions(&mut serving),
            [(Lane::Hot, (RequestId(6 + turn), Completion::Done))],
            "the online request of turn {turn} is answered in its turn"
        );

        for (importer, answered) in importers.iter_mut().zip(&mut answered) {
            answered.extend(
                drain_completions(importer)
                    .into_iter()
                    .map(|(_, response)| response),
            );
        }
        let failed = answered
            .iter()
            .flatten()
            .filter(|(_, completion)| *completion == Completion::Failed)
            .count();
        assert_eq!(
            failed,
            usize::try_from(turn).unwrap() + 1,
            "each turn takes one import beside its online request: {answered:?}"
        );
    }

    assert_eq!(
        answered[0],
        [
            (RequestId(3), Completion::Failed),
            (RequestId(4), Completion::Done),
            (RequestId(5), Completion::Failed),
        ],
        "the first importing queue pair is answered in the order it submitted"
    );
    assert_eq!(
        answered[1],
        [
            (RequestId(3), Completion::Failed),
            (RequestId(4), Completion::Failed),
        ]
    );
}

/// One group's session of epoch `epoch` whose KV arena region `units` grows by granted segments
/// of four 64-byte units each, up to eight units, beside the slot-row region of two.
fn segmented_layout(epoch: u64) -> Open {
    let mut open = log_layout();
    open.epoch = epoch;
    open.regions[0].units = 0;
    open.regions[0].limit = 8;
    open
}

/// The holders of the deployment's segments while epochs 1 and 2 are live: nothing of this
/// host's ledger holds a segment's storage.
fn live_epochs() -> crate::server::holders::SegmentHolders {
    use std::sync::{Arc, Mutex};

    use crate::server::holders::{SegmentHolders, SegmentIndex};

    SegmentHolders::new(
        [1, 2].into(),
        0,
        Arc::new(Mutex::new(SegmentIndex::default())),
    )
}

/// The successor of a handover reached from `snapshot` and the boundary the predecessor `hosted`
/// places now, serving the queue pairs it handed over.
fn hand_over(hosted: &mut Deployment, snapshot: &[u8]) -> io::Result<Deployment> {
    let mut descriptors = Vec::new();
    let mut notices = Vec::new();
    let boundary = hosted
        .boundary(DEPLOYMENT, &mut descriptors, &mut notices)
        .unwrap();
    let restored = log::restore(snapshot, LIMITS).unwrap();
    Deployment::take_over(
        DEPLOYMENT,
        restored,
        boundary,
        &mut descriptors.into_iter(),
        LIMITS,
        Duration::ZERO,
    )
}

/// A grant and a withdrawal made on behalf of an epoch between the snapshot and the boundary,
/// while sessions of two epochs map the region, change the successor's pool as they changed the
/// predecessor's: the epoch-scoped mapped caps of both sessions reach the successor, and the
/// question the predecessor asked before the boundary is answered to the successor, which places
/// the page and goes on serving.
#[test]
fn segments_granted_and_withdrawn_for_an_epoch_reach_the_successor_and_its_answers() {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::ZERO, None);
    let mut serving = open_with_layout(&mut hosted, &segmented_layout(1));
    let segment = |epoch, ordinal| Segment { epoch, ordinal };
    let holders = live_epochs();
    hosted
        .grant(
            DEPLOYMENT,
            "units",
            Grant {
                epoch: 1,
                first: 0,
                run: vec![(segment(1, 0), 4), (segment(1, 1), 4)],
            },
            &holders.read(),
        )
        .unwrap();
    let _target = open_with_layout(&mut hosted, &segmented_layout(2));

    let snapshot = newest_snapshot(&mut hosted);

    // Epoch 1 gives back units 4..8 and epoch 2 grants them again: only epoch 1's session maps
    // less, and only epoch 2's maps the new entry.
    hosted
        .withdraw(DEPLOYMENT, "units", segment(1, 1), Some(1))
        .unwrap();
    hosted
        .grant(
            DEPLOYMENT,
            "units",
            Grant {
                epoch: 2,
                first: 4,
                run: vec![(segment(2, 1), 4)],
            },
            &holders.read(),
        )
        .unwrap();

    // The serving engine sizes its arena to the four units its session maps and its allocator
    // is asked for a page before the boundary.
    serving.submit(
        1,
        Request::SetTarget {
            arena: 0,
            bytes: 256,
        },
    );
    settle(&mut hosted, 5);
    assert_eq!(
        serving.completion(),
        (RequestId(1), Completion::Resized { bytes: 256 })
    );
    serving.submit(
        2,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    serving.submit(
        3,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 64)])],
        },
    );
    settle(&mut hosted, 10);
    assert_eq!(
        serving.completion(),
        (RequestId(2), Completion::Attached { slot: 1 })
    );
    let question = serving.question();

    let mut successor = hand_over(&mut hosted, &snapshot).unwrap();
    assert!(
        image(&successor.pool) == image(&hosted.pool),
        "the successor's pool differs from the predecessor's at the boundary"
    );

    // The answer reaches the successor, which places the page the question asked for.
    serving.submit(
        4,
        Request::Reply {
            question,
            offsets: vec![Some(0)],
            moves: Vec::new(),
        },
    );
    settle(&mut successor, 20);
    assert!(matches!(
        serving.completion(),
        (RequestId(3), Completion::Place { .. })
    ));
    assert_eq!(successor.refused, 0);
    assert!(successor.is_quiet(DEPLOYMENT, &BTreeSet::new()));
}

/// A lease taken over between the snapshot and the boundary displaces the previous lessee's open
/// question in the successor as in the predecessor: once the previous lessee takes the lease
/// back, its `SetTarget` on the arena completes in the successor instead of waiting behind the
/// displaced question, its late reply to that question is absorbed without a refusal, and the
/// successor stays quiet, so a later handover can place its boundary.
#[test]
fn a_lease_taken_over_in_the_log_displaces_the_same_question_in_the_successor() {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::ZERO, None);
    let mut previous = open(&mut hosted);
    let mut taking = open(&mut hosted);
    previous.submit(
        1,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    previous.submit(
        2,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 1)])],
        },
    );
    settle(&mut hosted, 10);
    assert_eq!(
        previous.completion(),
        (RequestId(1), Completion::Attached { slot: 1 })
    );
    let displaced = previous.question();

    let snapshot = newest_snapshot(&mut hosted);

    taking.submit(1, Request::Lease { arena: 0 });
    settle(&mut hosted, 20);
    assert_eq!(taking.completion(), (RequestId(1), Completion::Done));
    assert!(matches!(
        previous.completion(),
        (RequestId(2), Completion::Shortage { .. })
    ));
    previous.submit(3, Request::Lease { arena: 0 });
    settle(&mut hosted, 30);
    assert_eq!(previous.completion(), (RequestId(3), Completion::Done));

    let mut successor = hand_over(&mut hosted, &snapshot).unwrap();

    previous.submit(
        4,
        Request::SetTarget {
            arena: 0,
            bytes: 128,
        },
    );
    previous.submit(
        5,
        Request::Reply {
            question: displaced,
            offsets: vec![Some(0)],
            moves: Vec::new(),
        },
    );
    settle(&mut successor, 40);
    assert_eq!(
        previous.completion(),
        (RequestId(4), Completion::Resized { bytes: 128 })
    );
    assert_eq!(successor.refused, 0);
    assert!(successor.is_quiet(DEPLOYMENT, &BTreeSet::new()));
}

/// A successor whose replayed pool does not wait for the questions the predecessor's pool waits
/// for refuses the boundary before it serves: here it restores a snapshot older than the one the
/// log goes on from, so the question asked between the two is unknown to it.
#[test]
fn a_successor_refuses_a_boundary_whose_open_questions_its_pool_does_not_hold() {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::ZERO, None);
    let mut engine = open(&mut hosted);
    let older = newest_snapshot(&mut hosted);
    engine.submit(
        1,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    engine.submit(
        2,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 64)])],
        },
    );
    settle(&mut hosted, 10);
    let _ = newest_snapshot(&mut hosted);

    let refusal = hand_over(&mut hosted, &older)
        .err()
        .expect("the boundary was taken over");
    assert!(
        refusal.to_string().contains("waits for other answers"),
        "the successor refused the boundary for another reason: {refusal}"
    );
}

/// A step that ends while the ledger's allocator answers another question leaves the step's
/// `migrate` pending until that question closes. A handover whose snapshot falls between the
/// step's end and the answer reaches a successor whose pool asks the pending `migrate` as the
/// predecessor's did once the answer came: the successor takes the boundary over, and the
/// allocator's answer to that `migrate` reaches it.
#[test]
fn a_migrate_pending_at_the_snapshot_is_asked_alike_in_the_successor() {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::ZERO, None);
    let mut engine = open(&mut hosted);
    engine.submit(
        1,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    engine.submit(
        2,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 64)])],
        },
    );
    settle(&mut hosted, 10);
    assert_eq!(
        engine.completion(),
        (RequestId(1), Completion::Attached { slot: 1 })
    );
    let allocate = engine.question();

    // The group's batch ends while the `allocate` is open: the step's `migrate` waits for it.
    engine.complete(1);
    settle(&mut hosted, 20);

    let snapshot = newest_snapshot(&mut hosted);

    // The answer closes the `allocate`, and the pool asks the pending `migrate`.
    engine.submit(
        3,
        Request::Reply {
            question: allocate,
            offsets: vec![Some(0)],
            moves: Vec::new(),
        },
    );
    settle(&mut hosted, 30);
    assert!(matches!(
        engine.completion(),
        (RequestId(2), Completion::Place { .. })
    ));
    let migrate = match engine.completion() {
        (
            RequestId(0),
            Completion::Upcall {
                question,
                migrate: true,
                ..
            },
        ) => question,
        other => panic!("the pool asked no migrate: {other:?}"),
    };

    let mut successor = hand_over(&mut hosted, &snapshot).unwrap();
    engine.submit(
        4,
        Request::Reply {
            question: migrate,
            offsets: Vec::new(),
            moves: Vec::new(),
        },
    );
    settle(&mut successor, 40);
    assert_eq!(successor.refused, 0);
    assert!(successor.is_quiet(DEPLOYMENT, &BTreeSet::new()));
}

/// A ledger whose step-end `migrate` waits for an open question is in a state the oldest image
/// format cannot state: the pool's image in that format waits until the answer closes the
/// question and the pool asks the `migrate`. The image made then leaves out the field the newer
/// format added, and a successor that restores it in the oldest format takes the boundary over.
#[test]
fn an_image_in_an_older_format_waits_for_a_state_that_format_states() {
    let older = crate::buffer_pool::FORMATS.oldest();
    let newest = crate::buffer_pool::FORMATS.newest();
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::ZERO, None);
    let mut engine = open(&mut hosted);
    engine.submit(
        1,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    engine.submit(
        2,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 64)])],
        },
    );
    settle(&mut hosted, 10);
    assert_eq!(
        engine.completion(),
        (RequestId(1), Completion::Attached { slot: 1 })
    );
    let allocate = engine.question();

    // The group's batch ends while the `allocate` is open: the step's `migrate` waits for it.
    engine.complete(1);
    settle(&mut hosted, 20);
    let mut notices = Vec::new();
    assert!(
        hosted
            .snapshot(DEPLOYMENT, older, &mut notices)
            .unwrap()
            .is_none(),
        "an image of format {older} stated a pending migrate"
    );

    // The answer closes the `allocate`, and the pool asks the pending `migrate`.
    engine.submit(
        3,
        Request::Reply {
            question: allocate,
            offsets: vec![Some(0)],
            moves: Vec::new(),
        },
    );
    settle(&mut hosted, 30);
    assert!(matches!(
        engine.completion(),
        (RequestId(2), Completion::Place { .. })
    ));
    let migrate = match engine.completion() {
        (
            RequestId(0),
            Completion::Upcall {
                question,
                migrate: true,
                ..
            },
        ) => question,
        other => panic!("the pool asked no migrate: {other:?}"),
    };
    let snapshot = hosted
        .snapshot(DEPLOYMENT, older, &mut notices)
        .unwrap()
        .expect("the image waits once the migrate was asked");
    if older < newest {
        let stated = serde_image::to_vec(&hosted.pool, newest).unwrap().unwrap();
        assert!(
            snapshot.len() < stated.len(),
            "the image of format {older} states the field format {newest} added"
        );
    }

    let mut descriptors = Vec::new();
    let boundary = hosted
        .boundary(DEPLOYMENT, &mut descriptors, &mut notices)
        .unwrap();
    let restored = log::restore_format(&snapshot, older, LIMITS).unwrap();
    let mut successor = Deployment::take_over(
        DEPLOYMENT,
        restored,
        boundary,
        &mut descriptors.into_iter(),
        LIMITS,
        Duration::ZERO,
    )
    .unwrap();
    engine.submit(
        4,
        Request::Reply {
            question: migrate,
            offsets: Vec::new(),
            moves: Vec::new(),
        },
    );
    settle(&mut successor, 40);
    assert_eq!(successor.refused, 0);
    assert!(successor.is_quiet(DEPLOYMENT, &BTreeSet::new()));
}

#[test]
fn next_maintenance_quantum_adapts_to_remaining_slice_and_resets_on_completion() {
    // Completing a maintenance item resets quantum to 1 regardless of prior ramp.
    assert_eq!(
        next_maintenance_quantum(
            65_536,
            Duration::from_micros(10),
            Duration::from_millis(5),
            true,
        ),
        1
    );

    // Sub-nanosecond steps double smoothly.
    assert_eq!(
        next_maintenance_quantum(16, Duration::ZERO, Duration::from_millis(1), false),
        32
    );

    // Abundant remaining budget ramps up to at most 2x.
    assert_eq!(
        next_maintenance_quantum(
            128,
            Duration::from_micros(10),
            Duration::from_millis(10),
            false,
        ),
        256
    );

    // Tight remaining budget tapers down proportionally (`1024 * 400 / (2 * 600) = 341`).
    assert_eq!(
        next_maintenance_quantum(
            1024,
            Duration::from_micros(600),
            Duration::from_micros(400),
            false,
        ),
        341
    );

    // Overrun clamps safely to 1 instead of growing exponentially.
    assert_eq!(
        next_maintenance_quantum(
            1024,
            Duration::from_millis(10),
            Duration::from_micros(5),
            false,
        ),
        1
    );

    // Exhausted remaining slice (`Duration::ZERO`) clamps to 1 even on sub-nanosecond steps.
    assert_eq!(
        next_maintenance_quantum(64, Duration::ZERO, Duration::ZERO, false),
        1
    );
}

/// Regression: synchronous `Deployment` control methods that drain `self.deliver(deployment)`
/// (`attach_host`, `reserve_host`, `end_reservation`, `detach_host`, `retire_region`, `snapshot`,
/// `rewatch`, `boundary`) must return every `Notice::StopFollowRemote` emitted into
/// `BufferPool::outbox.asked` (for example by `follow_remote_ended` earlier in the same job
/// batch) instead of silently dropping it and stranding `SessionsInFlight::remote_follows`.
#[test]
fn deployment_control_ops_preserve_pending_stop_follow_remote_notices() {
    use storage::runtime::{HostAttachment, Lender, Region, TransportCode};

    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::ZERO, None);
    let client = hosted.next;
    let mut engine = open(&mut hosted);
    let queue = (client, 0);
    engine.submit(
        1,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    settle(&mut hosted, 10);
    assert_eq!(
        engine.completion(),
        (RequestId(1), Completion::Attached { slot: 1 })
    );

    let mut next_req = 2u64;
    let mut open_and_end_remote_follow =
        |hosted: &mut Deployment, engine: &mut Engine, now: u64| {
            let req = next_req;
            next_req += 1;
            engine.submit(
                req,
                Request::Import {
                    owner: OwnerId(1),
                    tables: vec![(0, 0, 2)],
                    lender: Lender {
                        endpoint: Some("127.0.0.1:9000".into()),
                        session: 99,
                        owner: OwnerId(req),
                    },
                    follow: true,
                    transport: TransportCode(0),
                    trace: 0,
                },
            );
            let (_, notices) = hosted.turn(DEPLOYMENT, now);
            assert!(
                notices.iter().any(|n| matches!(
                    n,
                    Notice::FollowRemote { task, .. } if *task == (queue, RequestId(req))
                )),
                "turn must emit FollowRemote for req={req}"
            );
            // Queue `Output::StopFollowRemote` into `BufferPool::outbox.asked` without calling `turn`,
            // matching two jobs executing in the same `jobs.try_recv()` batch on the pool thread.
            hosted.follow_remote_ended(DEPLOYMENT, (queue, RequestId(req)));
            assert!(
                !hosted.pool.has_remote_follows(),
                "pool removed the follow before the control op ran"
            );
            (queue, RequestId(req))
        };

    let has_stop = |notices: &[Notice], expected: PoolTask| {
        notices.iter().any(|n| {
            matches!(n, Notice::StopFollowRemote { deployment, task } if deployment == DEPLOYMENT && *task == expected)
        })
    };

    // 1. `attach_host`
    let task = open_and_end_remote_follow(&mut hosted, &mut engine, 20);
    let attach = HostAttachment {
        region: Region {
            name: "temp-host".into(),
            tier: storage::runtime::Medium::Host,
            space: "temp-host".into(),
            unit_bytes: 64,
            part_bytes: 64,
            reserved: 0,
            units: 4,
            limit: 8,
            segments: Vec::new(),
            memory: String::new(),
        },
        bindings: vec![(0, 1)],
        parts: Vec::new(),
    };
    let (_, notices) = hosted.attach_host(DEPLOYMENT, client, &attach).unwrap();
    assert!(
        has_stop(&notices, task),
        "attach_host dropped StopFollowRemote"
    );

    // 2. `reserve_host`
    let task = open_and_end_remote_follow(&mut hosted, &mut engine, 30);
    let ((reserved, _), notices) = hosted
        .reserve_host(DEPLOYMENT, client, "temp-host", (2, 0))
        .unwrap();
    let Reserved::Granted(reservation) = reserved else {
        panic!("expected Granted reservation, got {reserved:?}");
    };
    assert!(
        has_stop(&notices, task),
        "reserve_host dropped StopFollowRemote"
    );

    // 3. `end_reservation`
    let task = open_and_end_remote_follow(&mut hosted, &mut engine, 40);
    let (_, notices) = hosted.end_reservation(DEPLOYMENT, client, reservation);
    assert!(
        has_stop(&notices, task),
        "end_reservation dropped StopFollowRemote"
    );

    // 4. `detach_host`
    let task = open_and_end_remote_follow(&mut hosted, &mut engine, 50);
    let (_, notices) = hosted.detach_host(DEPLOYMENT, client, "temp-host");
    assert!(
        has_stop(&notices, task),
        "detach_host dropped StopFollowRemote"
    );

    // 5. `retire_region` (re-attach then close session is not needed; attach another host region
    //    or retire `temp-host` while still known, or verify snapshot + rewatch + boundary)
    let task = open_and_end_remote_follow(&mut hosted, &mut engine, 60);
    let mut notices = Vec::new();
    let snapshot = hosted
        .snapshot(
            DEPLOYMENT,
            crate::buffer_pool::FORMATS.newest(),
            &mut notices,
        )
        .unwrap()
        .expect("snapshot must succeed");
    assert!(
        has_stop(&notices, task),
        "snapshot dropped StopFollowRemote"
    );
    assert!(!snapshot.is_empty());

    // 6. `rewatch`
    let task = open_and_end_remote_follow(&mut hosted, &mut engine, 70);
    let notices = hosted.rewatch(DEPLOYMENT, None);
    assert!(has_stop(&notices, task), "rewatch dropped StopFollowRemote");

    // 7. `boundary` (snapshot first to start log, then queue StopFollowRemote before boundary)
    let _ = newest_snapshot(&mut hosted);
    let task = open_and_end_remote_follow(&mut hosted, &mut engine, 80);
    let mut fds = Vec::new();
    let mut notices = Vec::new();
    let _boundary = hosted.boundary(DEPLOYMENT, &mut fds, &mut notices).unwrap();
    assert!(
        has_stop(&notices, task),
        "boundary dropped StopFollowRemote"
    );
}

#[test]
fn ended_import_flushes_completion_immediately_without_waiting_for_next_turn() {
    let (mut hosted, mut importers, mut serving, serving_client) =
        preparing_update(Duration::from_secs(1));

    importers[0].submit(3, import_of(serving_client, 11));
    let mut started = Vec::new();
    let (_, notices) = hosted.turn(DEPLOYMENT, 1_000);
    for notice in notices {
        if let Notice::StartImport { task, .. } = notice {
            started.push(task);
        }
    }
    let asked = questions(&drain_completions(&mut serving));
    if !asked.is_empty() {
        let mut offset = 64;
        for (number, (question, owners)) in (100u64..).zip(asked) {
            let offsets: Vec<Option<u64>> = owners
                .iter()
                .map(|_| {
                    let at = offset;
                    offset += 64;
                    Some(at)
                })
                .collect();
            serving.submit(
                number,
                Request::Reply {
                    question,
                    offsets,
                    moves: Vec::new(),
                },
            );
            let (_, notices) = hosted.turn(DEPLOYMENT, 1_000);
            for notice in notices {
                if let Notice::StartImport { task, .. } = notice {
                    started.push(task);
                }
            }
        }
    }
    assert_eq!(started.len(), 1, "expected one started import task");
    let _ = drain_completions(&mut importers[0]);

    // Ending the import task must immediately deliver and flush `Completion::Imported` onto the
    // importing client's queue pair without waiting for another `Deployment::turn`.
    let _ = hosted.ended(DEPLOYMENT, started[0], true);
    let completions = drain_completions(&mut importers[0]);
    assert!(
        completions
            .iter()
            .any(|(_, (id, c))| *id == RequestId(3) && matches!(c, Completion::Imported { .. })),
        "expected immediate Completion::Imported flush on ended(), got {completions:?}"
    );
}

/// Regression for `#1259 (B)`: when a peer session's cold-lane `Request::List` is actively
/// scanning `BufferPool` maintenance, another session's hot-lane shrinking `Request::SetTarget`
/// (which holds that session's subsequent `Lane::Hot` `Request::Grow` in `PoolGate::deferred_hot`)
/// must preempt the cold `List`, deliver `Completion::Resized`, and unblock the deferred `Grow`
/// strictly before the cold `List` finishes.
#[test]
fn urgent_set_target_preempts_peer_cold_list_and_unblocks_deferred_hot_grow() {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::ZERO, None);
    let layout = arena_layout(16);
    let mut engine_a = open_with_layout(&mut hosted, &layout);
    let mut engine_b = open_with_layout(&mut hosted, &layout);

    let mut next_a = populate_unheld_tail_blocks(&mut hosted, &mut engine_a, 10);

    // Attach owner 2 on `engine_a` ahead of the shrink so we can queue a `Grow` right behind
    // `SetTarget(64)`.
    let attach_a = next_a;
    next_a += 1;
    engine_a.submit(
        attach_a,
        Request::Attach {
            owner: OwnerId(2),
            group: GroupId(0),
        },
    );
    settle(&mut hosted, 60);
    assert_eq!(
        engine_a.completion_with_lane(),
        (
            Lane::Hot,
            (RequestId(attach_a), Completion::Attached { slot: 1 })
        )
    );

    // Start a cold-lane `Request::List` on `engine_b` and advance 1 bounded turn so `List` is
    // actively mid-scan in `BufferPool`.
    engine_b.submit_on(Lane::Cold, 1, Request::List);
    let (busy, _) = hosted.turn(DEPLOYMENT, 70);
    assert!(busy);
    assert!(hosted.pool.has_pending_maintenance());
    assert!(!hosted.pool.has_urgent_maintenance());
    assert!(drain_completions(&mut engine_b).is_empty());

    // Now submit a shrinking `SetTarget(64)` followed by an online `Grow` on `engine_a`.
    let shrink_id = next_a;
    next_a += 1;
    engine_a.submit(
        shrink_id,
        Request::SetTarget {
            arena: 0,
            bytes: 64,
        },
    );
    let grow_id = next_a;
    engine_a.submit(
        grow_id,
        Request::Grow {
            group: GroupId(0),
            stamp: 2,
            items: vec![(OwnerId(2), vec![(0, 64)])],
        },
    );

    // Advance turn-by-turn until `engine_a` receives `Resized(64)`: `engine_b`'s cold `List`
    // must NOT finish ahead of `engine_a`'s urgent `SetTarget`!
    let mut now = 80u64;
    let mut saw_resized = false;
    let mut engine_b_events = Vec::new();
    let mut engine_a_events = Vec::new();
    for _ in 0..32 {
        let _ = hosted.turn(DEPLOYMENT, now);
        now += 10;
        engine_b_events.extend(drain_completions(&mut engine_b));
        let batch_a = drain_completions(&mut engine_a);
        if batch_a.iter().any(|(lane, (id, comp))| {
            *lane == Lane::Hot
                && *id == RequestId(shrink_id)
                && *comp == Completion::Resized { bytes: 64 }
        }) {
            saw_resized = true;
            engine_a_events.extend(batch_a);
            assert!(
                engine_b_events.is_empty(),
                "urgent SetTarget on engine_a must finish before preempted cold List on engine_b: {engine_b_events:?}"
            );
            break;
        }
        engine_a_events.extend(batch_a);
    }
    assert!(saw_resized, "engine_a SetTarget did not complete");

    // Next turn immediately releases `engine_a`'s deferred `Grow` upcall on `Lane::Hot`.
    let _ = hosted.turn(DEPLOYMENT, now);
    now += 10;
    engine_a_events.extend(drain_completions(&mut engine_a));
    assert!(
        engine_a_events.iter().any(|(lane, (id, comp))| {
            *lane == Lane::Hot
                && *id == RequestId(0)
                && matches!(comp, Completion::Upcall { migrate: false, .. })
        }),
        "deferred Grow on engine_a must unblock immediately after urgent SetTarget: {engine_a_events:?}"
    );

    // Remaining turns finish `engine_b`'s preempted cold `List` cleanly on `Lane::Cold`.
    for _ in 0..64 {
        let _ = hosted.turn(DEPLOYMENT, now);
        now += 10;
        engine_b_events.extend(drain_completions(&mut engine_b));
        if engine_b_events.iter().any(|(lane, (id, comp))| {
            *lane == Lane::Cold && *id == RequestId(1) && matches!(comp, Completion::Listing { .. })
        }) {
            break;
        }
    }
    assert!(
        engine_b_events.iter().any(|(lane, (id, comp))| {
            *lane == Lane::Cold && *id == RequestId(1) && matches!(comp, Completion::Listing { .. })
        }),
        "preempted cold List on engine_b must finish cleanly after urgent SetTarget: {engine_b_events:?}"
    );
}

/// Regression for `#1305` / `#1307` (`W2_3p1d` 207–546ms & `S7` 502–1,642ms decode freezes):
/// when `engine_a` submits a shrinking `Request::SetTarget` that enters urgent
/// `Maintenance::ConvergeTarget` (holding `engine_a`'s subsequent `Lane::Hot` `Request::Grow`
/// in `PoolGate::deferred_hot`), `Turn::any_hot_signal` must exclude queues blocked on
/// `has_pending_set_target` and urgent maintenance must run its configured `maintenance_slice`
/// without yielding after 1 block to peer hot signals on `engine_b`.
#[test]
fn urgent_converge_target_completes_within_slice_despite_peer_and_blocked_hot_signals() {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::from_millis(5), None);
    let layout = arena_layout(32);
    let mut engine_a = open_with_layout(&mut hosted, &layout);
    let mut engine_b = open_with_layout(&mut hosted, &layout);

    // Populate 24 unheld tail blocks on `engine_a` past byte 64 so `SetTarget(64)` enters urgent
    // `Maintenance::ConvergeTarget` (initial `SetTarget` budget = 1).
    let mut next_a = populate_unheld_tail_blocks(&mut hosted, &mut engine_a, 24);
    let attach_a = next_a;
    next_a += 1;
    engine_a.submit(
        attach_a,
        Request::Attach {
            owner: OwnerId(2),
            group: GroupId(0),
        },
    );
    engine_b.submit(
        1,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    settle(&mut hosted, 60);
    let _ = drain_completions(&mut engine_a);
    let _ = drain_completions(&mut engine_b);

    // Queue shrinking `SetTarget(64)` + deferred `Grow` on `engine_a`, plus a hot request on peer
    // `engine_b` so both `engine_a` (blocked) and `engine_b` (unblocked peer) have hot traffic.
    let shrink_id = next_a;
    next_a += 1;
    engine_a.submit(
        shrink_id,
        Request::SetTarget {
            arena: 0,
            bytes: 64,
        },
    );
    let grow_id = next_a;
    engine_a.submit(
        grow_id,
        Request::Grow {
            group: GroupId(0),
            stamp: 2,
            items: vec![(OwnerId(2), vec![(0, 64)])],
        },
    );
    engine_b.submit(
        2,
        Request::Attach {
            owner: OwnerId(2),
            group: GroupId(0),
        },
    );

    // With a 5 ms `maintenance_slice`, a single turn must converge all 24 tail blocks without
    // aborting after 1 block on `any_hot_signal()` and must deliver `Completion::Resized(64)`.
    let _ = hosted.turn(DEPLOYMENT, 80);
    let events_a = drain_completions(&mut engine_a);
    assert!(
        events_a.iter().any(|(lane, (id, comp))| {
            *lane == Lane::Hot
                && *id == RequestId(shrink_id)
                && *comp == Completion::Resized { bytes: 64 }
        }),
        "urgent ConvergeTarget must complete all 24 tail blocks within one 5ms maintenance_slice: {events_a:?}"
    );
    assert!(
        !hosted.pool.has_urgent_maintenance(),
        "urgent maintenance must be drained after completing within maintenance_slice"
    );

    // The next turn immediately admits `engine_a`'s deferred `Grow`.
    let _ = hosted.turn(DEPLOYMENT, 90);
    let events_a_next = drain_completions(&mut engine_a);
    assert!(
        events_a_next.iter().any(|(lane, (id, comp))| {
            *lane == Lane::Hot
                && *id == RequestId(0)
                && matches!(comp, Completion::Upcall { migrate: false, .. })
        }),
        "deferred Grow on engine_a must unblock immediately on the turn after Resized: {events_a_next:?}"
    );
}

/// Dual-arena layout: `kv_rw` (arena 0), `kv_ro` (arena 1), and `slots` (arena 2) on `GroupId(0)`.
fn dual_arena_layout(units: u32) -> Open {
    let mut open = arena_layout(units);
    let kv_ro = Region {
        name: "kv_ro".to_owned(),
        space: "kv_ro".to_owned(),
        ..open.regions[0].clone()
    };
    let slots = open.regions[1].clone();
    open.regions = vec![open.regions[0].clone(), kv_ro, slots];
    open.groups[0].slots = 2;
    open.groups[0].regions = vec![vec![0, 1]];
    open
}

/// Regression for 1C (per-arena `PoolGate` isolation):
/// While a shrinking `Request::SetTarget` on `kv_ro` (arena 1) is actively converging in
/// `Maintenance::ConvergeTarget`, concurrent `Request::Attach` (`slots`, arena 2) and
/// `Request::Grow` (`kv_rw`, arena 0) on the SAME queue pair must execute immediately without
/// blocking behind `kv_ro`, whereas a `Request::Pin` targeting `kv_ro` (arena 1) remains deferred
/// until `SetTarget(kv_ro)` finishes.
#[test]
fn dual_arena_kv_ro_shrink_does_not_block_concurrent_kv_rw_grow_or_slots_attach() {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::ZERO, None);
    let layout = dual_arena_layout(32);
    let mut engine = open_with_layout(&mut hosted, &layout);

    // Attach owner 1, grow 24 pages in `kv_rw` (arena 0), and commit 24 blocks into `kv_ro`
    // (arena 1) at offsets `64..=24*64` so shrinking `kv_ro` to 64 enters multi-turn
    // `ConvergeTarget` with `maintenance_slice == 0`.
    let mut next_id = 1u64;
    engine.submit(
        next_id,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    next_id += 1;
    settle(&mut hosted, 10);
    let _ = drain_completions(&mut engine);

    let grow_id = next_id;
    next_id += 1;
    engine.submit(
        grow_id,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0u8, 24 * 64)])],
        },
    );
    settle(&mut hosted, 20);
    let q_grow = engine.question();
    let offsets: Vec<Option<u64>> = (1..=24).map(|i| Some((i as u64) * 64)).collect();
    engine.submit(
        next_id,
        Request::Reply {
            question: q_grow,
            offsets,
            moves: Vec::new(),
        },
    );
    next_id += 1;
    settle(&mut hosted, 30);
    let _ = drain_completions(&mut engine);

    let ro_keys = keys(24, 0x7B);
    for (at, key) in ro_keys.iter().copied().enumerate() {
        engine.submit(
            next_id,
            Request::Commit {
                owner: OwnerId(1),
                class: 0,
                at: at as u32,
                key,
                tokens: 64,
                after: vec![(GroupId(0), 1)],
            },
        );
        next_id += 1;
    }
    engine.complete(1);
    settle(&mut hosted, 40);
    // Commitments into `kv_ro` may emit a `Migrate` upcall on `kv_rw` (arena 0) and an `Allocate`
    // upcall on `kv_ro` (arena 1): decline `kv_rw` compaction and place `kv_ro` blocks at offsets
    // `64..=24*64`.
    let mut now = 50u64;
    let mut placed_ro = 0usize;
    for _ in 0..64 {
        let events = drain_completions(&mut engine);
        let mut answered = false;
        for (_, (_, comp)) in events {
            match comp {
                Completion::Upcall {
                    question,
                    migrate,
                    demands,
                    arena,
                    ..
                } => {
                    assert!(
                        arena.is_some(),
                        "single-arena upcall must always carry Some(arena), got None"
                    );
                    let reply_offsets: Vec<Option<u64>> = if migrate {
                        Vec::new()
                    } else {
                        assert_eq!(arena, Some(1), "kv_ro publish upcall must target arena 1");
                        (0..demands.len())
                            .map(|_| {
                                placed_ro += 1;
                                Some((placed_ro as u64) * 64)
                            })
                            .collect()
                    };
                    engine.submit(
                        next_id,
                        Request::Reply {
                            question,
                            offsets: reply_offsets,
                            moves: Vec::new(),
                        },
                    );
                    next_id += 1;
                    answered = true;
                }
                Completion::Move { id, .. } => {
                    engine.submit(
                        next_id,
                        Request::Moved {
                            id,
                            ok: true,
                            after: Vec::new(),
                        },
                    );
                    next_id += 1;
                    answered = true;
                }
                _ => {}
            }
        }
        if !answered {
            break;
        }
        settle(&mut hosted, now);
        now += 10;
    }
    assert_eq!(
        placed_ro, 24,
        "all 24 committed blocks must be placed in kv_ro"
    );

    // Detach owner 1 so all 24 `kv_ro` tail blocks are unheld cached blocks, and attach owner 2
    // so owner 2 can issue `Grow` on `kv_rw` while `kv_ro` shrinks.
    engine.submit(
        next_id,
        Request::Detach {
            owner: OwnerId(1),
            after: vec![(GroupId(0), 2)],
        },
    );
    next_id += 1;
    engine.complete(2);
    engine.submit(
        next_id,
        Request::Attach {
            owner: OwnerId(2),
            group: GroupId(0),
        },
    );
    next_id += 1;
    settle(&mut hosted, now);
    now += 10;
    // Decline any compaction `Migrate` upcall emitted by `Detach` so `kv_ro` starts clean with
    // zero open questions.
    for _ in 0..8 {
        let mut replied = false;
        for (_, (_, comp)) in drain_completions(&mut engine) {
            if let Completion::Upcall {
                question,
                migrate: true,
                ..
            } = comp
            {
                engine.submit(
                    next_id,
                    Request::Reply {
                        question,
                        offsets: Vec::new(),
                        moves: Vec::new(),
                    },
                );
                next_id += 1;
                replied = true;
            }
        }
        if !replied {
            break;
        }
        settle(&mut hosted, now);
        now += 10;
    }

    // Submit shrinking `SetTarget` on `kv_ro` (arena 1), immediately followed on the SAME queue
    // pair by `Attach` (`slots`, arena 2), `Grow` (`kv_rw`, arena 0), and `Pin` (`kv_ro`, arena 1).
    let shrink_ro_id = next_id;
    next_id += 1;
    engine.submit(
        shrink_ro_id,
        Request::SetTarget {
            arena: 1,
            bytes: 64,
        },
    );
    let attach_id = next_id;
    next_id += 1;
    engine.submit(
        attach_id,
        Request::Attach {
            owner: OwnerId(3),
            group: GroupId(0),
        },
    );
    let grow_rw_id = next_id;
    next_id += 1;
    engine.submit(
        grow_rw_id,
        Request::Grow {
            group: GroupId(0),
            stamp: 2,
            items: vec![(OwnerId(2), vec![(0u8, 64)])],
        },
    );
    let pin_ro_id = next_id;
    engine.submit(
        pin_ro_id,
        Request::Pin {
            owner: OwnerId(3),
            class: 0,
            at: 0,
            keys: vec![ro_keys[0]],
        },
    );

    // With `maintenance_slice == 0`, each turn admits one hot request and steps one maintenance
    // quantum. Over the first 3 turns, `SetTarget(kv_ro)` stays in `ConvergeTarget`, yet BOTH
    // `Attach` (`slots`, arena 2) and `Grow` (`kv_rw`, arena 0) MUST execute immediately while
    // `SetTarget(kv_ro)` is still converging, and `Pin` (`kv_ro`, arena 1) stays deferred.
    let mut early_events = Vec::new();
    for _ in 0..3 {
        let _ = hosted.turn(DEPLOYMENT, now);
        now += 10;
        early_events.extend(drain_completions(&mut engine));
    }
    assert!(
        hosted.pool.has_urgent_maintenance(),
        "SetTarget(kv_ro) with 24 tail blocks and zero slice must stay in ConvergeTarget \
         (early_events={early_events:?}, refused={})",
        hosted.refused,
    );
    assert!(
        early_events.iter().any(|(lane, (id, comp))| {
            *lane == Lane::Hot
                && *id == RequestId(attach_id)
                && matches!(comp, Completion::Attached { .. })
        }),
        "Attach on slots (arena 2) must bypass SetTarget on kv_ro (arena 1): {early_events:?}"
    );
    assert!(
        early_events.iter().any(|(lane, (id, comp))| {
            *lane == Lane::Hot
                && *id == RequestId(0)
                && matches!(
                    comp,
                    Completion::Upcall {
                        migrate: false,
                        arena: Some(0),
                        ..
                    }
                )
        }),
        "Grow on kv_rw (arena 0) must bypass SetTarget on kv_ro (arena 1): {early_events:?}"
    );
    assert!(
        !early_events
            .iter()
            .any(|(_, (id, _))| *id == RequestId(pin_ro_id)),
        "Pin on kv_ro (arena 1) must stay deferred behind in-flight SetTarget(kv_ro): {early_events:?}"
    );

    // Finish converging `SetTarget(kv_ro)` even while `kv_rw`'s upcall is still open: `Pin` on
    // `kv_ro` then runs cleanly once `SetTarget(kv_ro)` finishes.
    let mut saw_resized = false;
    let mut saw_pin = false;
    for _ in 0..64 {
        let _ = hosted.turn(DEPLOYMENT, now);
        now += 10;
        for (_, (id, comp)) in drain_completions(&mut engine) {
            if id == RequestId(shrink_ro_id) && comp == (Completion::Resized { bytes: 64 }) {
                saw_resized = true;
            }
            if id == RequestId(pin_ro_id) && matches!(comp, Completion::Pinned { .. }) {
                saw_pin = true;
            }
        }
        if saw_resized && saw_pin {
            break;
        }
    }
    assert!(saw_resized, "SetTarget(kv_ro) must finish cleanly");
    assert!(
        saw_pin,
        "deferred Pin on kv_ro must run once SetTarget(kv_ro) finishes"
    );
    assert_eq!(hosted.refused, 0);
}

/// Regression for 1C (`#1357` growing `SetTarget` open-upcall bypass):
/// A growing `Request::SetTarget` (`new_bytes >= current_bytes`) never shrinks the arena or
/// invalidates an open allocator upcall, so it must execute immediately while an `Allocate`
/// upcall is still unanswered on the same arena.
#[test]
fn growing_set_target_bypasses_open_allocator_upcall_on_same_arena() {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::from_secs(1), None);
    let mut engine = open(&mut hosted);

    // Shrink arena 0 from 256 to 128 first, then attach owner 1 and open an unanswered `Grow`
    // upcall `Q1` on arena 0.
    engine.submit(
        1,
        Request::SetTarget {
            arena: 0,
            bytes: 128,
        },
    );
    engine.submit(
        2,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    settle(&mut hosted, 10);
    let _ = drain_completions(&mut engine);

    engine.submit(
        3,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 64)])],
        },
    );
    let (busy, _) = hosted.turn(DEPLOYMENT, 20);
    assert!(busy);
    let q1 = engine.question();

    // Submit a GROWING `SetTarget(0, 256)` while `Q1` is STILL unanswered.
    engine.submit(
        4,
        Request::SetTarget {
            arena: 0,
            bytes: 256,
        },
    );
    let (busy, _) = hosted.turn(DEPLOYMENT, 30);
    assert!(busy);
    assert_eq!(
        engine.completion_with_lane(),
        (
            Lane::Hot,
            (RequestId(4), Completion::Resized { bytes: 256 })
        ),
        "growing SetTarget must complete immediately without waiting for open upcall Q1"
    );

    // Answering `Q1` afterwards still settles cleanly with zero refusals.
    engine.submit(
        5,
        Request::Reply {
            question: q1,
            offsets: vec![Some(0)],
            moves: Vec::new(),
        },
    );
    let (busy, _) = hosted.turn(DEPLOYMENT, 40);
    assert!(busy);
    assert!(matches!(
        engine.completion_with_lane(),
        (Lane::Hot, (RequestId(3), Completion::Place { .. }))
    ));
    assert_eq!(hosted.refused, 0);
}

/// Regression for 1B (`deployment.rs:931` urgent `StepMaintenance` exit guard):
/// While `engine_a` is executing urgent `Maintenance::ConvergeTarget`, a sibling session
/// `engine_b` queuing a ready `Request::Import` (which sits in `deferred_hot` with
/// `has_ready_import == true` and `has_ready_online == false`) must NOT interrupt
/// `ConvergeTarget`'s `maintenance_slice`.
#[test]
fn urgent_converge_target_completes_within_slice_despite_sibling_ready_import() {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::from_millis(5), None);
    let layout = arena_layout(32);
    let mut engine_a = open_with_layout(&mut hosted, &layout);
    let mut engine_b = open_with_layout(&mut hosted, &layout);

    let next_a = populate_unheld_tail_blocks(&mut hosted, &mut engine_a, 24);
    engine_b.submit(
        1,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    settle(&mut hosted, 60);
    let _ = drain_completions(&mut engine_a);
    let _ = drain_completions(&mut engine_b);

    // Queue shrinking `SetTarget(64)` on `engine_a` AND a `Request::Import` on sibling `engine_b`.
    let client_b = hosted
        .queues
        .keys()
        .map(|(client, _)| *client)
        .max()
        .expect("engine_b session registered");
    engine_a.submit(
        next_a,
        Request::SetTarget {
            arena: 0,
            bytes: 64,
        },
    );
    engine_b.submit(
        2,
        Request::Import {
            owner: OwnerId(1),
            tables: vec![(0, 0, 1)],
            lender: storage::runtime::Lender {
                endpoint: None,
                session: client_b,
                owner: OwnerId(1),
            },
            follow: false,
            transport: storage::runtime::TransportCode(0),
            trace: 99,
        },
    );

    // Single turn with 5 ms `maintenance_slice` must finish all 24 blocks of `ConvergeTarget`
    // without yielding on `engine_b`'s ready deferred `Request::Import`.
    let _ = hosted.turn(DEPLOYMENT, 80);
    let events_a = drain_completions(&mut engine_a);
    assert!(
        events_a.iter().any(|(lane, (id, comp))| {
            *lane == Lane::Hot
                && *id == RequestId(next_a)
                && *comp == Completion::Resized { bytes: 64 }
        }),
        "urgent ConvergeTarget must complete within maintenance_slice despite sibling Import: {events_a:?}"
    );
    assert!(
        !hosted.pool.has_urgent_maintenance(),
        "urgent maintenance must finish without being chopped by sibling deferred Import"
    );
    assert_eq!(hosted.refused, 0);
}

/// Regression for S6 per-arena isolation collapse (`BufferPool::request_arenas` wildcard fallback
/// and `PoolGate::owners_conflict` on `Commit(kv_ro) -> Grow(kv_rw)`):
/// While `SetTarget(kv_ro)` is converging 24 unheld tail blocks in `Maintenance::ConvergeTarget`,
/// submitting `Release`, `Commit(owner 2, kv_ro)`, batched `Grow([owner 2, owner 4], kv_rw)`, and
/// `Import(owner 3, kv_rw)` on the same queue pair must NOT freeze `kv_rw` traffic: `Release`,
/// batched `Grow`, and `Import` all execute immediately while `SetTarget(kv_ro)` is still
/// converging, whereas `Commit(owner 2, kv_ro)` stays deferred behind `SetTarget(kv_ro)` and
/// completes cleanly once `SetTarget(kv_ro)` finishes.
#[test]
fn dual_arena_kv_ro_shrink_does_not_block_release_commit_batched_grow_or_import() {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::ZERO, None);
    let mut engine = open_with_layout(&mut hosted, &dual_arena_layout(32));

    let mut next_id = 1u64;
    // Populate 24 unheld cached blocks in `kv_ro` (arena 1) at offsets `64..=24*64` so
    // `SetTarget(1, 64)` takes multiple `ConvergeTarget` turns under `maintenance_slice == 0`.
    engine.submit(
        next_id,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    next_id += 1;
    settle(&mut hosted, 10);
    let _ = drain_completions(&mut engine);

    engine.submit(
        next_id,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0u8, 24 * 64)])],
        },
    );
    next_id += 1;
    settle(&mut hosted, 20);
    let q_grow = engine.question();
    let offsets: Vec<Option<u64>> = (1..=24).map(|i| Some((i as u64) * 64)).collect();
    engine.submit(
        next_id,
        Request::Reply {
            question: q_grow,
            offsets,
            moves: Vec::new(),
        },
    );
    next_id += 1;
    settle(&mut hosted, 30);
    let _ = drain_completions(&mut engine);

    let ro_keys = keys(24, 0x7C);
    for (at, key) in ro_keys.iter().copied().enumerate() {
        engine.submit(
            next_id,
            Request::Commit {
                owner: OwnerId(1),
                class: 0,
                at: at as u32,
                key,
                tokens: 64,
                after: vec![(GroupId(0), 1)],
            },
        );
        next_id += 1;
    }
    engine.complete(1);
    settle(&mut hosted, 40);
    let mut now = 50u64;
    let mut placed_ro = 0usize;
    for _ in 0..64 {
        let events = drain_completions(&mut engine);
        let mut answered = false;
        for (_, (_, comp)) in events {
            match comp {
                Completion::Upcall {
                    question,
                    migrate,
                    demands,
                    ..
                } => {
                    let reply_offsets: Vec<Option<u64>> = if migrate {
                        Vec::new()
                    } else {
                        (0..demands.len())
                            .map(|_| {
                                placed_ro += 1;
                                Some((placed_ro as u64) * 64)
                            })
                            .collect()
                    };
                    engine.submit(
                        next_id,
                        Request::Reply {
                            question,
                            offsets: reply_offsets,
                            moves: Vec::new(),
                        },
                    );
                    next_id += 1;
                    answered = true;
                }
                Completion::Move { id, .. } => {
                    engine.submit(
                        next_id,
                        Request::Moved {
                            id,
                            ok: true,
                            after: Vec::new(),
                        },
                    );
                    next_id += 1;
                    answered = true;
                }
                _ => {}
            }
        }
        if !answered {
            break;
        }
        settle(&mut hosted, now);
        now += 10;
    }
    assert_eq!(placed_ro, 24);

    // Detach Owner 1 (unpinning all 24 `kv_ro` blocks) and attach Owners 2, 3, 4, 5.
    engine.submit(
        next_id,
        Request::Detach {
            owner: OwnerId(1),
            after: Vec::new(),
        },
    );
    next_id += 1;
    settle(&mut hosted, now);
    now += 10;
    for (_, (_, comp)) in drain_completions(&mut engine) {
        if let Completion::Upcall {
            question,
            migrate: true,
            ..
        } = comp
        {
            engine.submit(
                next_id,
                Request::Reply {
                    question,
                    offsets: Vec::new(),
                    moves: Vec::new(),
                },
            );
            next_id += 1;
        }
    }
    settle(&mut hosted, now);
    now += 10;
    let _ = drain_completions(&mut engine);

    for owner_id in [2u64, 3, 4, 5] {
        engine.submit(
            next_id,
            Request::Attach {
                owner: OwnerId(owner_id),
                group: GroupId(0),
            },
        );
        next_id += 1;
    }
    settle(&mut hosted, now);
    now += 10;
    let _ = drain_completions(&mut engine);

    // Give Owner 2 two private blocks (2 * 64 tokens: pos 0 to Commit, pos 1 to Release) and
    // Owner 5 one private block (64 tokens) to Lend for Owner 3's Import.
    engine.submit(
        next_id,
        Request::Grow {
            group: GroupId(0),
            stamp: 2,
            items: vec![
                (OwnerId(2), vec![(0u8, 2 * 64)]),
                (OwnerId(5), vec![(0u8, 64)]),
            ],
        },
    );
    next_id += 1;
    settle(&mut hosted, now);
    now += 10;
    let mut rw_off = 0u64;
    for _ in 0..8 {
        let mut answered = false;
        for (_, (_, comp)) in drain_completions(&mut engine) {
            if let Completion::Upcall {
                question,
                migrate: false,
                demands,
                ..
            } = comp
            {
                let mut offsets = Vec::with_capacity(demands.len());
                for _ in 0..demands.len() {
                    offsets.push(Some(rw_off));
                    rw_off += 64;
                }
                engine.submit(
                    next_id,
                    Request::Reply {
                        question,
                        offsets,
                        moves: Vec::new(),
                    },
                );
                next_id += 1;
                answered = true;
            }
        }
        if !answered {
            break;
        }
        settle(&mut hosted, now);
        now += 10;
    }

    // Lend Owner 5 so Owner 3 can import from it.
    engine.submit(
        next_id,
        Request::Lend {
            owner: OwnerId(5),
            lease: 10_000,
            after: Vec::new(),
        },
    );
    next_id += 1;
    settle(&mut hosted, now);
    now += 10;
    let _ = drain_completions(&mut engine);

    let session_id = hosted.queues.keys().next().expect("single client").0;

    // Now submit:
    // 1. `SetTarget(kv_ro = 1, bytes = 64)` -> enters multi-slice `ConvergeTarget`
    // 2. `Release(Owner 2, class 0, at 1, count 1)` -> `Only([kv_rw = 0])`, must NOT defer
    // 3. `Commit(Owner 2, class 0, at 0)` -> targets `kv_ro` (arena 1), MUST defer behind SetTarget
    // 4. Batched `Grow([Owner 2 -> 3 * 64, Owner 4 -> 64])` -> targets `kv_rw` (arena 0), MUST
    //    bypass BOTH `SetTarget(kv_ro)` AND Owner 2's deferred `Commit(kv_ro)`!
    // 5. `Import(Owner 3)` -> targets `kv_rw` (arena 0), MUST bypass `SetTarget(kv_ro)`!
    let shrink_ro_id = next_id;
    next_id += 1;
    engine.submit(
        shrink_ro_id,
        Request::SetTarget {
            arena: 1,
            bytes: 64,
        },
    );
    let release_id = next_id;
    next_id += 1;
    engine.submit(
        release_id,
        Request::Release {
            owner: OwnerId(2),
            class: 0,
            at: 1,
            count: 1,
            after: Vec::new(),
        },
    );
    let commit_ro_id = next_id;
    next_id += 1;
    engine.submit(
        commit_ro_id,
        Request::Commit {
            owner: OwnerId(2),
            class: 0,
            at: 0,
            key: Key([0xAA; 32]),
            tokens: 64,
            after: Vec::new(),
        },
    );
    let batched_grow_id = next_id;
    next_id += 1;
    engine.submit(
        batched_grow_id,
        Request::Grow {
            group: GroupId(0),
            stamp: 3,
            items: vec![
                (OwnerId(2), vec![(0u8, 3 * 64)]),
                (OwnerId(4), vec![(0u8, 64)]),
            ],
        },
    );
    let import_rw_id = next_id;
    next_id += 1;
    engine.submit(
        import_rw_id,
        Request::Import {
            owner: OwnerId(3),
            tables: vec![(0u8, 0, 1)],
            lender: storage::runtime::Lender {
                endpoint: None,
                session: session_id,
                owner: OwnerId(5),
            },
            follow: false,
            transport: storage::runtime::TransportCode(0),
            trace: 77,
        },
    );

    // Run 8 turns under `maintenance_slice == 0`: `SetTarget(kv_ro)` stays in `ConvergeTarget`,
    // yet `Release`, batched `Grow` (arena 0 upcall), and `Import` (arena 0 upcall) ALL execute
    // immediately, while `Commit(kv_ro)` stays deferred.
    let mut early_events = Vec::new();
    let mut rw_upcalls = 0usize;
    for _ in 0..8 {
        let _ = hosted.turn(DEPLOYMENT, now);
        now += 10;
        for event in drain_completions(&mut engine) {
            if let (
                Lane::Hot,
                (
                    RequestId(0),
                    Completion::Upcall {
                        question,
                        migrate: false,
                        arena: Some(0),
                        demands,
                        ..
                    },
                ),
            ) = &event
            {
                rw_upcalls += 1;
                let mut offsets = Vec::with_capacity(demands.len());
                for _ in 0..demands.len() {
                    offsets.push(Some(rw_off));
                    rw_off += 64;
                }
                engine.submit(
                    next_id,
                    Request::Reply {
                        question: *question,
                        offsets,
                        moves: Vec::new(),
                    },
                );
                next_id += 1;
            }
            early_events.push(event);
        }
    }
    assert!(
        hosted.pool.has_urgent_maintenance(),
        "SetTarget(kv_ro) with 24 tail blocks and zero slice must stay in ConvergeTarget"
    );
    assert!(
        early_events.iter().any(|(lane, (id, comp))| {
            *lane == Lane::Hot && *id == RequestId(release_id) && *comp == Completion::Done
        }),
        "Release must bypass in-flight SetTarget(kv_ro): {early_events:?}"
    );
    assert!(
        early_events.iter().any(|(lane, (id, comp))| {
            *lane == Lane::Hot
                && *id == RequestId(batched_grow_id)
                && matches!(comp, Completion::Place { .. })
        }),
        "batched Grow([Owner 2, Owner 4]) on kv_rw must bypass both SetTarget(kv_ro) and Owner 2's \
         deferred Commit(kv_ro): {early_events:?}"
    );
    assert!(
        rw_upcalls >= 2,
        "both batched Grow and Import on kv_rw must allocate while SetTarget(kv_ro) is still \
         converging (rw_upcalls={rw_upcalls}, early_events={early_events:?})"
    );
    assert!(
        !early_events
            .iter()
            .any(|(_, (id, _))| *id == RequestId(commit_ro_id)),
        "Commit(kv_ro) must remain deferred while SetTarget(kv_ro) is converging: {early_events:?}"
    );

    // Finish `SetTarget(kv_ro)` and verify deferred `Commit(kv_ro)` then executes cleanly.
    let mut saw_resized = false;
    let mut saw_commit_upcall = false;
    for _ in 0..64 {
        let _ = hosted.turn(DEPLOYMENT, now);
        now += 10;
        for (_, (id, comp)) in drain_completions(&mut engine) {
            if id == RequestId(shrink_ro_id) && comp == (Completion::Resized { bytes: 64 }) {
                saw_resized = true;
            }
            if let Completion::Upcall {
                question,
                migrate: false,
                arena: Some(1),
                ..
            } = comp
            {
                saw_commit_upcall = true;
                engine.submit(
                    next_id,
                    Request::Reply {
                        question,
                        offsets: vec![Some(0)],
                        moves: Vec::new(),
                    },
                );
                next_id += 1;
            }
        }
        if saw_resized && saw_commit_upcall {
            break;
        }
    }
    assert!(saw_resized, "SetTarget(kv_ro) must finish cleanly");
    assert!(
        saw_commit_upcall,
        "deferred Commit(kv_ro) must run after SetTarget(kv_ro) completes"
    );
    assert_eq!(hosted.refused, 0);
}

/// Regression for S7 mid-phase `t ≈ 191s` decode stall (`PoolGate::owners_conflict` two-hop
/// `SetTarget(kv_ro) -> Commit(owner, class, idx + 1) -> Release(owner, class, prev + 1) ->
/// batched Grow([all active owners])` cascade):
///
/// Under a dual-arena hybrid layout (`class 0 = Appended`, `class 1 = Overwritten` GDN
/// checkpoints sharing `[kv_rw = 0, kv_ro = 1]`), while `SetTarget(kv_ro)` is converging 24
/// unheld tail blocks in `Maintenance::ConvergeTarget`:
/// 1. Submitting `Commit(Owner 2, class 1, at = 2)` followed by disjoint
///    `Release(Owner 2, class 1, at = 1, count = 1)` (matching `Contexts::land_snapshot` releasing
///    `prev != idx`) and a batched `Grow([Owner 2, Owner 4])` on `kv_rw` MUST execute `Release`
///    and batched `Grow` immediately while `SetTarget(kv_ro)` is still converging, leaving only
///    `Commit(Owner 2, at = 2)` deferred behind `SetTarget(kv_ro)`.
/// 2. Submitting `Commit(Owner 3, class 1, at = 1)` followed by an overlapping
///    `Release(Owner 3, class 1, at = 1, count = 1)` MUST keep `Release(Owner 3, at = 1)` ordered
///    strictly behind `Commit(Owner 3, at = 1)` until `SetTarget(kv_ro)` completes.
#[test]
fn dual_arena_kv_ro_shrink_commit_then_disjoint_release_does_not_stall_batched_grow() {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, Duration::ZERO, None);
    let mut layout = dual_arena_layout(32);
    // Add `class 1 = Overwritten` (GDN checkpoints) mapped onto the same dual-arena pair `[0, 1]`.
    let mut gdn_class = layout.classes[0].clone();
    gdn_class.tensors = [2; 32];
    gdn_class.context = Some(Context::Overwritten);
    layout.classes.push(gdn_class);
    layout.groups[0].regions.push(vec![0, 1]);
    if let Some(parts0) = layout.groups[0].parts.first().cloned() {
        layout.groups[0].parts.push(parts0);
    }
    let mut engine = open_with_layout(&mut hosted, &layout);

    let mut next_id = 1u64;
    // Populate 24 unheld cached blocks in `kv_ro` (arena 1) at offsets `64..=24*64` so
    // `SetTarget(1, 64)` stays in multi-turn `ConvergeTarget` under `maintenance_slice == 0`.
    engine.submit(
        next_id,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    next_id += 1;
    settle(&mut hosted, 10);
    let _ = drain_completions(&mut engine);

    engine.submit(
        next_id,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0u8, 24 * 64)])],
        },
    );
    next_id += 1;
    settle(&mut hosted, 20);
    let q_grow = engine.question();
    let offsets: Vec<Option<u64>> = (1..=24).map(|i| Some((i as u64) * 64)).collect();
    engine.submit(
        next_id,
        Request::Reply {
            question: q_grow,
            offsets,
            moves: Vec::new(),
        },
    );
    next_id += 1;
    settle(&mut hosted, 30);
    let _ = drain_completions(&mut engine);

    let ro_keys = keys(24, 0x8D);
    for (at, key) in ro_keys.iter().copied().enumerate() {
        engine.submit(
            next_id,
            Request::Commit {
                owner: OwnerId(1),
                class: 0,
                at: at as u32,
                key,
                tokens: 64,
                after: vec![(GroupId(0), 1)],
            },
        );
        next_id += 1;
    }
    engine.complete(1);
    settle(&mut hosted, 40);
    let mut now = 50u64;
    let mut placed_ro = 0usize;
    for _ in 0..64 {
        let events = drain_completions(&mut engine);
        let mut answered = false;
        for (_, (_, comp)) in events {
            match comp {
                Completion::Upcall {
                    question,
                    migrate,
                    demands,
                    ..
                } => {
                    let reply_offsets: Vec<Option<u64>> = if migrate {
                        Vec::new()
                    } else {
                        (0..demands.len())
                            .map(|_| {
                                placed_ro += 1;
                                Some((placed_ro as u64) * 64)
                            })
                            .collect()
                    };
                    engine.submit(
                        next_id,
                        Request::Reply {
                            question,
                            offsets: reply_offsets,
                            moves: Vec::new(),
                        },
                    );
                    next_id += 1;
                    answered = true;
                }
                Completion::Move { id, .. } => {
                    engine.submit(
                        next_id,
                        Request::Moved {
                            id,
                            ok: true,
                            after: Vec::new(),
                        },
                    );
                    next_id += 1;
                    answered = true;
                }
                _ => {}
            }
        }
        if !answered {
            break;
        }
        settle(&mut hosted, now);
        now += 10;
    }
    assert_eq!(placed_ro, 24);

    // Detach Owner 1 so all 24 `kv_ro` blocks become unheld tail blocks, then attach Owners 2, 3, 4.
    engine.submit(
        next_id,
        Request::Detach {
            owner: OwnerId(1),
            after: Vec::new(),
        },
    );
    next_id += 1;
    settle(&mut hosted, now);
    now += 10;
    for (_, (_, comp)) in drain_completions(&mut engine) {
        if let Completion::Upcall {
            question,
            migrate: true,
            ..
        } = comp
        {
            engine.submit(
                next_id,
                Request::Reply {
                    question,
                    offsets: Vec::new(),
                    moves: Vec::new(),
                },
            );
            next_id += 1;
        }
    }
    settle(&mut hosted, now);
    now += 10;
    let _ = drain_completions(&mut engine);

    for owner_id in [2u64, 3, 4] {
        engine.submit(
            next_id,
            Request::Attach {
                owner: OwnerId(owner_id),
                group: GroupId(0),
            },
        );
        next_id += 1;
    }
    settle(&mut hosted, now);
    now += 10;
    let _ = drain_completions(&mut engine);

    // Seed Owner 2 with GDN checkpoints at positions 1 (previous) and 2 (new), and Owner 3 with
    // GDN checkpoint at position 1 (for the overlapping Commit -> Release check).
    let mut rw_off = 0u64;
    let mut answer_rw_upcalls =
        |hosted: &mut Deployment, engine: &mut Engine, now: &mut u64, next_id: &mut u64| {
            let mut count = 0usize;
            for _ in 0..8 {
                let mut answered = false;
                for (_, (_, comp)) in drain_completions(engine) {
                    if let Completion::Upcall {
                        question,
                        migrate: false,
                        demands,
                        ..
                    } = comp
                    {
                        count += 1;
                        let mut offsets = Vec::with_capacity(demands.len());
                        for _ in 0..demands.len() {
                            offsets.push(Some(rw_off));
                            rw_off += 64;
                        }
                        engine.submit(
                            *next_id,
                            Request::Reply {
                                question,
                                offsets,
                                moves: Vec::new(),
                            },
                        );
                        *next_id += 1;
                        answered = true;
                    }
                }
                if !answered {
                    break;
                }
                settle(hosted, *now);
                *now += 10;
            }
            count
        };

    engine.submit(
        next_id,
        Request::Grow {
            group: GroupId(0),
            stamp: 2,
            items: vec![(OwnerId(2), vec![(1u8, 1)]), (OwnerId(3), vec![(1u8, 1)])],
        },
    );
    next_id += 1;
    settle(&mut hosted, now);
    now += 10;
    assert!(answer_rw_upcalls(&mut hosted, &mut engine, &mut now, &mut next_id) >= 1);

    engine.submit(
        next_id,
        Request::Grow {
            group: GroupId(0),
            stamp: 3,
            items: vec![(OwnerId(2), vec![(1u8, 2)])],
        },
    );
    next_id += 1;
    settle(&mut hosted, now);
    now += 10;
    assert!(answer_rw_upcalls(&mut hosted, &mut engine, &mut now, &mut next_id) >= 1);

    // Now reproduce the exact production order from `Contexts::land_snapshot` during an active
    // `SetTarget(kv_ro)`:
    // 1. `SetTarget(kv_ro = 1, bytes = 64)` -> enters multi-slice `ConvergeTarget`.
    // 2. `Commit(Owner 2, class 1, at = 2)` -> targets `kv_ro` (deferred behind `SetTarget`).
    // 3. `Release(Owner 2, class 1, at = 1, count = 1)` -> disjoint position `1 != 2`, targets
    //    `kv_rw` (MUST execute immediately without trapping behind `Commit(at = 2)`!).
    // 4. Batched `Grow([Owner 2 (class 0 & 1 -> 3), Owner 4 (class 0)])` -> targets `kv_rw` (MUST
    //    execute immediately without stalling behind `SetTarget(kv_ro)`!).
    // 5. `Commit(Owner 3, class 1, at = 1)` -> deferred behind `SetTarget(kv_ro)`.
    // 6. Overlapping `Release(Owner 3, class 1, at = 1, count = 1)` -> SAME position `1`, MUST
    //    stay deferred strictly behind `Commit(Owner 3, at = 1)` until `SetTarget(kv_ro)` finishes.
    let shrink_ro_id = next_id;
    next_id += 1;
    engine.submit(
        shrink_ro_id,
        Request::SetTarget {
            arena: 1,
            bytes: 64,
        },
    );
    let commit_owner2_id = next_id;
    next_id += 1;
    engine.submit(
        commit_owner2_id,
        Request::Commit {
            owner: OwnerId(2),
            class: 1,
            at: 2,
            key: Key([0xB1; 32]),
            tokens: 0,
            after: Vec::new(),
        },
    );
    let release_owner2_disjoint_id = next_id;
    next_id += 1;
    engine.submit(
        release_owner2_disjoint_id,
        Request::Release {
            owner: OwnerId(2),
            class: 1,
            at: 1,
            count: 1,
            after: Vec::new(),
        },
    );
    let batched_grow_id = next_id;
    next_id += 1;
    engine.submit(
        batched_grow_id,
        Request::Grow {
            group: GroupId(0),
            stamp: 4,
            items: vec![
                (OwnerId(2), vec![(0u8, 64), (1u8, 3)]),
                (OwnerId(4), vec![(0u8, 64)]),
            ],
        },
    );
    let commit_owner3_id = next_id;
    next_id += 1;
    engine.submit(
        commit_owner3_id,
        Request::Commit {
            owner: OwnerId(3),
            class: 1,
            at: 1,
            key: Key([0xB2; 32]),
            tokens: 0,
            after: Vec::new(),
        },
    );
    let release_owner3_overlap_id = next_id;
    next_id += 1;
    engine.submit(
        release_owner3_overlap_id,
        Request::Release {
            owner: OwnerId(3),
            class: 1,
            at: 1,
            count: 1,
            after: Vec::new(),
        },
    );

    let mut early_events = Vec::new();
    let mut rw_upcalls = 0usize;
    for _ in 0..8 {
        let _ = hosted.turn(DEPLOYMENT, now);
        now += 10;
        for event in drain_completions(&mut engine) {
            if let (
                Lane::Hot,
                (
                    RequestId(0),
                    Completion::Upcall {
                        question,
                        migrate: false,
                        arena: Some(0),
                        demands,
                        ..
                    },
                ),
            ) = &event
            {
                rw_upcalls += 1;
                let mut offsets = Vec::with_capacity(demands.len());
                for _ in 0..demands.len() {
                    offsets.push(Some(rw_off));
                    rw_off += 64;
                }
                engine.submit(
                    next_id,
                    Request::Reply {
                        question: *question,
                        offsets,
                        moves: Vec::new(),
                    },
                );
                next_id += 1;
            }
            early_events.push(event);
        }
    }

    assert!(
        hosted.pool.has_urgent_maintenance(),
        "SetTarget(kv_ro) with 24 tail blocks and zero slice must stay in ConvergeTarget"
    );
    assert!(
        early_events.iter().any(|(lane, (id, comp))| {
            *lane == Lane::Hot
                && *id == RequestId(release_owner2_disjoint_id)
                && *comp == Completion::Done
        }),
        "disjoint Release(Owner 2, class 1, at = 1) after Commit(at = 2) must bypass \
         SetTarget(kv_ro) immediately: {early_events:?}"
    );
    assert!(
        early_events.iter().any(|(lane, (id, comp))| {
            *lane == Lane::Hot
                && *id == RequestId(batched_grow_id)
                && matches!(comp, Completion::Place { .. })
        }),
        "batched Grow([Owner 2, Owner 4]) on kv_rw must complete immediately while SetTarget(kv_ro) \
         is converging: {early_events:?}"
    );
    assert!(
        rw_upcalls >= 1,
        "batched Grow on kv_rw must allocate immediately during ConvergeTarget"
    );
    assert!(
        !early_events.iter().any(|(_, (id, _))| {
            *id == RequestId(commit_owner2_id)
                || *id == RequestId(commit_owner3_id)
                || *id == RequestId(release_owner3_overlap_id)
        }),
        "Commit(kv_ro) and overlapping Release(Owner 3, at = 1) must stay deferred while \
         SetTarget(kv_ro) is converging: {early_events:?}"
    );

    // Finish `SetTarget(kv_ro)` and verify both deferred `Commit`s and the overlapping `Release`
    // complete cleanly in order with zero refusals.
    let mut saw_resized = false;
    let mut ro_commit_upcalls = 0usize;
    let mut saw_overlap_release_done = false;
    let mut ro_off = 0u64;
    for _ in 0..80 {
        let _ = hosted.turn(DEPLOYMENT, now);
        now += 10;
        for (_, (id, comp)) in drain_completions(&mut engine) {
            if id == RequestId(shrink_ro_id) && comp == (Completion::Resized { bytes: 64 }) {
                saw_resized = true;
            }
            if id == RequestId(release_owner3_overlap_id) && comp == Completion::Done {
                saw_overlap_release_done = true;
            }
            match comp {
                Completion::Upcall {
                    question,
                    migrate: false,
                    arena: Some(1),
                    demands,
                    ..
                } => {
                    ro_commit_upcalls += 1;
                    let mut offsets = Vec::with_capacity(demands.len());
                    for _ in 0..demands.len() {
                        offsets.push(Some(ro_off));
                        ro_off += 64;
                    }
                    engine.submit(
                        next_id,
                        Request::Reply {
                            question,
                            offsets,
                            moves: Vec::new(),
                        },
                    );
                    next_id += 1;
                }
                Completion::Move { id: move_id, .. } => {
                    engine.submit(
                        next_id,
                        Request::Moved {
                            id: move_id,
                            ok: true,
                            after: Vec::new(),
                        },
                    );
                    next_id += 1;
                }
                _ => {}
            }
        }
        if saw_resized && ro_commit_upcalls >= 2 && saw_overlap_release_done {
            break;
        }
    }
    assert!(saw_resized, "SetTarget(kv_ro) must finish cleanly");
    assert!(
        ro_commit_upcalls >= 2,
        "both deferred Commit(kv_ro) requests must run after SetTarget(kv_ro) finishes"
    );
    assert!(
        saw_overlap_release_done,
        "overlapping Release(Owner 3, at = 1) must complete cleanly after Commit(Owner 3, at = 1)"
    );
    assert_eq!(hosted.refused, 0);
}
