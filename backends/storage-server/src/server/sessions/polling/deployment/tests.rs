//! Tests for a deployment's buffer-pool thread: interface-version fixity gating
//! (`Completion::Fixed` only from version 17 ([`FIXED_SINCE`]) on) and snapshot-plus-log replay
//! reaching the predecessor's exact pool image at a handover boundary.

use std::sync::atomic::Ordering;

use storage::protocol::Key;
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

/// The layout of an engine whose interface spans versions 16 to `newest`: one scheduler of two
/// groups on memories of their own, whose KV class is paged in the arena region `units` of four
/// units of 64 bytes, with host copies in `host`; and a class of latents in `latents`.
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
        oldest: 16,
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

/// A deployment with one session opened by an engine of versions 16 to `newest`, and the
/// session's queue pair; the session agreed on `newest`.
fn opened(newest: u32) -> (Deployment, QueueId) {
    let mut hosted = Deployment::new(DEPLOYMENT, (1_000, 1_000), None);
    let (client, opened, _descriptors) = hosted
        .open(DEPLOYMENT, &layout(newest))
        .expect("the pool admits the layout");
    assert_eq!(opened.version, Some(newest));

    (hosted, (client, 0))
}

/// Carries `output`, as the pool produced it, to the deployment's queue pairs.
fn carry(hosted: &mut Deployment, output: Output) {
    let mut produced = Vec::new();
    let mut to = Carry {
        deployment: DEPLOYMENT,
        queues: &mut hosted.queues,
        outstanding: &mut hosted.outstanding,
        refused: &mut hosted.refused,
        produced: &mut produced,
    };
    assert!(to.carry(output).is_none());
}

/// The completions written to queue pair `queue` and not yet read by its engine, in order.
fn written(hosted: &Deployment, queue: QueueId) -> Vec<Completion> {
    hosted.queues[&queue]
        .pending
        .iter()
        .map(|record| {
            Completion::decode(record)
                .expect("a record of this build")
                .1
        })
        .collect()
}

/// A session of version 16 is written nothing when the pool fixes places in its arenas, and is
/// served on: the places freed after it reach it. A session of version 17 is written the fixity,
/// then the places freed.
#[test]
fn fixity_reaches_a_session_of_version_17_and_none_of_version_16() {
    let pages = vec![Page {
        arena: 0,
        offset: 0,
        bytes: 64,
    }];

    for (newest, told) in [(16, false), (17, true)] {
        let (mut hosted, queue) = opened(newest);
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

        let mut expected = Vec::new();
        if told {
            expected.push(Completion::Fixed {
                pages: pages.clone(),
                fixed: true,
            });
        }
        expected.push(Completion::Freed {
            pages: pages.clone(),
        });
        assert_eq!(written(&hosted, queue), expected, "version {newest}");
    }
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
        let mut record = Vec::new();
        request.encode(RequestId(number), &mut record);
        assert!(self.pair.submit(&record).unwrap());
    }

    /// The next completion the pool wrote; the pool's turns ran before it is read.
    fn completion(&mut self) -> (RequestId, Completion) {
        let mut record = Vec::new();
        assert!(
            self.pair.next_completion(&mut record).unwrap(),
            "no completion was written"
        );
        Completion::decode(&record).unwrap()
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
        hosted.deliver(DEPLOYMENT);
        if !busy {
            return;
        }
    }
}

fn image(pool: &crate::buffer_pool::BufferPool) -> Vec<u8> {
    serde_image::to_vec(pool).unwrap()
}

/// The successor that restores the snapshot and replays the log's batches holds the predecessor's
/// pool at the boundary, image for image: the ledger's answered and unanswered questions, a commit
/// that waited for its batch, and the clock of a tick no input followed.
#[test]
fn a_snapshot_and_its_log_reach_the_pool_at_the_boundary() {
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, None);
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
    let snapshot = hosted.snapshot(DEPLOYMENT).unwrap();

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
    let input = crate::buffer_pool::trace::Input::Request(queue, reply);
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
    let mut hosted = Deployment::new(DEPLOYMENT, LIMITS, None);
    assert!(hosted.close_log(DEPLOYMENT).is_err());
    hosted.snapshot(DEPLOYMENT).unwrap();
    hosted.close_log(DEPLOYMENT).unwrap();
    // A closed log records no more: the next boundary needs a snapshot of its own.
    assert!(hosted.close_log(DEPLOYMENT).is_err());
}
