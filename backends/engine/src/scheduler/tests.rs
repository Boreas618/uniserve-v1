//! Scheduler drain, shrink, and lifecycle unit tests.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use proto::config::DeviceKind;
use proto::request::MigrationCause;
use storage::runtime::{
    self, Class, Completion, Context, Group, GroupId, Location, Medium, Open, Opened, Page, Region,
    Registers, Request, RequestId, Segments,
};
use storage::{Key, QueuePair};

use super::*;
use crate::batch::capacity::CapturedShapes;
use crate::batch::{BatchExtent, BatchOutput, Generations, Shape, StepMode, TimingCounters};
use crate::scheduler::types::tests::{built_in, capacity, tuned};
use crate::storage::pool::StepChunks;

const PAGE: u64 = 4096;

/// Minimal synchronous executor recording batches and mapped completions for CPU scheduler
/// unit tests without spawning worker threads or opening any GPU device.
#[derive(Default)]
struct RecordingExecutor {
    submitted: Arc<Mutex<Vec<ScheduleOutput>>>,
    mapped: Arc<Mutex<Vec<Completion>>>,
    stamped: Arc<Mutex<Vec<Request>>>,
}

impl Executor for RecordingExecutor {
    fn submit(&self, batch: ScheduleOutput) {
        self.submitted.lock().unwrap().push(batch);
    }

    fn map(&self, _: GroupId, mappings: Vec<crate::scheduler::Mapping>) {
        self.mapped
            .lock()
            .unwrap()
            .extend(mappings.into_iter().map(|mapping| mapping.completion));
    }

    fn stamp(&self, _group: GroupId, requests: Vec<Request>) {
        self.stamped.lock().unwrap().extend(requests);
    }
}

type SharedBatches = Arc<Mutex<Vec<ScheduleOutput>>>;
type SharedCompletions = Arc<Mutex<Vec<Completion>>>;

fn make_scheduler() -> (Scheduler, QueuePair, SharedBatches, SharedCompletions) {
    let mut pool = QueuePair::create(1 << 20, 1).unwrap();
    let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
    let mut scratch = Vec::new();
    while pool.next_request(&mut scratch).unwrap() {}

    let group_id = GroupId(0);
    let layout = Open {
        oldest: runtime::VERSIONS.oldest(),
        newest: Some(runtime::VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: vec![
            Region {
                name: "kv".to_owned(),
                tier: Medium::Device,
                space: "kv".to_owned(),
                unit_bytes: PAGE,
                part_bytes: PAGE,
                reserved: 0,
                units: 2,
                limit: 4,
                segments: Vec::new(),
                memory: String::new(),
            },
            Region {
                name: "slots 1".to_owned(),
                tier: Medium::Device,
                space: "slots 1".to_owned(),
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
        groups: vec![Group {
            id: group_id,
            memory: "memory".to_owned(),
            slots: 16,
            regions: vec![vec![0], Vec::new()],
            receives: Vec::new(),
            parts: Vec::new(),
        }],
        schedulers: vec![vec![group_id]],
    };
    let opened = Opened {
        regions: vec![(0, 2), (1, 4)],
        segments: vec![Segments::default(), Segments::default()],
        limits: vec![4, 4],
        registers: vec![Registers { completed: vec![0] }],
        session: 1,
        version: Some(runtime::VERSIONS.newest()),
        transports: Vec::new(),
    };

    let mut cap = capacity();
    cap.functions.insert("prefill".to_owned(), 16);
    cap.buckets = CapturedShapes::from(vec![Shape {
        function: Cow::Borrowed("prefill"),
        mode: StepMode::default(),
        rows: 16,
        tokens: 64,
        extent: BatchExtent::None,
    }]);
    let group_cfg = WorkerGroupConfig::data_parallel(
        &["localhost".to_owned()],
        DeviceKind::Cpu,
        1,
        1,
        2,
        BTreeMap::new(),
    )
    .remove(0);

    let executor = RecordingExecutor::default();
    let submitted = Arc::clone(&executor.submitted);
    let mapped = Arc::clone(&executor.mapped);
    let (out_tx, _out_rx) = crossbeam_channel::unbounded();
    let scheduler = Scheduler::new(
        SchedulerConfig::default(),
        GenerationLimits::default(),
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
    .expect("scheduler builds on CPU");
    (scheduler, pool, submitted, mapped)
}

fn drain_requests(pool: &mut QueuePair) -> Vec<(RequestId, Request)> {
    let mut out = Vec::new();
    let mut record = Vec::new();
    while pool.next_request(&mut record).unwrap() {
        out.push(Request::decode(&record).unwrap());
    }
    out
}

fn push_completion(pool: &mut QueuePair, id: RequestId, completion: Completion) {
    let mut record = Vec::new();
    completion.encode(id, &mut record);
    assert!(pool.complete(&record).unwrap());
}

/// Answers, as the pool does, the confirming `Owners` listing a pre-copy submits once every
/// follow started, with `runs`: the listing reserves its lane's whole completion ring, so the
/// requests behind it post only once it is answered. Returns the other requests drained with it.
fn answer_confirming_listing(
    pool: &mut QueuePair,
    runs: &[(u32, OwnerId, u8, u32, u32)],
) -> Vec<(RequestId, Request)> {
    let mut others = Vec::new();
    for (id, req) in drain_requests(pool) {
        if matches!(req, Request::Owners) {
            push_completion(
                pool,
                id,
                Completion::Owners {
                    runs: runs.to_vec(),
                },
            );
        } else {
            others.push((id, req));
        }
    }
    others
}

/// Drives the initial startup catalogue `Request::List` so `catalogue_known` is set and the
/// queue pair has zero outstanding ring reservation before a test begins.
fn finish_initial_listing(
    sched: &mut Scheduler,
    pool: &mut QueuePair,
    keys: Vec<(Key, u8, u16, u8, u64, u64)>,
) {
    sched.step();
    let reqs = drain_requests(pool);
    if let Some(list_id) = reqs
        .iter()
        .find_map(|(id, req)| matches!(req, Request::List).then_some(*id))
    {
        push_completion(pool, list_id, Completion::Listing { keys });
        sched.step();
        let _ = drain_requests(pool);
    } else if !keys.is_empty() {
        sched.apply(Message::Relist);
        sched.step();
        let reqs = drain_requests(pool);
        let list_id = reqs
            .iter()
            .find_map(|(id, req)| matches!(req, Request::List).then_some(*id))
            .expect("Relist submits Request::List");
        push_completion(pool, list_id, Completion::Listing { keys });
        sched.step();
        let _ = drain_requests(pool);
    }
}

/// A drain closes the session's admission in the buffer pool, so the pool learns that the
/// session attaches no owner from then on (`Request::Admission`); the `Resume` that cancels the
/// drain opens it again before the scheduler admits anything.
#[test]
fn a_drain_closes_the_session_s_admission_and_a_resume_opens_it_again() {
    let (mut sched, mut pool, _, _) = make_scheduler();
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    let (reply_tx, _reply_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Drain(
        MigrationCause::Drain,
        Some(Instant::now()),
        false,
        true,
        reply_tx,
    ));
    sched.step();
    let drained = drain_requests(&mut pool);
    let closed = drained
        .iter()
        .position(|(_, request)| *request == Request::Admission { open: false })
        .unwrap_or_else(|| panic!("the drain closes the admission: {drained:?}"));
    assert!(
        drained[..closed]
            .iter()
            .all(|(_, request)| !matches!(request, Request::Lend { .. })),
        "the admission closes before any lend: {drained:?}"
    );
    for (id, request) in &drained {
        if matches!(request, Request::Admission { .. }) {
            push_completion(&mut pool, *id, Completion::Done);
        }
    }

    sched.apply(Message::Resume);
    sched.step();
    let resumed = drain_requests(&mut pool);
    let opened = resumed
        .iter()
        .position(|(_, request)| *request == Request::Admission { open: true })
        .unwrap_or_else(|| panic!("the resume opens the admission: {resumed:?}"));
    assert!(
        resumed[..opened]
            .iter()
            .all(|(_, request)| !matches!(request, Request::Attach { .. })),
        "the admission opens before any attach: {resumed:?}"
    );
}

/// Regression for the `Drain` `Request::Attach` spin storm: waiting P/D continuations carrying a
/// standing lend must submit their zero-page returns (`Attach` + `Import { tables: [] }`) strictly
/// ahead of `Request::Admission { open: false }`, and answering those returns after admission
/// closes must cleanly submit `Request::Detach` with zero refused attaches.
#[test]
fn drain_returns_waiting_lends_before_closing_admission() {
    let (mut sched, mut pool, outputs, stamped) = make_slot_region_scheduler(4);
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    // Pause admission so both P/D continuations remain in `requests.waiting` when `Drain` arrives.
    let (pause_tx, _pause_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Pause(pause_tx));
    sched.step();
    let _ = drain_requests(&mut pool);

    let root = sched.lend_root(0);
    for (req_id, lender_owner) in [(101u64, 701u64), (102u64, 702u64)] {
        let lend = proto::request::Lend {
            endpoint: Some("10.0.0.8:9000".to_owned()),
            session: 9,
            owner: lender_owner,
            tokens: 32,
            root: Some(root),
        };
        sched.apply(Message::AddRequest(
            slot_test_request(req_id, vec![1; 32], Some(lend)),
            std::num::NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
    }
    sched.step();
    assert_eq!(sched.requests.waiting.len(), 2);

    let (reply_tx, _reply_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Drain(
        MigrationCause::Drain,
        Some(Instant::now() + Duration::from_secs(10)),
        true,
        true,
        reply_tx,
    ));
    sched.step();

    let drained = drain_requests(&mut pool);
    let closed = drained
        .iter()
        .position(|(_, request)| *request == Request::Admission { open: false })
        .unwrap_or_else(|| panic!("the drain closes the admission: {drained:?}"));

    let attaches_before: Vec<OwnerId> = drained[..closed]
        .iter()
        .filter_map(|(_, req)| match req {
            Request::Attach { owner, .. } => Some(*owner),
            _ => None,
        })
        .collect();
    let imports_before: Vec<(OwnerId, u64)> = drained[..closed]
        .iter()
        .filter_map(|(_, req)| match req {
            Request::Import {
                owner,
                tables,
                lender,
                follow: false,
                ..
            } if tables.is_empty() => Some((*owner, lender.owner.0)),
            _ => None,
        })
        .collect();
    assert_eq!(
        attaches_before.len(),
        2,
        "both waiting lends must attach before Admission(open: false): {drained:?}"
    );
    assert_eq!(
        imports_before.len(),
        2,
        "both waiting lends must submit zero-page return Imports before Admission(open: false): {drained:?}"
    );
    assert!(
        drained[closed + 1..]
            .iter()
            .all(|(_, req)| !matches!(req, Request::Attach { .. })),
        "no Attach may follow Admission(open: false): {drained:?}"
    );

    // Answer the pre-close return attaches/imports and Admission(open: false): each completed
    // return must submit Detach cleanly while admission remains closed.
    for (id, req) in &drained {
        match req {
            Request::Attach { .. } => {
                push_completion(&mut pool, *id, Completion::Attached { slot: 1 });
            }
            Request::Import { .. } => {
                push_completion(&mut pool, *id, Completion::Imported { pages: Vec::new() });
            }
            Request::Admission { .. } => {
                push_completion(&mut pool, *id, Completion::Done);
            }
            _ => {}
        }
    }
    sched.step();
    flush_stamped(&mut sched, &stamped);
    let after = drain_requests(&mut pool);
    let detached: Vec<OwnerId> = after
        .iter()
        .filter_map(|(_, req)| match req {
            Request::Detach { owner, .. } => Some(*owner),
            _ => None,
        })
        .collect();
    assert_eq!(
        detached, attaches_before,
        "both transient return owners must detach after their zero-page imports land"
    );
    assert!(
        after
            .iter()
            .all(|(_, req)| !matches!(req, Request::Attach { .. })),
        "no Attach may be emitted while admission is closed: {after:?}"
    );

    let migratable_count = outputs
        .try_iter()
        .filter_map(|out| match out {
            Output::Events(events) => Some(events),
            _ => None,
        })
        .flatten()
        .filter(|(_, ev)| {
            matches!(
                ev,
                proto::request::Event::Migratable {
                    cause: MigrationCause::Drain,
                    lend: None,
                    ..
                }
            )
        })
        .count();
    assert_eq!(
        migratable_count, 2,
        "both waiting continuations must leave as Migratable(Drain, lend: None)"
    );
}

/// Regression for the `Drain` `Request::Attach` spin storm: lends queued while session admission
/// is closed (e.g. arriving during drain) and cross-replica `Message::Follow`s arriving during
/// drain must NEVER submit `Request::Attach` while `is_admission_closed()` is true, and queued
/// lends must flush strictly after `Request::Admission { open: true }` on `Message::Resume`.
#[test]
fn pending_returns_never_attach_while_admission_closed_and_flush_on_resume() {
    let (mut sched, mut pool, _, _) = make_scheduler();
    sched.policy.config.chunked_prefill_size = std::num::NonZeroUsize::new(16);
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    let (reply_tx, _reply_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Drain(
        MigrationCause::Drain,
        Some(Instant::now() + Duration::from_secs(10)),
        false,
        true,
        reply_tx,
    ));
    sched.step();
    for (id, req) in drain_requests(&mut pool) {
        if matches!(req, Request::Admission { .. }) {
            push_completion(&mut pool, id, Completion::Done);
        }
    }
    assert!(sched.control.is_admission_closed());

    let root = sched.lend_root(0);
    for (req_id, lender_owner) in [(201u64, 801u64), (202u64, 802u64)] {
        let lend = proto::request::Lend {
            endpoint: Some("10.0.0.8:9000".to_owned()),
            session: 9,
            owner: lender_owner,
            tokens: 32,
            root: Some(root),
        };
        sched.apply(Message::AddRequest(
            slot_test_request(req_id, vec![2; 32], Some(lend)),
            std::num::NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
    }
    sched.apply(Message::Follow(FollowRequest {
        endpoint: Some("10.0.0.8:9000".to_owned()),
        session: 9,
        owner: OwnerId(803),
        prompt_tokens: 64,
        trace: 0,
    }));
    sched.step();
    sched.flush_pending_returns();
    sched.step();

    let during_drain = drain_requests(&mut pool);
    assert!(
        during_drain
            .iter()
            .all(|(_, req)| !matches!(req, Request::Attach { .. })),
        "zero Request::Attach may be submitted while admission is closed: {during_drain:?}"
    );
    assert_eq!(sched.handoff.pending_returns.len(), 2);

    // Rollback/Resume reopens admission and flushes both queued lends strictly behind
    // `Request::Admission { open: true }`.
    sched.apply(Message::Resume);
    sched.step();
    let resumed = drain_requests(&mut pool);
    let opened = resumed
        .iter()
        .position(|(_, req)| *req == Request::Admission { open: true })
        .unwrap_or_else(|| panic!("Resume must reopen admission: {resumed:?}"));
    assert!(
        resumed[..opened]
            .iter()
            .all(|(_, req)| !matches!(req, Request::Attach { .. })),
        "no Attach may precede Admission(open: true): {resumed:?}"
    );
    let returned_lenders: Vec<u64> = resumed[opened + 1..]
        .iter()
        .filter_map(|(_, req)| match req {
            Request::Import {
                tables,
                lender,
                follow: false,
                ..
            } if tables.is_empty() => Some(lender.owner.0),
            _ => None,
        })
        .collect();
    assert_eq!(
        returned_lenders,
        vec![801, 802],
        "both queued lends must flush behind Admission(open: true) on Resume: {resumed:?}"
    );
    assert!(sched.handoff.pending_returns.is_empty());
}

/// Regression for the `attach_failed` ping-pong spin: when `Request::Attach` fails for a
/// zero-page lend return (`ImportPhase::Returning { then: AfterReturn::Detach(_) }`) while
/// another lend sits in `pending_returns`, `attach_failed` must unwind `held` without invoking
/// `slot_row_freed()` / immediately re-submitting the next lend in a spin loop.
#[test]
fn failed_return_attach_with_multiple_lends_does_not_spin() {
    let (mut sched, mut pool, _, _) = make_scheduler();
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    // Leave exactly one open slot so Lend 1 attaches while Lend 2 waits in `pending_returns`.
    let open = sched.groups[0].open_slots();
    sched.groups[0].held = open.saturating_sub(1);
    let baseline_held = sched.groups[0].held;

    let root = sched.lend_root(0);
    for lender_owner in [901u64, 902u64] {
        sched.return_unattached_lend(&proto::request::Lend {
            endpoint: Some("10.0.0.8:9000".to_owned()),
            session: 11,
            owner: lender_owner,
            tokens: 32,
            root: Some(root),
        });
    }
    sched.step();

    let first_wave = drain_requests(&mut pool);
    let (attach_id, failed_owner) = first_wave
        .iter()
        .find_map(|(id, req)| match req {
            Request::Attach { owner, .. } => Some((*id, *owner)),
            _ => None,
        })
        .expect("first lend submits Request::Attach");
    let import_id = first_wave
        .iter()
        .find_map(|(id, req)| match req {
            Request::Import { owner, .. } if *owner == failed_owner => Some(*id),
            _ => None,
        })
        .expect("first lend submits paired zero-page Request::Import");
    assert_eq!(sched.handoff.pending_returns.len(), 1);

    // Pool refuses the Attach (and the paired Import because the owner never attached).
    push_completion(
        &mut pool,
        attach_id,
        Completion::Shortage {
            owner: Some(failed_owner),
            rollback_pages: Vec::new(),
        },
    );
    push_completion(
        &mut pool,
        import_id,
        Completion::Refused {
            cause: storage::runtime::Cause::Owner,
        },
    );
    sched.step();

    let after_failure = drain_requests(&mut pool);
    assert!(
        after_failure
            .iter()
            .all(|(_, req)| !matches!(req, Request::Attach { .. })),
        "failed return Attach must NOT immediately re-submit another Attach: {after_failure:?}"
    );
    assert_eq!(
        sched.groups[0].held, baseline_held,
        "optimistic held count must unwind cleanly on Attach failure"
    );
    let queued_owners: Vec<u64> = sched
        .handoff
        .pending_returns
        .iter()
        .map(|lend| lend.owner)
        .collect();
    assert_eq!(
        queued_owners,
        vec![901, 902],
        "failed lend must stay at the front of pending_returns without spinning"
    );

    // A genuine slot free (an existing standing lend detaches) retries Lend 1 cleanly.
    sched.handoff.standing.insert(
        OwnerId(999),
        super::handoff::StandingLend {
            request: proto::request::RequestId(999),
            home: 0,
            drain: false,
            detaching: false,
        },
    );
    sched.detached(OwnerId(999), &[]);
    sched.step();
    let retried = drain_requests(&mut pool);
    assert!(
        retried.iter().any(|(_, req)| matches!(
            req,
            Request::Import {
                tables,
                lender,
                follow: false,
                ..
            } if tables.is_empty() && lender.owner == OwnerId(901)
        )),
        "a genuine slot_row_freed must retry the queued lend: {retried:?}"
    );
}

/// Regression for event-driven shrinking drain: when a shrinking drain's final `SetTarget(0)`
/// returns `bytes > 0`:
///   1. The short shrink emits `Request::List` (`relist_shrunk`) without spinning `Request::Evict`
///      or re-emitting `SetTarget(0)` in the same step;
///   2. Tight steps with no progress emit neither `Request::Evict` nor `SetTarget(0)` (strictly
///      event-driven, no periodic tick timer);
///   3. Once a progress event (`Completion::Freed`) arrives, `retry_drain_shrink` immediately
///      re-submits `SetTarget(0)`, and `Resized(0)` completes the drain cleanly.
#[test]
fn draining_shrink_syncs_catalogue_and_never_spins_aside_or_starves_resize_zero() {
    let (mut sched, mut pool, _, _) = make_scheduler();
    let clock = Clock::driven();
    sched.set_clock(clock);
    let cached_key = Key([0x42; 32]);

    // Seed the scheduler with one cached block via the initial catalogue listing.
    finish_initial_listing(&mut sched, &mut pool, vec![(cached_key, 0, 16, 0, 1, 0)]);

    // Begin a shrinking drain (`shrink = true, lend = false`).
    let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Drain(
        MigrationCause::Drain,
        Some(Instant::now()),
        true,
        false,
        reply_tx,
    ));

    // Answer every `Evict` with `keys: []` and answer any pre-final `give_back` target with `PAGE`
    // (`2*PAGE -> PAGE`) so the final `drain.shrinking` pass asks `SetTarget(0)`.
    let mut final_resize_id = None;
    for _ in 0..12 {
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                Request::Evict { .. } => {
                    push_completion(&mut pool, id, Completion::Evicted { keys: Vec::new() });
                }
                Request::List => {
                    push_completion(
                        &mut pool,
                        id,
                        Completion::Listing {
                            keys: vec![(cached_key, 0, 16, 0, 1, 0)],
                        },
                    );
                }
                Request::SetTarget { arena: 0, bytes: 0 } => {
                    if sched.control.drain_shrinking().is_some() {
                        final_resize_id = Some(id);
                    } else {
                        push_completion(&mut pool, id, Completion::Resized { bytes: PAGE });
                    }
                }
                _ => {}
            }
        }
        if final_resize_id.is_some() {
            break;
        }
    }
    let final_resize_id = final_resize_id.expect("drain enters final SetTarget(0)");

    // Answer the first final `SetTarget(0)` short (`bytes = PAGE`):
    // (1) Must submit `Request::List` (`relist_shrunk`), and must neither spin `Request::Evict`
    //     nor immediately re-submit `SetTarget(0)` in the same step.
    push_completion(
        &mut pool,
        final_resize_id,
        Completion::Resized { bytes: PAGE },
    );
    sched.step();
    let after_short = drain_requests(&mut pool);
    let shrunk_list_id = after_short
        .iter()
        .find_map(|(id, req)| matches!(req, Request::List).then_some(*id))
        .expect("short final SetTarget must trigger relist_shrunk()");
    assert!(
        after_short
            .iter()
            .all(|(_, req)| !matches!(req, Request::Evict { .. })),
        "short final SetTarget must not spin Evict: {after_short:?}"
    );
    assert!(
        after_short
            .iter()
            .all(|(_, req)| !matches!(req, Request::SetTarget { .. })),
        "short final SetTarget must wait for an event-driven progress signal: {after_short:?}"
    );

    // Answer `Request::List` still holding `cached_key`.
    push_completion(
        &mut pool,
        shrunk_list_id,
        Completion::Listing {
            keys: vec![(cached_key, 0, 16, 0, 1, 0)],
        },
    );

    // (2) Pump 3 tight steps with no progress: zero `Request::Evict` spam AND zero premature
    //     `SetTarget(0)` spin!
    for _ in 0..3 {
        sched.step();
        let burst = drain_requests(&mut pool);
        assert!(
            burst
                .iter()
                .all(|(_, req)| !matches!(req, Request::Evict { .. })),
            "must never spin Request::Evict during retry_drain_shrink: {burst:?}"
        );
        assert!(
            burst
                .iter()
                .all(|(_, req)| !matches!(req, Request::SetTarget { .. })),
            "retry_drain_shrink must not spin without a progress event: {burst:?}"
        );
    }

    // (3) A real progress event (`Completion::Freed`) immediately retries `SetTarget(0)`!
    push_completion(
        &mut pool,
        RequestId(0),
        Completion::Freed {
            pages: vec![Page {
                arena: 0,
                offset: 0,
                bytes: PAGE,
            }],
        },
    );
    sched.step();
    let after_freed = drain_requests(&mut pool);
    let retry_resize_id = after_freed
        .iter()
        .find_map(|(id, req)| match req {
            Request::SetTarget { arena: 0, bytes: 0 } => Some(*id),
            _ => None,
        })
        .expect("Completion::Freed must trigger event-driven SetTarget(0) retry");

    // (4) Answer final `SetTarget(0)` with `bytes == 0`: drain finishes cleanly.
    push_completion(&mut pool, retry_resize_id, Completion::Resized { bytes: 0 });
    sched.step();
    assert_eq!(
        reply_rx.try_recv(),
        Ok(()),
        "drain must complete cleanly once SetTarget(0) returns 0"
    );
}

/// A halted scheduler submits nothing between the reply to its `Halt` and its `Resume`: a move
/// that arrives while the ranks change what they serve waits, and the batch that carries it out
/// is formed after the `Resume`, within the limits the scheduler took at the boundary.
#[test]
fn a_halted_scheduler_carries_a_move_after_its_resume_within_the_limits_it_took() {
    let (mut sched, mut pool, submitted, mapped) = make_scheduler();
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    // Nothing is in flight: the halt is replied to at the next step.
    let (reply, replied) = crossbeam_channel::bounded(1);
    sched.apply(Message::Halt(reply));
    sched.step();
    replied
        .try_recv()
        .expect("a scheduler with nothing in flight stands at its boundary");

    // A move arrives during the halt: its group's workers are passed it, and no batch carries
    // it out yet.
    push_completion(
        &mut pool,
        RequestId(0),
        Completion::Move {
            id: 7,
            page: Page {
                arena: 0,
                offset: PAGE,
                bytes: PAGE,
            },
            to: Location::Page(Page {
                arena: 0,
                offset: 0,
                bytes: PAGE,
            }),
            after: Vec::new(),
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);
    assert_eq!(mapped.lock().unwrap().len(), 1, "the move was passed on");
    assert!(
        submitted.lock().unwrap().is_empty(),
        "a halted scheduler submits no batch, a carrier included"
    );

    // The generation that switches at the boundary serves `verify` on the group's ranks.
    let group = GroupId(0);
    let functions = BTreeMap::from([("prefill".to_owned(), 16), ("verify".to_owned(), 16)]);
    let buckets = vec![
        Shape {
            function: Cow::Borrowed("prefill"),
            mode: StepMode::default(),
            rows: 16,
            tokens: 64,
            extent: BatchExtent::None,
        },
        Shape::verify(16, 64, true),
    ];
    let limits = GraphLimits {
        config: sched.policy.stated.clone(),
        buckets: vec![(group, buckets)],
        functions: vec![(group, functions)],
        max_logprobs: sched.policy.limits.max_logprobs,
        model: None,
    };
    let (reply, replied) = crossbeam_channel::bounded(1);
    sched.apply(Message::SetGraphs(Arc::new(limits), reply));
    replied.try_recv().expect("the scheduler took the limits");
    sched.step();
    assert!(submitted.lock().unwrap().is_empty());

    // The boundary ends: the move is carried out by a batch of the generation's function.
    sched.apply(Message::Resume);
    sched.step();
    let carrier = submitted
        .lock()
        .unwrap()
        .pop()
        .expect("the move's carrier follows the resume");
    assert_eq!(carrier.shape.rows, 0);
    assert_eq!(carrier.function, "verify");
}

/// Regression for W-1 Part (b) move-carrier race: `respond_to_drain` must wait for any
/// queued pool-initiated `Completion::Move` and its pending carrier batch to complete before
/// issuing the final `Resize(0)`.
#[test]
fn drain_final_shrink_waits_for_queued_move_and_pending_carrier() {
    let (mut sched, mut pool, submitted, mapped) = make_scheduler();
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    // Deliver an unsolicited `Completion::Move` and step once so the scheduler maps the move
    // onto group 0 and launches its empty carrier batch (`in_flight == 1`).
    push_completion(
        &mut pool,
        RequestId(0),
        Completion::Move {
            id: 7,
            page: Page {
                arena: 0,
                offset: PAGE,
                bytes: PAGE,
            },
            to: Location::Page(Page {
                arena: 0,
                offset: 0,
                bytes: PAGE,
            }),
            after: Vec::new(),
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);
    assert_eq!(
        mapped.lock().unwrap().len(),
        1,
        "move was mapped to executor"
    );
    let carrier = submitted
        .lock()
        .unwrap()
        .pop()
        .expect("empty carrier batch submitted for mapped move");

    // Now begin a shrinking drain while the carrier batch is in flight (`in_flight == 1`).
    // Also queue a second `Completion::Move` that cannot start until the first carrier ends.
    push_completion(
        &mut pool,
        RequestId(0),
        Completion::Move {
            id: 8,
            page: Page {
                arena: 0,
                offset: 0,
                bytes: PAGE,
            },
            to: Location::Page(Page {
                arena: 0,
                offset: PAGE,
                bytes: PAGE,
            }),
            after: Vec::new(),
        },
    );
    let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Drain(
        MigrationCause::Drain,
        Some(Instant::now()),
        true,
        false,
        reply_tx,
    ));

    // While carrier #1 is in flight (and move #2 waits in `pair.moves`), drain must NOT enter
    // the final `shrinking` `Resize(0)` pass.
    sched.step();
    let while_busy = drain_requests(&mut pool);
    assert!(
        sched.control.is_draining() && sched.control.drain_shrinking().is_none(),
        "drain must not enter final shrinking pass while carrier/move is active: {while_busy:?}"
    );
    // Answer any `give_back` resize if emitted (none expected while `reach == PAGE`, or handle).
    for (id, req) in while_busy {
        if let Request::SetTarget { arena: 0, .. } = req {
            push_completion(&mut pool, id, Completion::Resized { bytes: 2 * PAGE });
        }
    }

    // Complete carrier #1: move #2 is now mapped and carrier #2 launches (`in_flight == 1`);
    // drain must STILL wait for carrier #2 before entering the final `shrinking` pass!
    sched.apply(Message::Output(
        carrier,
        Ok(BatchOutput {
            calls: Vec::new(),
            timing: TimingCounters::default(),
            forward_stats: None,
        }),
    ));
    sched.step();
    let between_carriers = drain_requests(&mut pool);
    for (id, req) in between_carriers {
        if let Request::SetTarget { arena: 0, .. } = req {
            push_completion(&mut pool, id, Completion::Resized { bytes: 2 * PAGE });
        }
    }
    assert!(
        sched.control.is_draining() && sched.control.drain_shrinking().is_none(),
        "drain must still wait for second queued move's carrier batch"
    );
    let carrier2 = submitted
        .lock()
        .unwrap()
        .pop()
        .expect("second move carrier submitted once first finished");

    // Complete carrier #2: zero batches/moves remain, so `respond_to_drain` enters final
    // `shrinking` and immediately submits `Request::SetTarget { arena: 0, bytes: 0 }`.
    sched.apply(Message::Output(
        carrier2,
        Ok(BatchOutput {
            calls: Vec::new(),
            timing: TimingCounters::default(),
            forward_stats: None,
        }),
    ));
    sched.step();
    let after_carrier2 = drain_requests(&mut pool);
    let resize_id = after_carrier2
        .iter()
        .find_map(|(id, req)| match req {
            Request::SetTarget { arena: 0, bytes: 0 } => Some(*id),
            _ => None,
        })
        .expect("completing final move carrier immediately triggers final Resize(0)");
    assert!(sched.control.drain_shrinking().is_some());

    push_completion(&mut pool, resize_id, Completion::Resized { bytes: 0 });
    sched.step();
    assert_eq!(reply_rx.try_recv(), Ok(()));
}

/// Builds a minimal CPU [`Scheduler`] with a dual-arena KV pair (`arena 0 = kv_rw`,
/// `arena 1 = kv_ro`) and returns `(scheduler, pool_end, outputs)`.
fn make_dual_scheduler(rw_units: u32, ro_units: u32) -> (Scheduler, QueuePair, Receiver<Output>) {
    let (sched, pool, out_rx, _) = make_dual_scheduler_stamped(rw_units, ro_units);
    (sched, pool, out_rx)
}

/// Leaves the writable half `0` of the dual pair unable to give the read-only half `1` a
/// segment, as when running requests pin its tail: an expansion of `1` is emitted and the
/// update thread cancels it with the donor pinned. The read-only half then recycles its own
/// cached blocks.
fn pin_writable_donor(sched: &mut Scheduler, outputs: &Receiver<Output>) {
    while outputs.try_recv().is_ok() {}
    if !sched.expand_arena(1, PAGE) {
        return;
    }
    let flight_id = loop {
        match outputs.try_recv() {
            Ok(Output::ExpandArena {
                target: 1,
                donor: 0,
                flight_id,
                ..
            }) => break flight_id,
            Ok(_) => {}
            Err(error) => panic!("expected Output::ExpandArena(1, 0): {error:?}"),
        }
    };
    sched.apply(Message::CancelExpand {
        target: 1,
        flight_id,
        free_units: None,
        donor_pinned: true,
    });
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    sched.step();
    sched.control.take(hlse_core::serving::ControlInput::Resume);
}

/// The read-only half takes no segment of the writable half while a running request there waits
/// for room, and takes the writable half's surplus once that request placed its pages: a segment
/// shifted back to the writable half for a request that fell short stays there until the request
/// holds it, so the two shifts never chase each other.
#[test]
fn read_only_half_takes_no_writable_segment_while_a_running_request_waits_for_room() {
    let (mut sched, mut pool, outputs) = make_dual_scheduler(665, 6170);
    finish_initial_listing(&mut sched, &mut pool, Vec::new());
    assert_eq!(sched.arenas.expand.free_units(0), Some(0));
    while outputs.try_recv().is_ok() {}

    // A request running on group 0 whose last step found no room for a page of the writable
    // half (`Control::lacked`).
    let waiting = hlse_core::fault::RequestId(7);
    sched.requests.homes.insert(waiting, 0);
    let mut lacked = serving::Places::default();
    lacked.add((0, PAGE, PAGE), 1);
    sched
        .control
        .take(hlse_core::serving::ControlInput::SetLacked {
            request: waiting,
            places: lacked.to_page_places(),
        });

    assert_eq!(
        sched.grow_immutable(1, PAGE, 0),
        arenas::ImmutableGrowth::Evict,
        "the read-only half evicts its cached blocks while a running request waits for the \
         writable half's room"
    );
    assert!(
        !std::iter::from_fn(|| outputs.try_recv().ok())
            .any(|out| matches!(out, Output::ExpandArena { target: 1, .. })),
        "no segment of the writable half is shifted to the read-only half"
    );

    // The request placed its pages.
    sched
        .control
        .take(hlse_core::serving::ControlInput::ClearLacked { request: waiting });
    assert_eq!(
        sched.grow_immutable(1, PAGE, 0),
        arenas::ImmutableGrowth::Expanding,
        "the read-only half takes the writable half's surplus once no request waits for room"
    );
    assert!(
        std::iter::from_fn(|| outputs.try_recv().ok()).any(|out| matches!(
            out,
            Output::ExpandArena {
                target: 1,
                donor: 0,
                ..
            }
        )),
        "the writable half gives the read-only half a segment"
    );
}

/// Regression for cross-epoch `kv_ro` prefix preservation during `ro_sessions > 1` handover:
/// while `RwToRo` is temporarily suppressed by `SharedSession` and `kv_rw` still retains surplus
/// segments above `rw_high`, `grow_immutable` returns `Deferred` (so `refill_immutable` and
/// `relieve_immutable_publish` keep newly committed blocks parked in `kv_rw` instead of evicting
/// shared `kv_ro` prefix blocks). Once the peer session closes (`RegionSessions(ro, 1)`),
/// `apply_region_sessions` immediately fires `Output::ExpandArena(ro, rw)` to flush parked blocks.
#[test]
fn shared_ro_defers_lru_eviction_while_rw_has_surplus_and_expands_on_session_close() {
    // 12-segment dual pool: `rw = 7` segments, `ro = 5` segments (`free == 0`).
    let (mut sched, mut pool, outputs) = make_dual_scheduler(7, 5);
    finish_initial_listing(&mut sched, &mut pool, Vec::new());
    while outputs.try_recv().is_ok() {}

    // Coexisting epoch opens on shared `kv_ro` (`ro_sessions = 2`, `rw_sessions = 1`).
    sched.apply(Message::RegionSessions(0, 1, 1));
    sched.apply(Message::RegionSessions(1, 2, 1));

    // With `kv_rw` almost empty (`rw_mapped = 7 >= rw_high`), `grow_immutable` must defer
    // eviction rather than returning `Evict` or emitting a forbidden `SharedSession` shift.
    assert_eq!(
        sched.grow_immutable(1, PAGE, 0),
        arenas::ImmutableGrowth::Deferred,
        "shared kv_ro with surplus kv_rw must defer LRU eviction during epoch handover"
    );
    assert!(
        !std::iter::from_fn(|| outputs.try_recv().ok())
            .any(|out| matches!(out, Output::ExpandArena { target: 1, .. })),
        "SharedSession must not emit cross-frontier ExpandArena"
    );

    // Predecessor closes (`ro_sessions: 2 -> 1`): scheduler immediately emits `ExpandArena(1, 0)`
    // so blocks parked in `kv_rw` flush into `kv_ro`.
    sched.apply(Message::RegionSessions(1, 1, 2));
    assert!(
        std::iter::from_fn(|| outputs.try_recv().ok()).any(|out| matches!(
            out,
            Output::ExpandArena {
                target: 1,
                donor: 0,
                ..
            }
        )),
        "closing peer session must immediately unlock deferred RwToRo expansion"
    );
}

struct DualSchedulerFixture {
    sched: Scheduler,
    pool: QueuePair,
    outputs: Receiver<Output>,
    stamped: Arc<Mutex<Vec<Request>>>,
    mapped: SharedCompletions,
    submitted: SharedBatches,
}

/// Variant of [`make_dual_scheduler`] that also returns the executor's stamped-request queue
/// so tests can flush worker-stamped pool requests (`Commit`, `Release`, `Detach`).
fn make_dual_scheduler_stamped(
    rw_units: u32,
    ro_units: u32,
) -> (
    Scheduler,
    QueuePair,
    Receiver<Output>,
    Arc<Mutex<Vec<Request>>>,
) {
    let fixture = make_dual_scheduler_full(rw_units, ro_units);
    (
        fixture.sched,
        fixture.pool,
        fixture.outputs,
        fixture.stamped,
    )
}

/// Full variant of [`make_dual_scheduler`] also exposing the executor's mapped completions and
/// submitted batches for move-dispatch and carrier-batch assertions.
fn make_dual_scheduler_full(rw_units: u32, ro_units: u32) -> DualSchedulerFixture {
    let mut pool = QueuePair::create(1 << 20, 1).unwrap();
    let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
    let mut scratch = Vec::new();
    while pool.next_request(&mut scratch).unwrap() {}
    let group_id = GroupId(0);
    let layout = Open {
        oldest: runtime::VERSIONS.oldest(),
        newest: Some(runtime::VERSIONS.newest()),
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
                units: rw_units,
                limit: 8192,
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
                units: ro_units,
                limit: 8192,
                segments: Vec::new(),
                memory: String::new(),
            },
            Region {
                name: "slots 1".to_owned(),
                tier: Medium::Device,
                space: "slots 1".to_owned(),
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
        regions: vec![(0, rw_units), (1, ro_units), (2, 4)],
        segments: vec![
            Segments::default(),
            Segments::default(),
            Segments::default(),
        ],
        limits: vec![8192, 8192, 4],
        registers: vec![Registers { completed: vec![0] }],
        session: 1,
        version: Some(runtime::VERSIONS.newest()),
        transports: Vec::new(),
    };

    let mut cap = capacity();
    cap.functions.insert("prefill".to_owned(), 16);
    cap.buckets = CapturedShapes::from(vec![Shape {
        function: Cow::Borrowed("prefill"),
        mode: StepMode::default(),
        rows: 16,
        tokens: 64,
        extent: BatchExtent::None,
    }]);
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
    let executor = RecordingExecutor::default();
    let stamped = Arc::clone(&executor.stamped);
    let mapped = Arc::clone(&executor.mapped);
    let submitted = Arc::clone(&executor.submitted);
    let scheduler = Scheduler::new(
        SchedulerConfig::default(),
        GenerationLimits::default(),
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
    .expect("dual-arena scheduler builds on CPU");
    DualSchedulerFixture {
        sched: scheduler,
        pool,
        outputs: out_rx,
        stamped,
        mapped,
        submitted,
    }
}

fn flush_stamped(sched: &mut Scheduler, stamped: &Arc<Mutex<Vec<Request>>>) {
    let reqs: Vec<Request> = std::mem::take(&mut *stamped.lock().unwrap());
    if !reqs.is_empty() {
        sched.apply(Message::Submit(reqs));
        sched.step();
    }
}

/// When `DualExpandPolicy` holds phantom `free_units` (e.g., from a
/// peer-capped `kv_ro` extent) while `ro_sessions == 2`, `expand_arena`'s deferral path must
/// settle via `PoolFree` + `CancelExpand` so:
///   1. Zero `Request::Lease` or `Request::SetTarget` is submitted to the buffer pool;
///   2. Phantom `free_units` is zeroed to match the buffer pool's reached extents;
///   3. `in_flight` clears and subsequent expansion requests are refused by `SharedSession`
///      instead of spinning `Output::ExpandArena`.
#[test]
fn cancel_expand_clears_phantom_free_units_and_stops_shared_session_spin_without_lease() {
    let (mut sched, mut pool, out_rx) = make_dual_scheduler(665, 6170);
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    // Seed phantom `pool_units = 7194` (359 units above `rw_mapped + ro_mapped = 6835`) while
    // `ro_sessions == 2`, reproducing a stale `from_free == true` view under `SharedSession`.
    sched.apply(Message::RegionSessions(0, 1, 1));
    sched.apply(Message::RegionSessions(1, 2, 1));
    sched.apply(Message::PoolCapacity(0, 7194, 1));
    assert_eq!(sched.arenas.expand.free_units(0), Some(359));
    assert!(
        sched.expand_arena(1, PAGE),
        "phantom free_units triggers one ExpandArena before operations thread observes free=0"
    );
    let flight_id = match out_rx.try_recv() {
        Ok(Output::ExpandArena {
            target: 1,
            donor: 0,
            flight_id,
            ..
        }) => flight_id,
        other => panic!("expected Output::ExpandArena(1, 0), got {other:?}"),
    };
    assert!(sched.arenas.expand.is_expanding(1));

    // Operations thread discovers `free_segs == 0 && ro_sessions == 2` and settles locally.
    sched.apply(Message::RegionSessions(0, 1, 2));
    sched.apply(Message::RegionSessions(1, 2, 2));
    sched.apply(Message::PoolFree(0, 0, 2));
    sched.apply(Message::CancelExpand {
        target: 1,
        flight_id,
        free_units: Some((0, 2)),
        donor_pinned: false,
    });
    sched.step();

    let emitted_reqs = drain_requests(&mut pool);
    assert!(
        emitted_reqs
            .iter()
            .all(|(_, req)| !matches!(req, Request::Lease { .. } | Request::SetTarget { .. })),
        "deferred expand settlement must never submit Request::Lease or Request::SetTarget: \
         {emitted_reqs:?}"
    );
    assert_eq!(
        sched.arenas.expand.pool_units(0),
        Some(665 + 6170),
        "phantom free_units must be collapsed to authoritative mapped_sum + 0"
    );
    assert_eq!(sched.arenas.expand.free_units(0), Some(0));
    assert!(!sched.arenas.expand.is_expanding(1));
    assert!(
        !sched.expand_arena(1, PAGE),
        "once phantom free_units == 0 and ro_sessions == 2, DualExpandPolicy must refuse via \
         SharedSession without spinning ExpandArena"
    );
    assert!(out_rx.try_recv().is_err());
}

/// `NoPinnedDonorSpin` on local `CancelExpand { donor_pinned: true }`: marks
/// the donor pinned without issuing a no-op `Request::Lease`/`Request::SetTarget`, then unlocks
/// cleanly once `DonorFreed` arrives.
#[test]
fn cancel_expand_with_donor_pinned_marks_donor_pinned_without_lease() {
    let (mut sched, mut pool, out_rx) = make_dual_scheduler(665, 6170);
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    assert_eq!(sched.arenas.expand.free_units(0), Some(0));
    assert!(sched.expand_arena(0, PAGE));
    let flight_id = match out_rx.try_recv() {
        Ok(Output::ExpandArena {
            target: 0,
            donor: 1,
            flight_id,
            ..
        }) => flight_id,
        other => panic!("expected Output::ExpandArena(0, 1), got {other:?}"),
    };

    sched.apply(Message::CancelExpand {
        target: 0,
        flight_id,
        free_units: Some((0, 1)),
        donor_pinned: true,
    });
    sched.step();

    let emitted_reqs = drain_requests(&mut pool);
    assert!(
        emitted_reqs
            .iter()
            .all(|(_, req)| !matches!(req, Request::Lease { .. } | Request::SetTarget { .. })),
        "pinned-donor local settlement must not submit Request::Lease or Request::SetTarget: \
         {emitted_reqs:?}"
    );
    assert!(!sched.arenas.expand.is_expanding(0));
    assert!(
        !sched.expand_arena(0, PAGE),
        "donor_pinned must suppress immediate re-expansion"
    );

    sched.expand_donor_freed(1);
    assert!(
        sched.expand_arena(0, PAGE),
        "DonorFreed on donor arena must unlock subsequent expansion"
    );
}

/// Regression for Topo `W1 (TP4 -> TEP4)` 17.4s `arena=3 shortage` cliff during 30s `trial`:
/// while `ro_sessions == 2` (shared `kv_ro`) and `free_units == 0`:
///   1. `kv_ro` expansion (`target = 1`) remains strictly refused by `SharedSession`;
///   2. Epoch-private `kv_rw` (`target = 0`, `rw_sessions == 1`) with unallocated numbering below
///      its ceiling emits one non-spinning `Output::ExpandArena` (handled as epoch-private
///      `create_segments` without touching shared `kv_ro`);
///   3. In-flight and quota-exhausted (`CancelExpand`) guards prevent spinning;
///   4. Deterministic capacity/session events (`PoolCapacity` / `RegionSessions(1, 1)`) clear
///      exhaustion and unlock subsequent expansion.
#[test]
fn shared_ro_allows_non_spinning_mutable_quota_grow_and_clears_on_session_drop() {
    let (mut sched, mut pool, out_rx) = make_dual_scheduler(665, 6170);
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    // `make_dual_scheduler` opens with `limit = 8192` (> `665 + 6170 = 6835`), so unallocated
    // numbering headroom exists for epoch-private `kv_rw` creation during `trial`.
    sched.apply(Message::RegionSessions(0, 1, 1));
    sched.apply(Message::RegionSessions(1, 2, 1));
    assert_eq!(sched.arenas.expand.free_units(0), Some(0));

    // 1. Shared `kv_ro` expansion remains strictly forbidden (`SharedSession`).
    assert!(
        !sched.expand_arena(1, PAGE),
        "kv_ro must never expand while ro_sessions == 2 and free_units == 0"
    );
    assert!(out_rx.try_recv().is_err());

    // Admit a lent import into `Serving` before launching expansion (once expansion starts,
    // `below_reach(0)` holds back new admissions), then park it in `shortage_wait` so we can
    // assert that `CancelExpand` on an in-flight private `kv_rw` grow calls `wake_short_imports()`.
    sched
        .handoff
        .transports
        .push(storage::runtime::TransportCode(1));
    sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
    sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
    let parked_id = proto::request::RequestId(42);
    let parked_req = proto::request::GenerationRequest {
        request_id: parked_id,
        trace: 0,
        prompt_token_ids: vec![1; 32],
        multimodal_inputs: proto::request::MultimodalInputs::default(),
        sampling: proto::request::SamplingParams::default(),
        max_und_tokens: 8,
        priority: 0,
        cache: proto::request::CachePolicy::default(),
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: Some(proto::request::Lend {
            endpoint: None,
            session: 2,
            owner: 99,
            tokens: 32,
            root: None,
        }),
        extras: Default::default(),
    };
    sched.apply(Message::AddRequest(
        proto::request::Request::Generation(Box::new(parked_req)),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    sched.step();
    for (id, req) in drain_requests(&mut pool) {
        if matches!(req, Request::Attach { .. }) {
            push_completion(&mut pool, id, Completion::Attached { slot: 0 });
        }
    }
    sched.step();
    sched.take(hlse_core::serving::Input::DeferShortage { request: parked_id });
    assert!(sched.serving.is_shortage_waiting(parked_id));
    while out_rx.try_recv().is_ok() {}

    // 2. Epoch-private `kv_rw` emits ONE quota-backed `ExpandArena` while `ro_sessions == 2`.
    assert!(!sched.below_reach(0));
    assert!(sched.can_grow_mutable_under_shared_ro(0).unwrap());
    assert!(
        sched.expand_arena(0, PAGE),
        "epoch-private kv_rw with unallocated numbering must emit one ExpandArena under shared kv_ro"
    );
    let quota_flight_id = match out_rx.try_recv() {
        Ok(Output::ExpandArena {
            target: 0,
            donor: 1,
            units,
            flight_id,
        }) if units > 0 => flight_id,
        other => panic!("expected Output::ExpandArena(0, 1), got {other:?}"),
    };
    // Combined `is_expanding` + `below_reach` must reflect the in-flight private `kv_rw` grow so
    // the scheduler does not preempt running requests on the same tick it launched expansion.
    assert!(
        sched.arenas.is_expanding(0),
        "in-flight private kv_rw grow must register in ArenaState::is_expanding"
    );
    assert!(
        sched.below_reach(0),
        "below_reach must stay true while epoch-private kv_rw expansion is in flight"
    );

    // 3. In-flight guard blocks duplicate emission while the first grow is running.
    assert!(
        !sched.expand_arena(0, PAGE),
        "in-flight mutable quota grow must not spin duplicate ExpandArena"
    );
    assert!(out_rx.try_recv().is_err());

    // Quota exhaustion settles via `CancelExpand`, clears `is_expanding` / `below_reach`, wakes
    // shortage-parked entries, and suppresses spinning until a deterministic capacity/session
    // event arrives.
    sched.apply(Message::CancelExpand {
        target: 0,
        flight_id: quota_flight_id,
        free_units: Some((0, 1)),
        donor_pinned: false,
    });
    assert!(!sched.arenas.is_expanding(0));
    assert!(!sched.below_reach(0));
    assert!(
        !sched.serving.is_shortage_waiting(parked_id),
        "CancelExpand settling an in-flight private kv_rw grow must call wake_short_imports()"
    );
    sched.step();
    assert!(
        !sched.expand_arena(0, PAGE),
        "quota-exhausted mutable grow must not spin while ro_sessions == 2"
    );
    assert!(out_rx.try_recv().is_err());

    // 4. Unchanged `PoolCapacity`, `DonorFreed`, and redundant `RegionSessions(0, 1)` while
    // `ro_sessions == 2` must NOT clear exhaustion (preventing 1500/s spin).
    sched.apply(Message::PoolCapacity(0, 665 + 6170, 2));
    sched.apply(Message::RegionSessions(0, 1, 2));
    sched.expand_donor_freed(0);
    sched.expand_donor_freed(1);
    assert!(
        !sched.expand_arena(0, PAGE),
        "unchanged PoolCapacity, DonorFreed, and redundant rw RegionSessions must not clear \
         mutable quota-grow exhaustion"
    );
    assert!(out_rx.try_recv().is_err());

    // 5. Real capacity increase (`PoolCapacity` growing above current pool) clears exhaustion and
    // unlocks growth.
    sched.apply(Message::PoolCapacity(0, 665 + 6170 + 1, 3));
    assert!(
        sched.expand_arena(0, PAGE),
        "real PoolCapacity growth must clear mutable quota-grow exhaustion"
    );
    assert!(matches!(
        out_rx.try_recv(),
        Ok(Output::ExpandArena {
            target: 0,
            donor: 1,
            ..
        })
    ));
}

/// Regression for `#716`: when `Request::SetTarget` (e.g., during `Promote` -> `ask_resizes`)
/// is refused with `Completion::Refused { cause: Cause::Class }` due to transient lease
/// contention on a shared region, the scheduler must re-acquire the lease (`Request::Lease` +
/// `Request::SetTarget`) and deliver the resize reply once the retry succeeds.
#[test]
fn resize_refused_with_cause_class_reacquires_lease_and_delivers_reply() {
    let (mut sched, mut pool, _, _) = make_scheduler();
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Resize(0, 3, reply_tx));
    sched.step();

    let first_batch = drain_requests(&mut pool);
    let lease_id = first_batch
        .iter()
        .find_map(|(id, req)| matches!(req, Request::Lease { arena: 0 }).then_some(*id))
        .expect("initial Message::Resize submits Request::Lease");
    let resize_id = first_batch
        .iter()
        .find_map(|(id, req)| {
            matches!(req, Request::SetTarget { arena: 0, bytes } if *bytes == 3 * PAGE)
                .then_some(*id)
        })
        .expect("initial Message::Resize submits Request::SetTarget");

    // Simulate a peer epoch stealing the shared arena's lease between `Lease` and `Resize`.
    push_completion(&mut pool, lease_id, Completion::Done);
    push_completion(
        &mut pool,
        resize_id,
        Completion::Refused {
            cause: runtime::Cause::Class,
        },
    );
    sched.step();

    assert!(
        reply_rx.try_recv().is_err(),
        "first Cause::Class refusal retries rather than settling prematurely"
    );
    assert!(
        sched.resizing(0),
        "pending resize stays tracked while retry is in flight"
    );

    let retry_batch = drain_requests(&mut pool);
    let retry_lease = retry_batch
        .iter()
        .find_map(|(id, req)| matches!(req, Request::Lease { arena: 0 }).then_some(*id))
        .expect("Cause::Class refusal must re-submit Request::Lease");
    let retry_resize = retry_batch
        .iter()
        .find_map(|(id, req)| {
            matches!(req, Request::SetTarget { arena: 0, bytes } if *bytes == 3 * PAGE)
                .then_some(*id)
        })
        .expect("Cause::Class refusal must re-submit Request::SetTarget");

    push_completion(&mut pool, retry_lease, Completion::Done);
    push_completion(
        &mut pool,
        retry_resize,
        Completion::Resized { bytes: 3 * PAGE },
    );
    sched.step();

    assert_eq!(
        reply_rx.try_recv(),
        Ok(3),
        "retried SetTarget must deliver the reached units to the pending resize reply"
    );
    assert!(!sched.resizing(0));
    assert_eq!(sched.allocator.bytes(0), 3 * PAGE);
}

/// Regression for `#716`: if `Request::SetTarget` is refused on `Cause::Class`, the scheduler
/// re-acquires the class lease once (`lease_retried`), and if refused again or with a non-`Class`
/// cause (such as `Cause::Size`), pops `self.resizing` and replies with current arena units so
/// callers can never hang on `replied.recv()`.
#[test]
fn resize_refused_settles_reply_and_clears_resizing_when_retries_exhausted_or_non_class() {
    let (mut sched, mut pool, _, _) = make_scheduler();
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    // (a) Single automatic lease re-acquire on persistent `Cause::Class`, then settle cleanly.
    let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Resize(0, 3, reply_tx));
    sched.step();
    for attempt in 0..=1u8 {
        let batch = drain_requests(&mut pool);
        let lease_id = batch
            .iter()
            .find_map(|(id, req)| matches!(req, Request::Lease { arena: 0 }).then_some(*id))
            .expect("attempt submits Request::Lease");
        let resize_id = batch
            .iter()
            .find_map(|(id, req)| {
                matches!(req, Request::SetTarget { arena: 0, bytes } if *bytes == 3 * PAGE)
                    .then_some(*id)
            })
            .expect("attempt submits Request::SetTarget");
        push_completion(&mut pool, lease_id, Completion::Done);
        push_completion(
            &mut pool,
            resize_id,
            Completion::Refused {
                cause: runtime::Cause::Class,
            },
        );
        sched.step();
        if attempt == 0 {
            assert!(reply_rx.try_recv().is_err());
            assert!(sched.resizing(0));
        }
    }
    assert!(
        drain_requests(&mut pool).is_empty(),
        "no further retry submitted once single lease retry is exhausted"
    );
    assert!(!sched.resizing(0));
    assert_eq!(
        reply_rx.try_recv(),
        Ok(2),
        "exhausted retry must settle reply with current arena units"
    );

    // (b) Non-`Class` refusal (`Cause::Size`) settles immediately without retrying.
    let (reply_tx2, reply_rx2) = crossbeam_channel::bounded(1);
    sched.apply(Message::Resize(0, 3, reply_tx2));
    sched.step();
    let batch = drain_requests(&mut pool);
    let lease_id = batch
        .iter()
        .find_map(|(id, req)| matches!(req, Request::Lease { arena: 0 }).then_some(*id))
        .expect("Resize submits Request::Lease");
    let resize_id = batch
        .iter()
        .find_map(|(id, req)| matches!(req, Request::SetTarget { arena: 0, .. }).then_some(*id))
        .expect("Resize submits Request::SetTarget");
    push_completion(&mut pool, lease_id, Completion::Done);
    push_completion(
        &mut pool,
        resize_id,
        Completion::Refused {
            cause: runtime::Cause::Size,
        },
    );
    sched.step();
    assert!(
        drain_requests(&mut pool).is_empty(),
        "non-Class refusal must not retry Lease+SetTarget"
    );
    assert!(!sched.resizing(0));
    assert_eq!(
        reply_rx2.try_recv(),
        Ok(2),
        "non-Class refusal must settle reply immediately"
    );
}

/// Regression test for `#746` Stage 5 (Bug X-2): when a same-layout successor maps only a
/// prefix of shared `kv_ro` (`opened.segments[kv_ro] == 2` while `opened.regions[kv_ro] == 4`),
/// the scheduler must:
/// 1. detect `class_exceeds_mapped(0) == true` immediately and cap allocator placement quota
///    at `2 * PAGE`,
/// 2. install `hold_shrink(kv_ro, 2 * PAGE)` when `Promote`'s `Resize(kv_ro, 2)` stops short
///    at `4 * PAGE` (rather than `kept = asked.max(given) == 4 * PAGE`),
/// 3. skip `Request::Take` in `adopt_in_place` so lent requests fall back to TransferServer
///    `Import` instead of adopting unmapped blocks past `2 * PAGE`, and
/// 4. clear `class_exceeds_mapped(0)` once `kv_ro` shrinks down to `2 * PAGE`.
#[test]
fn partial_mapped_shared_kv_holds_shrink_and_skips_take_until_shrunk() {
    let mut pool = QueuePair::create(1 << 20, 1).unwrap();
    let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
    let mut scratch = Vec::new();
    while pool.next_request(&mut scratch).unwrap() {}
    let group_id = GroupId(0);
    let layout = Open {
        oldest: runtime::VERSIONS.oldest(),
        newest: Some(runtime::VERSIONS.newest()),
        epoch: 4,
        trial: false,
        regions: vec![
            Region {
                name: "kv-rw".to_owned(),
                tier: Medium::Device,
                space: "kv-rw".to_owned(),
                unit_bytes: PAGE,
                part_bytes: PAGE,
                reserved: 0,
                units: 2,
                limit: 8,
                segments: Vec::new(),
                memory: String::new(),
            },
            Region {
                name: "kv-ro".to_owned(),
                tier: Medium::Device,
                space: "kv-ro".to_owned(),
                unit_bytes: PAGE,
                part_bytes: PAGE,
                reserved: 0,
                units: 2,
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
                reserved: 1,
                units: 4,
                limit: 5,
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
                context: Some(runtime::Context::Appended { positions: 16 }),
                pages: vec![(PAGE, 256)],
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
        groups: vec![runtime::Group {
            id: group_id,
            memory: "m".to_owned(),
            slots: 2,
            regions: vec![vec![0, 1], Vec::new()],
            receives: Vec::new(),
            parts: Vec::new(),
        }],
        schedulers: vec![vec![group_id]],
    };
    // Predecessor holds 4 segments (`4 * PAGE`) in shared `kv_ro`, while `sync_mapped_tables`
    // trimmed this successor's `opened.segments[1]` to the 2 segments its ranks mapped.
    let opened = Opened {
        version: Some(runtime::VERSIONS.newest()),
        session: 4,
        regions: vec![(0, 2), (1, 4), (2, 4)],
        segments: vec![
            Vec::new(),
            vec![
                (
                    storage::Segment {
                        epoch: 1,
                        ordinal: 0,
                    },
                    0,
                    1,
                ),
                (
                    storage::Segment {
                        epoch: 1,
                        ordinal: 1,
                    },
                    1,
                    1,
                ),
            ],
            Vec::new(),
        ],
        limits: vec![8, 8, 5],
        registers: vec![Registers { completed: vec![0] }],
        transports: Vec::new(),
    };
    let mut cap = capacity();
    cap.functions.insert("prefill".to_owned(), 2);
    cap.buckets = CapturedShapes::from(vec![Shape {
        function: Cow::Borrowed("prefill"),
        mode: StepMode::default(),
        rows: 2,
        tokens: 64,
        extent: BatchExtent::None,
    }]);
    let (out_tx, _out_rx) = crossbeam_channel::unbounded();
    let config = WorkerGroupConfig::data_parallel(
        &["localhost".to_owned()],
        proto::config::DeviceKind::Cpu,
        1,
        1,
        2,
        BTreeMap::new(),
    )
    .remove(0);
    let mut sched = Scheduler::new(
        SchedulerConfig::default(),
        GenerationLimits {
            features: proto::request::GenerationFeatures::UNDERSTANDING,
            ..GenerationLimits::default()
        },
        &layout,
        &opened,
        0,
        engine,
        vec![(config, cap)],
        built_in(),
        Box::new(RecordingExecutor::default()),
        out_tx,
        Arc::new(Generations::new(1, 1)),
        tuned(),
    )
    .unwrap();
    let clock = Clock::driven();
    sched.set_clock(clock.clone());

    // Complete the initial startup catalogue `Request::List` so the queue pair has zero
    // outstanding ring reservation.
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    // 1. Immediately detects `allocator.bytes(1) == 4*PAGE > mapped_limit == 2*PAGE` and
    //    caps allocator placement quota at `2*PAGE`.
    assert!(sched.class_exceeds_mapped(0));
    assert_eq!(sched.allocator.bytes(1), 4 * PAGE);
    assert_eq!(sched.allocator.usage(1).1, 2 * PAGE);

    // 2. Promote sends `Resize(1, 2)` which stops short at `4*PAGE` because predecessor's
    //    lent owners still pin blocks in `[2..4)`: `hold_shrink(1, 2*PAGE)` MUST install!
    let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Resize(1, 2, reply_tx));
    sched.step();
    let batch = drain_requests(&mut pool);
    let lease_id = batch
        .iter()
        .find_map(|(id, req)| matches!(req, Request::Lease { arena: 1 }).then_some(*id))
        .expect("Resize submits Lease");
    let resize_id = batch
        .iter()
        .find_map(|(id, req)| matches!(req, Request::SetTarget { arena: 1, .. }).then_some(*id))
        .expect("Resize submits Resize");
    push_completion(&mut pool, lease_id, Completion::Done);
    push_completion(
        &mut pool,
        resize_id,
        Completion::Resized { bytes: 4 * PAGE },
    );
    sched.step();
    assert_eq!(reply_rx.try_recv(), Ok(4));
    assert!(
        sched.arenas.bounds.iter().any(|b| b.arena == 1),
        "short Promote shrink past mapped_limit must install hold_shrink(1, 2*PAGE)"
    );
    assert!(sched.class_exceeds_mapped(0));

    // 3. While `class_exceeds_mapped(0)` is true, admitting a lent request must submit ZERO
    //    `Request::Take` (falling back to TransferServer `Import` instead of adopting blocks
    //    that may lie past `mapped_limit`).
    let _ = drain_requests(&mut pool);
    let lent = proto::request::GenerationRequest {
        request_id: proto::request::RequestId(7),
        trace: 0,
        prompt_token_ids: vec![1; 32],
        multimodal_inputs: proto::request::MultimodalInputs::default(),
        sampling: proto::request::SamplingParams::default(),
        max_und_tokens: 8,
        priority: 0,
        cache: proto::request::CachePolicy::default(),
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: Some(proto::request::Lend {
            endpoint: None,
            session: 2,
            owner: 99,
            tokens: 32,
            root: None,
        }),
        extras: Default::default(),
    };
    sched.apply(Message::AddRequest(
        proto::request::Request::Generation(Box::new(lent)),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    sched.step();
    let reqs = drain_requests(&mut pool);
    assert!(
        !reqs.iter().any(|(_, r)| matches!(r, Request::Take { .. })),
        "lent request must NOT submit Request::Take while kv_ro exceeds mapped_limit: {reqs:?}"
    );

    // 4. Shrinking past `mapped_limit` is strictly event-driven (no 50 ms wall-clock polling):
    //    advancing the clock alone emits zero `SetTarget` requests, while a peer session release
    //    (`Message::RegionSessions(1, 1)`) immediately re-submits `SetTarget(1, 2*PAGE)` and
    //    clears both `bounds` and `class_exceeds_mapped(0)` once `Resized(2*PAGE)` arrives.
    clock.advance(Duration::from_millis(60));
    sched.step();
    let timer_reqs = drain_requests(&mut pool);
    assert!(
        !timer_reqs
            .iter()
            .any(|(_, req)| matches!(req, Request::SetTarget { arena: 1, .. })),
        "hold_shrink must not poll on a wall-clock timer: {timer_reqs:?}"
    );
    sched.apply(Message::RegionSessions(1, 1, 1));
    sched.step();
    let retry_reqs = drain_requests(&mut pool);
    let retry_resize_id = retry_reqs
        .iter()
        .find_map(|(id, req)| {
            matches!(
                req,
                Request::SetTarget {
                    arena: 1,
                    bytes
                } if *bytes == 2 * PAGE
            )
            .then_some(*id)
        })
        .expect("peer session release must immediately re-submit SetTarget(1, 2*PAGE)");
    push_completion(
        &mut pool,
        retry_resize_id,
        Completion::Resized { bytes: 2 * PAGE },
    );
    sched.step();
    assert!(sched.arenas.bounds.is_empty());
    assert!(!sched.class_exceeds_mapped(0));
}

/// Behavioral test for the Minimal-Copy Dual-Arena Partition (`#897` Pillar 4A): when a
/// same-layout continuation's pre-copy holder already populated private `kv_rw` suffix block
/// `{2}`, admission still runs `Request::Take` for the missing shared `kv_ro` prefix `{0..2}`
/// (and dirty tail `{3}`), unions both sets, and submits `Request::Import` ONLY for `{3}`.
#[test]
fn same_layout_continuation_unions_precopy_holder_and_in_place_take_before_import() {
    resume_precopied_suffix(false);
}

#[test]
fn follow_shortage_preserves_an_already_delivered_suffix_for_the_continuation() {
    resume_precopied_suffix(true);
}

fn resume_precopied_suffix(shortage: bool) {
    let (mut sched, mut pool, outputs) = make_dual_scheduler(8, 8);
    sched
        .handoff
        .transports
        .push(storage::runtime::TransportCode(1));
    sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
    sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
    finish_initial_listing(&mut sched, &mut pool, Vec::new());
    let _ = drain_requests(&mut pool);

    // 1. Run pre-copy: the pool lists ONLY the private `kv_rw` suffix block `{2}` of
    //    predecessor owner `(session=2, owner=99)` (skipping shared `kv_ro` blocks `{0..2}`).
    let (precopy_tx, precopy_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Precopy(precopy_tx));
    sched.step();
    let reqs = drain_requests(&mut pool);
    let owners_id = reqs
        .iter()
        .find_map(|(id, r)| matches!(r, Request::Owners).then_some(*id))
        .expect("Precopy submits Request::Owners");
    let suffix_runs = vec![(2u32, OwnerId(99), 0u8, 2u32, 1u32)];
    push_completion(
        &mut pool,
        owners_id,
        Completion::Owners {
            runs: suffix_runs.clone(),
        },
    );
    sched.step();

    // Answer holder `Attach` and streaming pre-copy `Import { follow: true }` for block `{2}`.
    let reqs = drain_requests(&mut pool);
    let mut holder_owner = None;
    for (id, req) in reqs {
        match req {
            Request::Attach { owner, .. } => {
                holder_owner = Some(owner);
                push_completion(&mut pool, id, Completion::Attached { slot: 1 });
            }
            Request::Import {
                owner,
                tables,
                follow,
                ..
            } => {
                assert!(follow, "Precopy must use streaming follow: true");
                assert_eq!(tables, vec![(0, 2, u32::MAX - 2)]);
                holder_owner = Some(owner);
                push_completion(
                    &mut pool,
                    id,
                    Completion::Followed {
                        blocks: vec![(0, 2)],
                        pages: vec![Page {
                            arena: 0,
                            offset: 0,
                            bytes: PAGE,
                        }],
                        done: !shortage,
                    },
                );
                if shortage {
                    // Only the next batch failed. The previous page is still
                    // attached to the holder in the external buffer pool.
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
            _ => {}
        }
    }
    let holder_owner = holder_owner.expect("precopy attached holder owner");
    sched.step();

    // Streaming pre-copy completes once the holder caught up, before its confirming listing is
    // answered; the answer then frees the lane for the continuation's requests.
    assert_eq!(
        precopy_rx.try_recv(),
        Ok(vec![proto::request::wire::PrecopySource {
            session: 2,
            owner: 99
        }])
    );
    assert!(answer_confirming_listing(&mut pool, &suffix_runs).is_empty());
    sched.step();

    // 2. Admit the lent continuation covering 4 blocks (`64` prompt tokens, `56` lent tokens):
    //    whole blocks `{0..2}` live in shared `kv_ro`, whole block `{2}` is already in
    //    `holder_owner` from precopy, and partial block `{3}` (`56 % 16 = 8`) is the dirty tail.
    let lent = proto::request::GenerationRequest {
        request_id: proto::request::RequestId(7),
        trace: 0,
        prompt_token_ids: vec![1; 4 * 16],
        multimodal_inputs: proto::request::MultimodalInputs::default(),
        sampling: proto::request::SamplingParams::default(),
        max_und_tokens: 8,
        priority: 0,
        cache: proto::request::CachePolicy::default(),
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: Some(proto::request::Lend {
            endpoint: None,
            session: 2,
            owner: 99,
            tokens: 56,
            root: None,
        }),
        extras: Default::default(),
    };
    sched.apply(Message::AddRequest(
        proto::request::Request::Generation(Box::new(lent)),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    sched.step();

    // Expect `Request::Take` ONLY for the missing whole-block run `(0, 0, 2)` (NOT `{2}`).
    let reqs = drain_requests(&mut pool);
    let takes: Vec<(RequestId, OwnerId, u8, u32, u32)> = reqs
        .iter()
        .filter_map(|(id, r)| match *r {
            Request::Take {
                owner,
                class,
                at,
                count,
                ..
            } => Some((*id, owner, class, at, count)),
            _ => None,
        })
        .collect();
    assert_eq!(
        takes
            .iter()
            .map(|&(_, o, c, a, n)| (o, c, a, n))
            .collect::<Vec<_>>(),
        vec![(holder_owner, 0, 0, 2)],
        "Take must query only non-precopied whole blocks on the adopted holder owner; reqs={reqs:?} outputs={:?}",
        outputs.try_iter().collect::<Vec<_>>()
    );

    // Pool grants the 2 shared `kv_ro` blocks `{0..2}` in place.
    for (id, _, _, _, _) in takes {
        let blocks = (0..2)
            .map(|idx| {
                vec![Page {
                    arena: 1,
                    offset: idx * PAGE,
                    bytes: PAGE,
                }]
            })
            .collect();
        push_completion(&mut pool, id, Completion::Taken { blocks });
    }
    sched.step();

    // Final `Request::Import` must request ONLY the single dirty tail block `(0, 3, 1)`!
    let reqs = drain_requests(&mut pool);
    let imports: Vec<_> = reqs
        .into_iter()
        .filter_map(|(_, r)| match r {
            Request::Import { owner, tables, .. } => Some((owner, tables)),
            _ => None,
        })
        .collect();
    assert_eq!(
        imports,
        vec![(holder_owner, vec![(0, 3, 1)])],
        "Import must copy only the dirty tail after unioning precopy holder and in-place Take"
    );
}

/// A pre-copy holder whose follow has not read every listed position yet waits only for what
/// the predecessor's owner still holds: once every follow started, the scheduler lists the
/// running owners again, and a listed position the owner gave back meanwhile (a preempted
/// request gives back every position) is no longer waited for. A position the owner still
/// holds is waited for until the follow delivers it.
#[test]
fn precopy_waits_only_for_the_positions_the_predecessor_still_holds() {
    precopy_confirmed_by_second_listing(false);
}

#[test]
fn precopy_waits_for_a_listed_position_the_predecessor_still_holds() {
    precopy_confirmed_by_second_listing(true);
}

fn precopy_confirmed_by_second_listing(still_held: bool) {
    let (mut sched, mut pool, _outputs) = make_dual_scheduler(8, 8);
    sched
        .handoff
        .transports
        .push(storage::runtime::TransportCode(1));
    finish_initial_listing(&mut sched, &mut pool, Vec::new());
    let _ = drain_requests(&mut pool);

    // The first listing names positions {2, 3} of predecessor owner (session 2, owner 99).
    let (precopy_tx, precopy_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Precopy(precopy_tx));
    sched.step();
    let owners_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, r)| matches!(r, Request::Owners).then_some(id))
        .expect("pre-copy lists the running owners");
    push_completion(
        &mut pool,
        owners_id,
        Completion::Owners {
            runs: vec![(2u32, OwnerId(99), 0u8, 2u32, 2u32)],
        },
    );
    sched.step();

    // The follow delivers position 2 only and stays open.
    let followed = |position: u32, offset: u64| Completion::Followed {
        blocks: vec![(0, position)],
        pages: vec![Page {
            arena: 0,
            offset,
            bytes: PAGE,
        }],
        done: false,
    };
    let mut follow_id = None;
    for (id, req) in drain_requests(&mut pool) {
        match req {
            Request::Attach { .. } => {
                push_completion(&mut pool, id, Completion::Attached { slot: 1 });
            }
            Request::Import { follow, .. } => {
                assert!(follow, "pre-copy follows the owner");
                follow_id = Some(id);
                push_completion(&mut pool, id, followed(2, 0));
            }
            _ => {}
        }
    }
    let follow_id = follow_id.expect("pre-copy imports the owner's unseeded positions");
    sched.step();
    assert!(
        precopy_rx.try_recv().is_err(),
        "position 3 is listed and not delivered yet"
    );

    // Every follow started, so the owners are listed once more.
    let confirm_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, r)| matches!(r, Request::Owners).then_some(id))
        .expect("a holder still waits once every follow started: the owners are listed again");
    let runs = if still_held {
        vec![(2u32, OwnerId(99), 0u8, 2u32, 2u32)]
    } else {
        // The owner was preempted: it holds no position, so the pool lists no run of it.
        Vec::new()
    };
    push_completion(&mut pool, confirm_id, Completion::Owners { runs });
    sched.step();

    let source = vec![proto::request::wire::PrecopySource {
        session: 2,
        owner: 99,
    }];
    if !still_held {
        assert_eq!(
            precopy_rx.try_recv(),
            Ok(source),
            "a position the owner gave back is not waited for"
        );
        return;
    }
    assert!(
        precopy_rx.try_recv().is_err(),
        "position 3 is still held by the owner and not delivered"
    );

    // The follow delivers position 3: every position the owner still holds landed.
    push_completion(&mut pool, follow_id, followed(3, PAGE));
    sched.step();
    assert_eq!(precopy_rx.try_recv(), Ok(source));
}

/// Cross-layout post-switch `prefix_seed` preservation:
/// while a dual-arena immutable partner (`kv_ro`) maps zero bytes or carries outstanding
/// `Message::Growing` post-switch growth with `free_pool == 0`, neither proactive
/// `refill_immutable` nor reactive `relieve_immutable_publish` (triggered via `Upcall`) may
/// evict seeded appended KV blocks or overwritten recurrent snapshots from `Serving`. Once
/// `Message::Growing(ro, None)` clears growth with `bytes(ro) > 0`, steady-state LRU eviction
/// in `kv_ro` resumes normally.
#[test]
fn dual_immutable_zero_or_growing_preserves_seeded_blocks_until_growth_completes() {
    // Use slab-granularity (`2 MiB`) units/pages so the built-in `slab` allocator models
    // real whole-slab room on `kv-rw` and `kv-ro`.
    const SEG: u64 = 2 << 20;
    let mut pool = QueuePair::create(1 << 20, 1).unwrap();
    let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
    let mut scratch = Vec::new();
    while pool.next_request(&mut scratch).unwrap() {}
    let group_id = GroupId(0);
    let layout = Open {
        oldest: runtime::VERSIONS.oldest(),
        newest: Some(runtime::VERSIONS.newest()),
        epoch: 3,
        trial: false,
        regions: vec![
            Region {
                name: "kv-rw".to_owned(),
                tier: Medium::Device,
                space: "kv".to_owned(),
                unit_bytes: SEG,
                part_bytes: SEG,
                reserved: 0,
                units: 32,
                limit: 8192,
                segments: Vec::new(),
                memory: String::new(),
            },
            Region {
                name: "kv-ro".to_owned(),
                tier: Medium::Device,
                space: "kv".to_owned(),
                unit_bytes: SEG,
                part_bytes: SEG,
                reserved: 0,
                units: 0,
                limit: 8192,
                segments: Vec::new(),
                memory: String::new(),
            },
            Region {
                name: "slots 1".to_owned(),
                tier: Medium::Device,
                space: "slots 1".to_owned(),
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
                pages: vec![(SEG, 64)],
            },
            Class {
                units: 1,
                host: None,
                tensors: [1; 32],
                encoding: [1; 32],
                context: Some(Context::Overwritten),
                pages: vec![(SEG, 64)],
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
        trajectory: 2,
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
        regions: vec![(0, 32), (1, 0), (2, 4)],
        segments: vec![
            Segments::default(),
            Segments::default(),
            Segments::default(),
        ],
        limits: vec![8192, 8192, 4],
        registers: vec![Registers { completed: vec![0] }],
        session: 1,
        version: Some(runtime::VERSIONS.newest()),
        transports: Vec::new(),
    };

    let mut cap = capacity();
    cap.kv_cache = Some(proto::config::KvCacheConfig {
        block_size: std::num::NonZeroU32::new(16),
        host_tier: false,
        ..proto::config::KvCacheConfig::default()
    });
    cap.functions.insert("prefill".to_owned(), 16);
    cap.functions.insert("decode".to_owned(), 16);
    cap.buckets = CapturedShapes::from(vec![
        Shape::prefill(16, 64, StepMode::PREFILL_GREEDY),
        Shape::prefill(16, 64, StepMode::PREFILL_WRITE),
        Shape::prefill(16, 64, StepMode::PREFILL_OUTPUT),
        Shape::decode(16, true),
        Shape::decode(16, false),
    ]);
    cap.cache_groups = vec![
        (hlse_core::contexts::ContextDecl::append(), 16),
        (hlse_core::contexts::ContextDecl::overwrite(), 16),
    ];
    cap.seeds = vec![Key([0x11; 32]), Key([0x22; 32])];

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
        SchedulerConfig {
            max_running_requests: 16,
            ..Default::default()
        },
        GenerationLimits::default(),
        &layout,
        &opened,
        0,
        engine,
        vec![(group_cfg, cap)],
        built_in(),
        Box::new(RecordingExecutor::default()),
        out_tx,
        Arc::new(Generations::new(1, 1)),
        tuned(),
    )
    .expect("build dual-arena hybrid test scheduler");

    // Seed 2 appended KV blocks (class 0) + 1 overwritten recurrent-state snapshot (class 1) into
    // `Serving`.
    let kv0 = Key([0xa1; 32]);
    let kv1 = Key([0xa2; 32]);
    let gdn_snap = Key([0xb1; 32]);
    finish_initial_listing(
        &mut sched,
        &mut pool,
        vec![
            (kv1, 0, 16, 0, 1, 0),
            (kv0, 0, 16, 0, 1, 0),
            (gdn_snap, 1, 16, 0, 1, 0),
        ],
    );
    assert_eq!(sched.serving.contexts().shared_blocks(0).len(), 3);

    // (1) Before `Message::Growing` is even registered, `kv_ro` maps zero bytes (`ro == 0`):
    //     schedule a real writing batch (2 full blocks `[0, 32)`) so `refill_immutable` has exact
    //     scheduled publish demand (`2` blocks). Neither proactive `refill_immutable` nor reactive
    //     `Upcall` (`relieve_immutable_publish`) may evict the seeded blocks while `ro == 0`.
    let req = proto::request::GenerationRequest {
        request_id: proto::request::RequestId(1),
        trace: 0,
        prompt_token_ids: vec![7; 32],
        multimodal_inputs: proto::request::MultimodalInputs::default(),
        sampling: proto::request::SamplingParams::default(),
        max_und_tokens: 4,
        priority: 0,
        cache: proto::request::CachePolicy {
            read: false,
            write: true,
            ..Default::default()
        },
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: None,
        extras: Default::default(),
    };
    sched.apply(Message::AddRequest(
        proto::request::Request::Generation(Box::new(req)),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    sched.step();
    for (id, r) in drain_requests(&mut pool) {
        if matches!(r, Request::Attach { .. }) {
            push_completion(&mut pool, id, Completion::Attached { slot: 1 });
        }
    }
    sched.step();
    assert!(
        !sched.control.growing_is_empty(),
        "test request must have a scheduled Grow batch driving exact publish demand"
    );
    assert_eq!(sched.allocator.bytes(1), 0);
    let evicts_at_zero: Vec<_> = drain_requests(&mut pool)
        .into_iter()
        .filter(|(_, r)| matches!(r, Request::Evict { .. }))
        .collect();
    assert!(
        evicts_at_zero.is_empty(),
        "ro == 0 must never trigger self-eviction of seeded prefix cache: {evicts_at_zero:?}"
    );
    assert_eq!(
        sched.serving.contexts().shared_blocks(0).len(),
        3,
        "all 3 seeded blocks (KV + recurrent-state snapshot) must survive while ro == 0"
    );

    let ro_publish_demand = storage::runtime::Demand {
        owner: OwnerId(1),
        context: 0,
        position: 0,
        arena: 1,
        bytes: SEG,
        align: 64,
        optional: false,
        copy_of: None,
    };

    // Reactive `Upcall` with unplaced publish demand in `kv_ro == 0`: must not evict.
    push_completion(
        &mut pool,
        RequestId(0),
        Completion::Upcall {
            question: 1,
            migrate: false,
            arena: Some(1),
            demands: vec![ro_publish_demand],
            held: Some(Vec::new()),
        },
    );
    sched.step();
    let evicts_upcall_zero: Vec<_> = drain_requests(&mut pool)
        .into_iter()
        .filter(|(_, r)| matches!(r, Request::Evict { .. }))
        .collect();
    assert!(
        evicts_upcall_zero.is_empty(),
        "Upcall publish miss while ro == 0 must not evict seeded blocks: {evicts_upcall_zero:?}"
    );
    assert_eq!(sched.serving.contexts().shared_blocks(0).len(), 3);

    // (2) Partial post-switch growth arrives (`kv_ro` grows to 1 full segment, still below
    //     target with `Message::Growing(1, Some(16))` active): occupy that 1 segment and send
    //     an unplaced `Upcall` (reproducing `retry_unpublished` on first segment grant) ->
    //     neither `refill_immutable` nor `relieve_immutable_publish` may evict seeded blocks!
    sched.apply(Message::Growing(1, Some(16)));
    let (rx_tx, _rx_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Resize(1, 1, rx_tx));
    sched.step();
    for (id, r) in drain_requests(&mut pool) {
        if matches!(r, Request::SetTarget { arena: 1, .. }) {
            push_completion(&mut pool, id, Completion::Resized { bytes: SEG });
        }
    }
    sched.step();
    let _ = drain_requests(&mut pool);
    assert_eq!(sched.allocator.bytes(1), SEG);

    push_completion(
        &mut pool,
        RequestId(0),
        Completion::Upcall {
            question: 2,
            migrate: false,
            arena: Some(1),
            demands: vec![ro_publish_demand],
            held: Some(vec![Page {
                arena: 1,
                offset: 0,
                bytes: SEG,
            }]),
        },
    );
    sched.step();
    assert_eq!(sched.allocator.usage(1), (SEG, SEG));
    let evicts_while_growing: Vec<_> = drain_requests(&mut pool)
        .into_iter()
        .filter(|(_, r)| matches!(r, Request::Evict { .. }))
        .collect();
    assert!(
        evicts_while_growing.is_empty(),
        "active Message::Growing on kv_ro must suppress self-eviction during retry_unpublished: {evicts_while_growing:?}"
    );
    assert_eq!(
        sched.serving.contexts().shared_blocks(0).len(),
        3,
        "all 3 seeded blocks (KV + recurrent-state snapshot) must survive partial post-switch kv_ro growth"
    );

    // (3) Post-switch growth completes (`Message::Growing(1, None)`) with `kv_ro` full: unified
    //     memory, so `kv_ro` takes a segment of `kv_rw`'s surplus (32 mapped segments, almost
    //     none held) and keeps its cached blocks.
    while out_rx.try_recv().is_ok() {}
    sched.apply(Message::Growing(1, None));
    sched.step();
    let shift_evicts: Vec<_> = drain_requests(&mut pool)
        .into_iter()
        .filter(|(_, r)| matches!(r, Request::Evict { .. }))
        .collect();
    assert!(
        shift_evicts.is_empty(),
        "kv_ro takes kv_rw's surplus before it evicts: {shift_evicts:?}"
    );
    assert!(
        out_rx.try_iter().any(|out| matches!(
            out,
            Output::ExpandArena {
                target: 1,
                donor: 0,
                ..
            }
        )),
        "a full kv_ro asks for a segment of kv_rw's surplus"
    );
    assert_eq!(sched.serving.contexts().shared_blocks(0).len(), 3);

    // (4) Once `kv_rw` cannot give the segment (its tail pinned), steady-state LRU eviction in
    //     the full `kv_ro` resumes.
    let flight_id = match sched.arenas.expand.active_flight(1) {
        Some(flight) => ExpandFlightId::Policy(flight.id),
        None => panic!("the kv_ro expansion is in flight"),
    };
    sched.apply(Message::CancelExpand {
        target: 1,
        flight_id,
        free_units: None,
        donor_pinned: true,
    });
    sched.step();
    let steady_evicts: Vec<_> = drain_requests(&mut pool)
        .into_iter()
        .filter(|(_, r)| matches!(r, Request::Evict { .. }))
        .collect();
    assert!(
        !steady_evicts.is_empty(),
        "once kv_rw cannot give a segment and kv_ro is full, steady-state LRU eviction must resume"
    );
    assert!(
        sched.serving.contexts().shared_blocks(0).len() < 3,
        "steady-state eviction must reclaim at least one seeded block once growth completes"
    );
}

/// Stale eviction retry cleanup: re-learning a previously
/// kept key via `Message::Relist` (`catalogued`) or re-committing it via
/// `Completion::Committed` / `Completion::Duplicate` must clear it from `pending_evicts`
/// and `kept`, preventing subsequent `Completion::Freed` from spamming `Request::Evict`
/// for an actively cached block.
#[test]
fn relearning_or_committing_clears_stale_eviction_retries() {
    let (mut sched, mut pool, _, _) = make_scheduler();
    let key_relist = Key([0x51; 32]);
    let key_commit = Key([0x52; 32]);
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    // Populate pending evictions with both keys.
    for key in [key_relist, key_commit] {
        sched.blocks.evicts.pending_evicts.push(key);
    }

    // (1) `Message::Relist` -> `catalogued()` learns `key_relist`: must purge `key_relist`
    //     from `pending_evicts`.
    sched.apply(Message::Relist);
    sched.step();
    let list_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, r)| matches!(r, Request::List).then_some(id))
        .expect("Relist submits Request::List");
    push_completion(
        &mut pool,
        list_id,
        Completion::Listing {
            keys: vec![(key_relist, 0, 16, 0, 1, 0)],
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);
    assert!(!sched.blocks.evicts.pending_evicts.contains(&key_relist));

    // (2) `Completion::Duplicate` for `Request::Commit { key: key_commit }`: must purge
    //     `key_commit` from `pending_evicts` as well.
    sched.blocks.evicts.pending_evicts.push(key_commit);
    sched.pair.submit_unstamped_commit(Request::Commit {
        owner: OwnerId(9),
        class: 0,
        at: 0,
        key: key_commit,
        tokens: 16,
        after: Vec::new(),
    });
    sched.pair.flush(sched.executor.as_ref());
    sched.pair.post().expect("post commit");
    let commit_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, r)| matches!(r, Request::Commit { .. }).then_some(id))
        .expect("submitted Request::Commit");
    push_completion(&mut pool, commit_id, Completion::Duplicate);
    sched.step();
    let _ = drain_requests(&mut pool);
    assert!(!sched.blocks.evicts.pending_evicts.contains(&key_commit));

    // (3) Subsequent `Completion::Freed` must submit ZERO `Request::Evict` for either key.
    push_completion(
        &mut pool,
        RequestId(0),
        Completion::Freed {
            pages: vec![Page {
                arena: 0,
                offset: 0,
                bytes: PAGE,
            }],
        },
    );
    sched.step();
    let evicts: Vec<_> = drain_requests(&mut pool)
        .into_iter()
        .filter(|(_, r)| matches!(r, Request::Evict { .. }))
        .collect();
    assert!(
        evicts.is_empty(),
        "freed places must not re-evict keys cleared by catalogued/committed: {evicts:?}"
    );
}

/// Derives the exact published block keys (`at = 0, 1, 2`) for `prompt` on `make_dual_scheduler`
/// by running one lent import whose `Take` returns empty so every whole block emits `Commit`.
fn derive_dual_prefix_keys(prompt: &[u32], lent_tokens: u32) -> Vec<storage::Key> {
    let (mut sched, mut pool, _, stamped) = make_dual_scheduler_stamped(512, 512);
    sched
        .handoff
        .transports
        .push(storage::runtime::TransportCode(1));
    sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
    sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
    finish_initial_listing(&mut sched, &mut pool, Vec::new());
    let _ = drain_requests(&mut pool);

    let root = sched.lend_root_for_test(0);
    let lent = proto::request::GenerationRequest {
        request_id: proto::request::RequestId(100),
        trace: 0,
        prompt_token_ids: prompt.to_vec(),
        multimodal_inputs: proto::request::MultimodalInputs::default(),
        sampling: proto::request::SamplingParams::default(),
        max_und_tokens: 8,
        priority: 0,
        cache: proto::request::CachePolicy::default(),
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: Some(proto::request::Lend {
            endpoint: None,
            session: 2,
            owner: 50,
            tokens: lent_tokens,
            root: Some(root),
        }),
        extras: Default::default(),
    };
    sched.apply(Message::AddRequest(
        proto::request::Request::Generation(Box::new(lent)),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    let mut commits: Vec<(u32, storage::Key)> = Vec::new();
    for _ in 0..8 {
        sched.step();
        flush_stamped(&mut sched, &stamped);
        let reqs = drain_requests(&mut pool);
        if reqs.is_empty() {
            break;
        }
        for (id, req) in reqs {
            match req {
                Request::Attach { .. } => {
                    push_completion(&mut pool, id, Completion::Attached { slot: 0 });
                }
                Request::Take { .. } => {
                    push_completion(&mut pool, id, Completion::Taken { blocks: Vec::new() });
                }
                Request::Import { .. } => {
                    push_completion(
                        &mut pool,
                        id,
                        Completion::Imported {
                            pages: vec![Page {
                                arena: 0,
                                offset: 0,
                                bytes: PAGE,
                            }],
                        },
                    );
                }
                Request::Commit {
                    class: 0, at, key, ..
                } => {
                    commits.push((at, key));
                    push_completion(&mut pool, id, Completion::Committed);
                }
                _ => {}
            }
        }
    }
    commits.sort_unstable_by_key(|(at, _)| *at);
    commits.into_iter().map(|(_, key)| key).collect()
}

/// Drives a same-layout lent continuation through `Attach`, in-place `Take` of all whole
/// blocks (`0..take_blocks`), and tail `Import` on `sched`, returning its `OwnerId`.
fn land_in_place_continuation(
    sched: &mut Scheduler,
    pool: &mut QueuePair,
    request_id: u64,
    prompt: &[u32],
    lent_tokens: u32,
    take_blocks: u64,
) -> OwnerId {
    let root = sched.lend_root_for_test(0);
    let lent = proto::request::GenerationRequest {
        request_id: proto::request::RequestId(request_id),
        trace: 0,
        prompt_token_ids: prompt.to_vec(),
        multimodal_inputs: proto::request::MultimodalInputs::default(),
        sampling: proto::request::SamplingParams::default(),
        max_und_tokens: 8,
        priority: 0,
        cache: proto::request::CachePolicy::default(),
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: Some(proto::request::Lend {
            endpoint: None,
            session: 2,
            owner: 99,
            tokens: lent_tokens,
            root: Some(root),
        }),
        extras: Default::default(),
    };
    sched.apply(Message::AddRequest(
        proto::request::Request::Generation(Box::new(lent)),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    let mut attached_owner = None;
    let mut took = false;
    let mut imported = false;
    for _ in 0..8 {
        if imported {
            // Pause batch dispatch while landing `Completion::Imported` so the continuation
            // finishes `Publish` and remains idle (`steps.len() == 0`) with no uncompleted GPU
            // batch in flight.
            sched.control.take(hlse_core::serving::ControlInput::Pause);
        }
        sched.step();
        if imported {
            sched.control.take(hlse_core::serving::ControlInput::Resume);
            break;
        }
        let reqs = drain_requests(pool);
        for (id, req) in reqs {
            match req {
                Request::Attach { owner, .. } => {
                    attached_owner = Some(owner);
                    push_completion(pool, id, Completion::Attached { slot: 0 });
                }
                Request::Take { count, .. } => {
                    assert_eq!(u64::from(count), take_blocks);
                    took = true;
                    let blocks = (0..take_blocks)
                        .map(|idx| {
                            vec![Page {
                                arena: 1,
                                offset: idx * PAGE,
                                bytes: PAGE,
                            }]
                        })
                        .collect();
                    push_completion(pool, id, Completion::Taken { blocks });
                }
                Request::Import { .. } => {
                    imported = true;
                    push_completion(
                        pool,
                        id,
                        Completion::Imported {
                            pages: vec![Page {
                                arena: 0,
                                offset: 0,
                                bytes: PAGE,
                            }],
                        },
                    );
                }
                _ => {}
            }
        }
    }
    assert!(took, "continuation must run in-place Request::Take");
    assert!(imported, "continuation must finish Import");
    attached_owner.expect("continuation attached owner")
}

/// Regression for Stage 2 (`same_layout_epoch`) steady-state eviction cascade:
/// when `self.growth` is empty (`free_pool == 0`, `kv_ro` full) and a same-layout continuation
/// takes already-catalogued shared prefix blocks via `Request::Take`, `core::contexts` must
/// transition those adopted cells directly to `Cell::Shared` (`holder_count > 0`, excluded from
/// `unheld_named_count` and `evict_in`) until the continuation releases or finishes, preventing
/// `block 0` from being forgotten from `Serving` while `BufferPool` keeps it (`refs >= 2`).
#[test]
fn steady_state_in_place_adopted_continuation_protects_shared_prefix_from_eviction_until_release() {
    let prompt = vec![1u32; 4 * 16];
    let prefix_keys = derive_dual_prefix_keys(&prompt, 56);
    assert_eq!(
        prefix_keys.len(),
        3,
        "56 lent tokens span 3 full 16-token blocks"
    );
    let cold_key = storage::Key([0xCC; 32]);

    let (mut sched, mut pool, outputs, stamped) = make_dual_scheduler_stamped(512, 512);
    sched
        .handoff
        .transports
        .push(storage::runtime::TransportCode(1));
    sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
    sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;

    // Seed catalogue in `BufferPool::list` order: shared prefix blocks `0..3` oldest (front of
    // LRU), unrelated cold block newest (back of LRU). With 512 free `kv_ro` units (one full
    // 2 MiB slab > step headroom), initial listing and continuation adoption retain all 4
    // blocks cleanly before we simulate steady-state full `kv_ro` occupancy.
    finish_initial_listing(
        &mut sched,
        &mut pool,
        vec![
            (prefix_keys[0], 0, 16, 1, 1, 0),
            (prefix_keys[1], 0, 16, 1, 1, 0),
            (prefix_keys[2], 0, 16, 1, 1, 0),
            (cold_key, 0, 16, 1, 1, 0),
        ],
    );
    let _ = drain_requests(&mut pool);
    assert_eq!(sched.serving.contexts().unheld_named_count(0, 0), 4);

    // Land the same-layout continuation via in-place `Take` (`blocks 0..3`) + tail `Import`.
    let _cont_owner = land_in_place_continuation(&mut sched, &mut pool, 7, &prompt, 56, 3);

    // Now fill all 512 pages of `kv_ro` (arena 1, 1 full 2 MiB slab) in steady state
    // (`self.growth` empty, `free_pool == 0`) so `refill_immutable` sees `ro_room == 0` and
    // invokes `evict_in`.
    let ro_pages: Vec<Page> = (0..512)
        .map(|idx| Page {
            arena: 1,
            offset: idx * PAGE,
            bytes: PAGE,
        })
        .collect();
    let _ = sched
        .allocator
        .answer((1, false), Some(1), &[], Some(ro_pages), |_| None, |_| 0)
        .expect("seed full kv_ro occupancy");
    assert!(sched.arenas.growth.is_empty());
    assert_eq!(sched.free_pool_bytes(0, 1).unwrap(), 0);
    // `kv_rw` cannot give `kv_ro` a segment, so `kv_ro` recycles its own cached blocks.
    pin_writable_donor(&mut sched, &outputs);

    // `core::contexts` counts in-place adopted duplicate blocks directly as `Cell::Shared`
    // holders (`holder_count == 1`), excluding them from `unheld_named_count`.
    for key in &prefix_keys {
        assert_eq!(
            sched
                .serving
                .contexts()
                .holder_count(0, &hlse_core::key::Key(key.0)),
            1,
            "core::contexts must count active in-place adopted continuation as a shared holder"
        );
    }
    assert_eq!(sched.serving.contexts().unheld_named_count(0, 0), 1);

    // Schedule a real writing batch (1 full block `[0, 16)`) so `refill()` has exact scheduled
    // publish demand (`1` block in `kv_ro`): under full `kv_ro`, it must evict ONLY `cold_key`
    // and never touch prefix blocks `0..3` even though `block 0` sat at the oldest head of LRU.
    let writer = proto::request::GenerationRequest {
        request_id: proto::request::RequestId(100),
        trace: 0,
        prompt_token_ids: vec![42u32; 16],
        multimodal_inputs: proto::request::MultimodalInputs::default(),
        sampling: proto::request::SamplingParams::default(),
        max_und_tokens: 8,
        priority: 0,
        cache: proto::request::CachePolicy {
            read: false,
            write: true,
            ..Default::default()
        },
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: None,
        extras: Default::default(),
    };
    sched.apply(Message::AddRequest(
        proto::request::Request::Generation(Box::new(writer)),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    sched.admit();
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    sched.step();
    for (id, req) in drain_requests(&mut pool) {
        if matches!(req, Request::Attach { .. }) {
            push_completion(&mut pool, id, Completion::Attached { slot: 2 });
        }
    }
    sched.step();
    sched.control.take(hlse_core::serving::ControlInput::Resume);
    sched.dispatch();
    sched.pair.post().unwrap();
    assert!(
        !sched.control.growing_is_empty(),
        "writer must have a scheduled Grow batch for exact kv_ro publish demand"
    );
    let (writer_grow_id, _) = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| match req {
            Request::Grow { items, .. } => Some((id, items[0].0)),
            _ => None,
        })
        .expect("writer must emit Request::Grow");

    // First `refill()` under full `kv_ro` must evict ONLY `cold_key` and never touch prefix
    // blocks `0..3` even though `block 0` sat at the oldest head of the LRU queue.
    sched.refill();
    sched.flush_evicts();
    sched.pair.post().unwrap();
    let mut evicts_1 = Vec::new();
    for (id, req) in drain_requests(&mut pool) {
        if let Request::Evict { keys } = req {
            evicts_1.extend(keys.iter().copied());
            push_completion(&mut pool, id, Completion::Evicted { keys });
        }
    }
    assert_eq!(
        evicts_1,
        vec![cold_key],
        "refill must skip in-place held prefix blocks and evict only cold_key"
    );
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    sched.step();
    sched.control.take(hlse_core::serving::ControlInput::Resume);
    // Mark `cold_key`'s returning reservation settled while `kv_ro` remains full so both the
    // next refill (while held) and the final refill (after release) see `returning == 0`.
    sched.blocks.reserve.arrived([(1, PAGE)], |_| None);
    assert_eq!(sched.serving.contexts().unheld_named_count(0, 0), 0);

    // Second `refill()` with zero genuinely unheld blocks must emit ZERO evictions.
    sched.refill();
    sched.flush_evicts();
    sched.pair.post().unwrap();
    let evicts_2: Vec<storage::Key> = drain_requests(&mut pool)
        .into_iter()
        .flat_map(|(_, req)| match req {
            Request::Evict { keys } => keys,
            _ => Vec::new(),
        })
        .collect();
    assert!(
        evicts_2.is_empty(),
        "refill must not evict in-place held shared prefix blocks when no cold blocks remain: {evicts_2:?}"
    );

    // A fresh arrival with the same prompt must immediately map and `Pin` all 3 shared prefix
    // blocks (48-token prefix cache hit, zero miss).
    let fresh = proto::request::GenerationRequest {
        request_id: proto::request::RequestId(8),
        trace: 0,
        prompt_token_ids: prompt,
        multimodal_inputs: proto::request::MultimodalInputs::default(),
        sampling: proto::request::SamplingParams::default(),
        max_und_tokens: 8,
        priority: 0,
        cache: proto::request::CachePolicy::default(),
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: None,
        extras: Default::default(),
    };
    sched.apply(Message::AddRequest(
        proto::request::Request::Generation(Box::new(fresh)),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    sched.admit();
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    sched.step();
    let mut pinned_keys = Vec::new();
    for (id, req) in drain_requests(&mut pool) {
        match req {
            Request::Attach { .. } => {
                push_completion(&mut pool, id, Completion::Attached { slot: 1 });
            }
            Request::Pin {
                class: 0,
                at: 0,
                keys,
                ..
            } => {
                let blocks = (0..keys.len() as u64)
                    .map(|idx| {
                        vec![Page {
                            arena: 1,
                            offset: idx * PAGE,
                            bytes: PAGE,
                        }]
                    })
                    .collect();
                pinned_keys = keys;
                push_completion(&mut pool, id, Completion::Pinned { blocks, host: 0 });
            }
            _ => {}
        }
    }
    sched.step();
    sched.control.take(hlse_core::serving::ControlInput::Resume);
    assert_eq!(
        pinned_keys, prefix_keys,
        "fresh arrival must still hit all 3 shared prefix blocks after steady-state refill"
    );
    // Both the adopted continuation and fresh arrival req 8 hold `Cell::Shared` inside
    // `Contexts` (`holder_count == 2`), and `unheld_named_count` remains 0 without underflow.
    for key in &prefix_keys {
        assert_eq!(
            sched
                .serving
                .contexts()
                .holder_count(0, &hlse_core::key::Key(key.0)),
            2
        );
    }
    assert_eq!(sched.serving.contexts().unheld_named_count(0, 0), 0);

    // Once the continuation ends (`Forget`), `Contexts` decrements `holder_count` to 1 while
    // req 8 still holds `Cell::Shared`.
    sched.take(Input::Cancelled {
        request: proto::request::RequestId(7),
    });
    sched.perform();
    for key in &prefix_keys {
        assert_eq!(
            sched
                .serving
                .contexts()
                .holder_count(0, &hlse_core::key::Key(key.0)),
            1
        );
    }
    assert_eq!(sched.serving.contexts().unheld_named_count(0, 0), 0);

    // Once req 8 also ends, all 3 shared prefix blocks become cleanly unheld and evictable.
    sched.take(Input::Cancelled {
        request: proto::request::RequestId(8),
    });
    sched.perform();
    sched.pair.flush(sched.executor.as_ref());
    let detaches: Vec<Request> = std::mem::take(&mut *stamped.lock().unwrap());
    if !detaches.is_empty() {
        sched.apply(Message::Submit(detaches));
    }
    sched.pair.post().unwrap();
    let _ = drain_requests(&mut pool);
    for key in &prefix_keys {
        assert_eq!(
            sched
                .serving
                .contexts()
                .holder_count(0, &hlse_core::key::Key(key.0)),
            0
        );
    }
    assert_eq!(sched.serving.contexts().unheld_named_count(0, 0), 3);

    // Cancel helper writer req 100, resolve its in-flight `Grow`, and flush its stamped `Detach`
    // so `sched.pair.behind_stamps` does not hold the subsequent `Request::Evict` behind it.
    sched.take(Input::Cancelled {
        request: proto::request::RequestId(100),
    });
    sched.perform();
    push_completion(
        &mut pool,
        writer_grow_id,
        Completion::Shortage {
            owner: None,
            rollback_pages: Vec::new(),
        },
    );
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    sched.step();
    sched
        .control
        .take(hlse_core::serving::ControlInput::ClearShortages);
    sched.control.take(hlse_core::serving::ControlInput::Resume);
    sched.pair.flush(sched.executor.as_ref());
    let writer_detaches: Vec<Request> = std::mem::take(&mut *stamped.lock().unwrap());
    if !writer_detaches.is_empty() {
        sched.apply(Message::Submit(writer_detaches));
    }
    sched.pair.post().unwrap();
    let _ = drain_requests(&mut pool);
    assert!(sched.control.growing_is_empty());
    assert_eq!(sched.serving.contexts().unheld_named_count(0, 0), 3);

    // Once an unrelated request schedules a real 3-block writing batch under full `kv_ro`,
    // `refill()` has exact scheduled publish demand (`3` blocks) and resumes normal LRU eviction
    // of the now-unheld prefix blocks.
    let unrelated = proto::request::GenerationRequest {
        request_id: proto::request::RequestId(9),
        trace: 0,
        prompt_token_ids: vec![9u32; 3 * 16],
        multimodal_inputs: proto::request::MultimodalInputs::default(),
        sampling: proto::request::SamplingParams::default(),
        max_und_tokens: 8,
        priority: 0,
        cache: proto::request::CachePolicy {
            read: false,
            write: true,
            ..Default::default()
        },
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: None,
        extras: Default::default(),
    };
    sched.apply(Message::AddRequest(
        proto::request::Request::Generation(Box::new(unrelated)),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    sched.admit();
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    sched.step();
    for (id, req) in drain_requests(&mut pool) {
        if matches!(req, Request::Attach { .. }) {
            push_completion(&mut pool, id, Completion::Attached { slot: 3 });
        }
    }
    sched.step();
    sched.control.take(hlse_core::serving::ControlInput::Resume);
    sched.dispatch();
    sched.pair.post().unwrap();
    let _ = drain_requests(&mut pool);
    assert_eq!(
        sched.scheduled_publish_blocks(0, 0),
        3,
        "req 9 must schedule 3 publish blocks (growing={}, launched={}, waiting={}, req9={})",
        sched.control.growing_len(),
        sched.exec.launched.len(),
        sched.requests.waiting.len(),
        sched.requests.contains_key(&proto::request::RequestId(9)),
    );
    sched.refill();
    sched.flush_evicts();
    sched.pair.post().unwrap();
    let evicts_after_release: Vec<storage::Key> = drain_requests(&mut pool)
        .into_iter()
        .flat_map(|(_, req)| match req {
            Request::Evict { keys } => keys,
            _ => Vec::new(),
        })
        .collect();
    let evicted_set: HashSet<storage::Key> = evicts_after_release.into_iter().collect();
    let expected_set: HashSet<storage::Key> = prefix_keys.into_iter().collect();
    assert_eq!(
        evicted_set, expected_set,
        "shared prefix blocks must resume normal LRU eviction once all holders leave"
    );
}

/// Preempting a same-layout continuation (`Output::Release`) must symmetrically drop its
/// `Contexts` shared holder counts so the released blocks immediately return to unheld capacity.
#[test]
fn preempting_in_place_adopted_continuation_releases_adopted_holders() {
    let prompt = vec![1u32; 4 * 16];
    let prefix_keys = derive_dual_prefix_keys(&prompt, 56);
    assert_eq!(prefix_keys.len(), 3);

    let (mut sched, mut pool, _) = make_dual_scheduler(512, 512);
    sched
        .handoff
        .transports
        .push(storage::runtime::TransportCode(1));
    sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
    sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;

    finish_initial_listing(
        &mut sched,
        &mut pool,
        prefix_keys
            .iter()
            .map(|&key| (key, 0, 16, 1, 1, 0))
            .collect(),
    );
    let _ = drain_requests(&mut pool);
    assert_eq!(sched.serving.contexts().unheld_named_count(0, 0), 3);

    let _cont_owner = land_in_place_continuation(&mut sched, &mut pool, 7, &prompt, 56, 3);
    for key in &prefix_keys {
        assert_eq!(
            sched
                .serving
                .contexts()
                .holder_count(0, &hlse_core::key::Key(key.0)),
            1
        );
    }
    assert_eq!(sched.serving.contexts().unheld_named_count(0, 0), 0);

    // Preempt the continuation: `Contexts::Release` must clear the adopted `Cell::Shared` cells
    // and return all 3 blocks to zero holders.
    sched.take(Input::Preempt {
        request: proto::request::RequestId(7),
    });
    sched.perform();
    assert!(
        sched
            .serving
            .preempted()
            .contains(&proto::request::RequestId(7)),
        "idle continuation must be preempted cleanly"
    );
    for key in &prefix_keys {
        assert_eq!(
            sched
                .serving
                .contexts()
                .holder_count(0, &hlse_core::key::Key(key.0)),
            0
        );
    }
    assert_eq!(sched.serving.contexts().unheld_named_count(0, 0), 3);
}

/// Behavioral test for same-layout shared `kv_ro` (`bytes > 0`, `RegionSessions >= 2`) during
/// active `Message::Growing`: both proactive `refill_immutable` and reactive
/// `relieve_immutable_publish` must recycle cold unheld blocks in place while preserving
/// `Contexts`-held adopted shared prefixes, whereas unshared cross-layout `kv_ro`
/// (`RegionSessions <= 1`) still suppresses eviction while `Message::Growing` is active.
#[test]
fn shared_kv_ro_recycles_cold_unheld_blocks_during_growing_while_preserving_adopted_prefix() {
    let prompt = vec![1u32; 4 * 16];
    let prefix_keys = derive_dual_prefix_keys(&prompt, 56);
    assert_eq!(prefix_keys.len(), 3);
    let cold_1 = Key([0xe1; 32]);
    let cold_2 = Key([0xe2; 32]);
    let unshared_seed = Key([0xe3; 32]);

    let (mut sched, mut pool, _) = make_dual_scheduler(512, 512);
    sched
        .handoff
        .transports
        .push(storage::runtime::TransportCode(1));
    sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
    sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;

    // Catalogue 3 shared prefix blocks + 2 cold unheld blocks in `kv_ro`.
    let mut initial_keys: Vec<(Key, u8, u16, u8, u64, u64)> = prefix_keys
        .iter()
        .map(|&key| (key, 0, 16, 1, 1, 0))
        .collect();
    initial_keys.push((cold_1, 0, 16, 1, 1, 0));
    initial_keys.push((cold_2, 0, 16, 1, 1, 0));
    finish_initial_listing(&mut sched, &mut pool, initial_keys);
    let _ = drain_requests(&mut pool);

    // Land an in-place continuation holding all 3 shared prefix blocks via `Contexts::Commit`.
    let _cont_owner = land_in_place_continuation(&mut sched, &mut pool, 7, &prompt, 56, 3);
    let _ = drain_requests(&mut pool);

    // Fill `kv_ro` (`arena 1`: 512 * PAGE = 1 full 2 MiB slab), zero free pool, and activate
    // `Message::Growing(1, Some(1024))` with `Message::RegionSessions(1, 2)` (same-layout S2
    // shared `kv_ro` waiting for predecessor retirement).
    // Fill `kv_ro` (`arena 1`: 512 * PAGE = 1 full 2 MiB slab), zero free pool, and activate
    // `Message::Growing(1, Some(1024))` while `kv_ro` is still unshared (`RegionSessions == 1`).
    sched.apply(Message::RegionSessions(0, 1, 1));
    sched.apply(Message::RegionSessions(1, 1, 1));
    sched.apply(Message::PoolCapacity(0, 1024, 1));
    sched.apply(Message::Growing(1, Some(1024)));
    let ro_full_pages: Vec<Page> = (0..512u64)
        .map(|i| Page {
            arena: 1,
            offset: i * PAGE,
            bytes: PAGE,
        })
        .collect();
    let ro_publish_demand = storage::runtime::Demand {
        owner: OwnerId(99),
        context: 0,
        position: 0,
        arena: 1,
        bytes: PAGE,
        align: 256,
        optional: false,
        copy_of: None,
    };
    push_completion(
        &mut pool,
        RequestId(0),
        Completion::Upcall {
            question: 1,
            migrate: false,
            arena: Some(1),
            demands: Vec::new(),
            held: Some(ro_full_pages.clone()),
        },
    );
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    sched.step();
    sched.control.take(hlse_core::serving::ControlInput::Resume);
    let evicts_while_unshared: Vec<_> = drain_requests(&mut pool)
        .into_iter()
        .filter(|(_, req)| matches!(req, Request::Evict { .. }))
        .collect();
    assert!(
        evicts_while_unshared.is_empty(),
        "unshared kv_ro (`sessions <= 1`) must not evict during Growing: {evicts_while_unshared:?}"
    );
    assert_eq!(sched.allocator.usage(1), (512 * PAGE, 512 * PAGE));
    assert_eq!(sched.free_pool_bytes(0, 1).unwrap(), 0);
    assert!(sched.arenas.growth.contains_key(&1));
    assert_eq!(sched.region_sessions(1), 1);

    // Schedule a real 2-block writing batch (`[0, 32)`) so `refill_immutable` has exact
    // scheduled publish demand (`2` blocks in `kv_ro`).
    let writer = proto::request::GenerationRequest {
        request_id: proto::request::RequestId(101),
        trace: 0,
        prompt_token_ids: vec![55u32; 32],
        multimodal_inputs: proto::request::MultimodalInputs::default(),
        sampling: proto::request::SamplingParams::default(),
        max_und_tokens: 8,
        priority: 0,
        cache: proto::request::CachePolicy {
            read: false,
            write: true,
            ..Default::default()
        },
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: None,
        extras: Default::default(),
    };
    sched.apply(Message::AddRequest(
        proto::request::Request::Generation(Box::new(writer)),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    sched.admit();
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    sched.step();
    for (id, req) in drain_requests(&mut pool) {
        if matches!(req, Request::Attach { .. }) {
            push_completion(&mut pool, id, Completion::Attached { slot: 2 });
        }
    }
    sched.step();
    sched.control.take(hlse_core::serving::ControlInput::Resume);
    sched.dispatch();
    let _ = drain_requests(&mut pool);
    assert!(
        !sched.control.growing_is_empty(),
        "writer must have a scheduled Grow batch driving 2-block kv_ro publish demand"
    );

    // (1) Switch to shared `kv_ro` (`Message::RegionSessions(1, 2)`, same-layout S2 waiting
    //     for predecessor retirement). While `kv_rw` still holds surplus above `rw_high`,
    //     `should_defer_ro_eviction` defers shared `kv_ro` LRU eviction so new publishes park in
    //     `kv_rw` instead of evicting shared prefix blocks. Once `kv_rw` fills past `rw_high`
    //     (zero surplus), proactive `refill()` (`refill_immutable`) must recycle both cold unheld
    //     blocks immediately despite active `Message::Growing`, while keeping all 3 in-place
    //     adopted shared prefix blocks intact.
    sched.apply(Message::RegionSessions(1, 2, 2));
    assert_eq!(sched.region_sessions(1), 2);
    sched.refill();
    sched.flush_evicts();
    sched.pair.post().unwrap();
    assert!(
        drain_requests(&mut pool)
            .into_iter()
            .all(|(_, req)| !matches!(req, Request::Evict { .. })),
        "shared kv_ro must defer eviction while kv_rw holds surplus above rw_high"
    );

    // Fill `kv_rw` (`arena 0`: 512 * PAGE) while `ro` is temporarily unshared so `step()` does
    // not pre-evict `cold_1`/`cold_2`, then switch back to shared `kv_ro` (`RegionSessions(1, 2)`)
    // and assert proactive `refill()` immediately recycles both cold unheld blocks once `kv_rw`
    // has no surplus above `rw_high`.
    sched.apply(Message::RegionSessions(1, 1, 3));
    let rw_full_pages: Vec<Page> = (0..512u64)
        .map(|i| Page {
            arena: 0,
            offset: i * PAGE,
            bytes: PAGE,
        })
        .collect();
    push_completion(
        &mut pool,
        RequestId(0),
        Completion::Upcall {
            question: 2,
            migrate: false,
            arena: Some(0),
            demands: Vec::new(),
            held: Some(rw_full_pages),
        },
    );
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    sched.step();
    sched.control.take(hlse_core::serving::ControlInput::Resume);
    let _ = drain_requests(&mut pool);
    assert_eq!(sched.allocator.usage(0), (512 * PAGE, 512 * PAGE));
    sched.apply(Message::RegionSessions(1, 2, 4));
    assert_eq!(sched.region_sessions(1), 2);

    sched.refill();
    sched.flush_evicts();
    sched.pair.post().unwrap();
    let mut evicts_1 = Vec::new();
    for (id, req) in drain_requests(&mut pool) {
        if let Request::Evict { keys } = req {
            evicts_1.extend(keys.iter().copied());
            push_completion(&mut pool, id, Completion::Evicted { keys });
        }
    }
    assert_eq!(
        evicts_1.iter().copied().collect::<HashSet<_>>(),
        [cold_1, cold_2].into_iter().collect::<HashSet<_>>(),
        "shared kv_ro (`sessions >= 2`, `bytes > 0`) must recycle cold unheld blocks during Growing once kv_rw has no surplus"
    );
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    sched.step();
    sched.control.take(hlse_core::serving::ControlInput::Resume);
    for _ in 0..2 {
        sched.blocks.reserve.arrived([(1, PAGE)], |_| None);
    }
    for key in &prefix_keys {
        assert!(
            sched.blocks.catalogue.id_of(key).is_some(),
            "in-place adopted prefix block must remain intact"
        );
    }

    // (2) Re-learn a cold unheld block while temporarily `RegionSessions == 1` (so `step()`
    //     does not pre-evict it), switch back to `RegionSessions(1, 2)`, and deliver an
    //     unplaced publish `Completion::Upcall` (`relieve_immutable_publish`): must recycle
    //     `cold_2` despite active `Message::Growing`, while preserving all 3 in-place adopted
    //     prefix blocks.
    sched.apply(Message::RegionSessions(1, 1, 5));
    sched.apply(Message::Relist);
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    sched.step();
    let list_id_shared = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| matches!(req, Request::List).then_some(id))
        .expect("Relist submits Request::List");
    let mut relist_shared: Vec<(Key, u8, u16, u8, u64, u64)> = prefix_keys
        .iter()
        .map(|&key| (key, 0, 16, 1, 1, 0))
        .collect();
    relist_shared.push((cold_2, 0, 16, 1, 1, 0));
    push_completion(
        &mut pool,
        list_id_shared,
        Completion::Listing {
            keys: relist_shared,
        },
    );
    sched.step();
    sched.control.take(hlse_core::serving::ControlInput::Resume);
    let _ = drain_requests(&mut pool);
    assert!(sched.blocks.catalogue.id_of(&cold_2).is_some());

    sched.apply(Message::RegionSessions(1, 2, 6));
    push_completion(
        &mut pool,
        RequestId(0),
        Completion::Upcall {
            question: 3,
            migrate: false,
            arena: Some(1),
            demands: vec![ro_publish_demand],
            held: Some(ro_full_pages.clone()),
        },
    );
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    sched.step();
    sched.control.take(hlse_core::serving::ControlInput::Resume);
    let mut evicts_2 = Vec::new();
    for (id, req) in drain_requests(&mut pool) {
        if let Request::Evict { keys } = req {
            evicts_2.extend(keys.iter().copied());
            push_completion(&mut pool, id, Completion::Evicted { keys });
        }
    }
    assert_eq!(
        evicts_2,
        vec![cold_2],
        "reactive Upcall publish relief on shared kv_ro must recycle cold_2 during Growing"
    );
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    sched.step();
    sched.control.take(hlse_core::serving::ControlInput::Resume);
    sched.blocks.reserve.arrived([(1, PAGE)], |_| None);
    for key in &prefix_keys {
        assert!(
            sched.blocks.catalogue.id_of(key).is_some(),
            "in-place adopted prefix block must remain intact after reactive publish relief"
        );
    }

    // (3) Unshared cross-layout `kv_ro` (`RegionSessions(1, 1)`) with `Message::Growing`
    //     active must STILL suppress both proactive and reactive eviction to protect seeded
    //     prefix blocks while post-switch growth is in progress.
    sched.apply(Message::RegionSessions(1, 1, 7));
    sched.apply(Message::Relist);
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    sched.step();
    let list_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| matches!(req, Request::List).then_some(id))
        .expect("Relist submits Request::List");
    let mut relist_keys: Vec<(Key, u8, u16, u8, u64, u64)> = prefix_keys
        .iter()
        .map(|&key| (key, 0, 16, 1, 1, 0))
        .collect();
    relist_keys.push((unshared_seed, 0, 16, 1, 1, 0));
    push_completion(
        &mut pool,
        list_id,
        Completion::Listing { keys: relist_keys },
    );
    sched.step();
    sched.control.take(hlse_core::serving::ControlInput::Resume);
    let _ = drain_requests(&mut pool);
    assert!(sched.blocks.catalogue.id_of(&unshared_seed).is_some());

    sched.refill();
    sched.flush_evicts();
    sched.pair.post().unwrap();
    let evicts_unshared_refill: Vec<_> = drain_requests(&mut pool)
        .into_iter()
        .filter(|(_, req)| matches!(req, Request::Evict { .. }))
        .collect();
    assert!(
        evicts_unshared_refill.is_empty(),
        "unshared kv_ro (`sessions <= 1`) must preserve seeded blocks during Growing: {evicts_unshared_refill:?}"
    );

    push_completion(
        &mut pool,
        RequestId(0),
        Completion::Upcall {
            question: 3,
            migrate: false,
            arena: Some(1),
            demands: vec![ro_publish_demand],
            held: Some(ro_full_pages),
        },
    );
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    sched.step();
    sched.control.take(hlse_core::serving::ControlInput::Resume);
    let evicts_unshared_upcall: Vec<_> = drain_requests(&mut pool)
        .into_iter()
        .filter(|(_, req)| matches!(req, Request::Evict { .. }))
        .collect();
    assert!(
        evicts_unshared_upcall.is_empty(),
        "unshared kv_ro Upcall must preserve seeded blocks during Growing: {evicts_unshared_upcall:?}"
    );
    assert!(sched.blocks.catalogue.id_of(&unshared_seed).is_some());
}

/// Behavioral test for event-driven tail-evacuation pacing during a large shrinking
/// `Message::Bound`: `refill_immutable` must cap per-wave eviction/demotion below the bound to
/// the bounded sliding window rather than dumping all unheld blocks into `pending_stores` in
/// one step, and must advance to the next window once the active wave settles.
#[test]
fn shrinking_bound_caps_tail_evacuation_refill_to_sliding_window() {
    let (mut sched, mut pool, _) = make_dual_scheduler(512, 2048);
    sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
    sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;

    // Tune `copy_budget = 4 * PAGE` -> `bound_tail_evac_window(PAGE, horizon=2)` = `4` pages.
    let mut custom_tuning = (*sched.policy.tuning.load_full()).clone();
    custom_tuning.copy_budget = Some(4 * PAGE);
    sched.policy.tuning.store(Arc::new(custom_tuning));
    sched.policy.budget.copy_budget = 4 * PAGE;

    // Catalogue 20 unheld cold blocks in `kv_ro`.
    let cold_keys: Vec<Key> = (1..=20u8).map(|i| Key([i; 32])).collect();
    finish_initial_listing(
        &mut sched,
        &mut pool,
        cold_keys.iter().map(|&k| (k, 0, 16, 1, 1, 0)).collect(),
    );
    let _ = drain_requests(&mut pool);

    // Attach temporary switch-time host tier for class 0 so `evict_in` routes via `Demote`.
    let (host_tx, host_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::AttachHost(vec![0], None, host_tx));
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    sched.step();
    sched.control.take(hlse_core::serving::ControlInput::Resume);
    assert_eq!(host_rx.try_recv(), Ok(()));

    // Add one running request so `immutable_class_rooms` has active demand (1 block/step).
    let req = proto::request::GenerationRequest {
        request_id: proto::request::RequestId(1),
        trace: 0,
        prompt_token_ids: vec![7; 32],
        multimodal_inputs: proto::request::MultimodalInputs::default(),
        sampling: proto::request::SamplingParams::default(),
        max_und_tokens: 8,
        priority: 0,
        cache: proto::request::CachePolicy {
            read: false,
            write: false,
            ..Default::default()
        },
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: None,
        extras: Default::default(),
    };
    sched.apply(Message::AddRequest(
        proto::request::Request::Generation(Box::new(req)),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    sched.admit();

    // Populate `kv_ro` (`arena 1`, 2048 pages): fill all 512 pages below `bound = 512 * PAGE`
    // AND place 100 movable live tail pages past `512 * PAGE`.
    let mut held_pages: Vec<Page> = (0..512u64)
        .map(|i| Page {
            arena: 1,
            offset: i * PAGE,
            bytes: PAGE,
        })
        .collect();
    for i in 0..100u64 {
        held_pages.push(Page {
            arena: 1,
            offset: (512 + i) * PAGE,
            bytes: PAGE,
        });
    }
    push_completion(
        &mut pool,
        RequestId(0),
        Completion::Upcall {
            question: 1,
            migrate: false,
            arena: Some(1),
            demands: Vec::new(),
            held: Some(held_pages),
        },
    );
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    sched.step();
    sched.control.take(hlse_core::serving::ControlInput::Resume);
    let _ = drain_requests(&mut pool);
    assert_eq!(
        sched
            .allocator
            .tail_pages_past_bound(1, 512 * PAGE)
            .get(&PAGE)
            .copied(),
        Some(100)
    );

    // Start a non-yielding shrinking bound (`2048 -> 512` units) on `kv_ro`.
    let (bound_tx, _bound_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Bound(
        1,
        512,
        Some(Instant::now() + Duration::from_secs(30)),
        crate::scheduler::BoundMode::Wait,
        bound_tx,
    ));
    let _ = drain_requests(&mut pool);

    // Wave 1: with no scheduled writing batch (`write = false`, zero publish demand), `refill()`
    // must cap `tail_pages_past_bound` (`100`) strictly to `window = copy_budget / PAGE = 4`
    // (NOT inflating by speculative queue-depth demand and NOT absorbing all 20 cold blocks).
    let expected_wave = 4;
    sched.refill();
    sched.flush_stores();
    sched.pair.post().unwrap();
    let wave1_demoting = sched.tier.eviction_demotes.len();
    assert_eq!(
        wave1_demoting, expected_wave,
        "first refill wave under shrinking bound must cap demotions strictly to sliding window (4)"
    );
    assert_eq!(
        sched.tier.storing.len(),
        expected_wave,
        "storing queue must not absorb all 20 cold blocks in one burst"
    );

    // Complete Wave 1's `Request::Store` directly as `Stored`: Wave 2 advances incrementally
    // within the same bounded window once returning room settles.
    let mut wave1_store_ids = Vec::new();
    for (id, req) in drain_requests(&mut pool) {
        if let Request::Store { keys, .. } = req {
            wave1_store_ids.push((id, keys));
        }
    }
    assert!(!wave1_store_ids.is_empty());
    for (id, keys) in wave1_store_ids {
        push_completion(&mut pool, id, Completion::Stored { keys });
    }
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    sched.step();
    sched.control.take(hlse_core::serving::ControlInput::Resume);
    let _ = drain_requests(&mut pool);
    for _ in 0..wave1_demoting {
        sched.blocks.reserve.arrived([(1, PAGE)], |_| None);
    }
    sched.refill();
    sched.flush_stores();
    sched.pair.post().unwrap();
    let wave2_demoting = sched.tier.eviction_demotes.len();
    assert!(
        wave2_demoting > 0 && wave2_demoting <= expected_wave,
        "second refill wave must advance incrementally within the same bounded window (<={expected_wave}), got {wave2_demoting}"
    );
}

/// Regression for declarative shrinking lending drain: once running requests are lent,
/// `give_back()` declaratively submits `SetTarget { arena: 0, bytes: 0 }` immediately (the cold
/// lane decouples it from hot-lane lending/import traffic, so no grace timer is needed), and the
/// drain completes once every lent owner returns and the final `SetTarget(0)` returns `0`.
#[test]
fn lending_drain_declaratively_gives_back_tail_and_finishes_on_return() {
    let (mut sched, mut pool, _submitted, _mapped) = make_scheduler();
    let cached_key = Key([0x99; 32]);
    finish_initial_listing(&mut sched, &mut pool, vec![(cached_key, 0, 16, 0, 1, 0)]);

    let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
    sched.take(Input::Drain {
        deadline: Some(0),
        lend: true,
        fallback: None,
        wave_limit: Some(usize::MAX),
    });
    sched.perform();
    assert!(sched.serving.drained());

    let lent_a = OwnerId(42);
    let lent_b = OwnerId(43);
    sched.lifecycle.drain = Some(lifecycle::DrainHandles {
        reply: reply_tx,
        cause: MigrationCause::Drain,
        deadline: None,
        fallback: None,
    });
    sched
        .control
        .take(hlse_core::serving::ControlInput::BeginDrain {
            shrink: true,
            lend: true,
        });
    while sched.control.next().is_some() {}
    sched
        .control
        .take(hlse_core::serving::ControlInput::RecordDrainLent {
            owner: lent_a.0,
            request: proto::request::RequestId(777),
        });
    sched
        .control
        .take(hlse_core::serving::ControlInput::RecordDrainLent {
            owner: lent_b.0,
            request: proto::request::RequestId(778),
        });

    // Declarative `give_back` immediately emits `SetTarget { arena: 0, bytes: 0 }` on the cold
    // lane without waiting on any magic grace timer.
    sched.step();
    let immediate = drain_requests(&mut pool);
    let target_id = immediate
        .iter()
        .find_map(|(id, req)| match req {
            Request::SetTarget { arena: 0, bytes: 0 } => Some(*id),
            _ => None,
        })
        .expect("shrinking lending drain must declaratively submit SetTarget(0)");
    push_completion(&mut pool, target_id, Completion::Resized { bytes: PAGE });
    sched.step();
    assert!(reply_rx.try_recv().is_err(), "drain waits for lent owners");

    // Return both lent owners -> final `SetTarget(0)` completes the drain.
    push_completion(
        &mut pool,
        RequestId(0),
        Completion::Returned { owner: lent_a },
    );
    push_completion(
        &mut pool,
        RequestId(0),
        Completion::Returned { owner: lent_b },
    );
    for _ in 0..4 {
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                Request::SetTarget { arena: 0, bytes: 0 } => {
                    push_completion(&mut pool, id, Completion::Resized { bytes: 0 });
                }
                Request::Evict { keys } => {
                    push_completion(&mut pool, id, Completion::Evicted { keys });
                }
                Request::List => {
                    push_completion(&mut pool, id, Completion::Listing { keys: Vec::new() });
                }
                _ => {}
            }
        }
        if reply_rx.try_recv().is_ok() {
            return;
        }
    }
    panic!("shrinking lending drain did not complete after lent owners returned");
}

/// Regression for P0-3 (`adopt_in_place` cross-layout `Request::Take` skip): when the Storage
/// Server reports `RegionSessions(kv_ro, 1)` for a foreign-session lend (`lend.session !=
/// self.session`), no other session shares `kv_ro` so `adopt_in_place` skips `Request::Take`
/// and submits `Request::Import` immediately. When `RegionSessions(kv_ro, 2)` is active
/// (same-layout shared `kv_ro`), `adopt_in_place` still submits `Request::Take` first.
#[test]
fn cross_layout_unshared_region_skips_in_place_take_while_shared_keeps_take() {
    let make_lent_request = |req_id: u64, lent_owner: u64| proto::request::GenerationRequest {
        request_id: proto::request::RequestId(req_id),
        trace: 0,
        prompt_token_ids: vec![1; 3 * 16],
        multimodal_inputs: proto::request::MultimodalInputs::default(),
        sampling: proto::request::SamplingParams::default(),
        max_und_tokens: 8,
        priority: 0,
        cache: proto::request::CachePolicy::default(),
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: Some(proto::request::Lend {
            endpoint: None,
            session: 2,
            owner: lent_owner,
            tokens: 40,
            root: None,
        }),
        extras: Default::default(),
    };

    // (a) Unshared cross-layout `kv_ro` (`RegionSessions(1, 1)`): skips `Request::Take` and
    //     submits `Request::Import` directly.
    let (mut sched_cross, mut pool_cross, _outputs_cross) = make_dual_scheduler(8, 8);
    sched_cross
        .handoff
        .transports
        .push(storage::runtime::TransportCode(1));
    sched_cross.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
    sched_cross.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
    finish_initial_listing(&mut sched_cross, &mut pool_cross, Vec::new());
    sched_cross.apply(Message::RegionSessions(0, 1, 1));
    sched_cross.apply(Message::RegionSessions(1, 1, 1));
    sched_cross.apply(Message::AddRequest(
        proto::request::Request::Generation(Box::new(make_lent_request(101, 501))),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    sched_cross.step();
    let reqs_cross = drain_requests(&mut pool_cross);
    assert!(
        reqs_cross
            .iter()
            .all(|(_, r)| !matches!(r, Request::Take { .. })),
        "unshared cross-layout kv_ro must skip Request::Take: {reqs_cross:?}"
    );
    assert!(
        reqs_cross
            .iter()
            .any(|(_, r)| matches!(r, Request::Import { .. })),
        "unshared cross-layout kv_ro must proceed directly to Request::Import: {reqs_cross:?}"
    );

    // (b) Shared same-layout `kv_ro` (`RegionSessions(1, 2)`): still submits `Request::Take`.
    let (mut sched_same, mut pool_same, _outputs_same) = make_dual_scheduler(8, 8);
    sched_same
        .handoff
        .transports
        .push(storage::runtime::TransportCode(1));
    sched_same.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
    sched_same.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
    finish_initial_listing(&mut sched_same, &mut pool_same, Vec::new());
    sched_same.apply(Message::RegionSessions(0, 1, 1));
    sched_same.apply(Message::RegionSessions(1, 2, 1));
    sched_same.apply(Message::AddRequest(
        proto::request::Request::Generation(Box::new(make_lent_request(102, 502))),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    sched_same.step();
    let reqs_same = drain_requests(&mut pool_same);
    assert!(
        reqs_same
            .iter()
            .any(|(_, r)| matches!(r, Request::Take { .. })),
        "shared same-layout kv_ro must keep in-place Request::Take: {reqs_same:?}"
    );
}

/// Regression for P0-4 (same-layout pre-drain `kv_rw -> kv_ro` promotion flush): on a
/// dual-arena same-layout lending drain (`shrink = false, lend = true`), `Scheduler::lend`
/// must briefly defer `Request::Lend` while in-flight `kv_rw -> kv_ro` promotions finish so
/// committed checkpoints land in shared `kv_ro` before Epoch 2 runs `Request::Take`, flush
/// all deferred lends as soon as promotions settle, and still respect the promotion flush
/// deadline so cutover never stalls.
#[test]
fn same_layout_lending_drain_flushes_pending_dual_promotions_before_lend() {
    // (a) Defer until active promotion carrier finishes, then immediately submit `Request::Lend`.
    let (mut sched, mut pool, _outputs, stamped) = make_dual_scheduler_stamped(8, 8);
    sched
        .handoff
        .transports
        .push(storage::runtime::TransportCode(1));
    sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
    sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    let owner = land_in_place_continuation(&mut sched, &mut pool, 201, &[1; 3 * 16], 40, 2);
    stamped.lock().unwrap().clear();

    // Queue a `kv_rw -> kv_ro` promotion move and let `step()` launch its carrier batch.
    push_completion(
        &mut pool,
        RequestId(0),
        Completion::Move {
            id: 99,
            page: Page {
                arena: 0,
                offset: 0,
                bytes: PAGE,
            },
            to: Location::Page(Page {
                arena: 1,
                offset: 0,
                bytes: PAGE,
            }),
            after: Vec::new(),
        },
    );
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    sched.step();
    sched.control.take(hlse_core::serving::ControlInput::Resume);
    assert_eq!(
        sched.groups[0].in_flight, 1,
        "promotion move should launch one carrier batch"
    );
    let carrier_id = BatchId(sched.exec.next_batch_raw() - 1);

    // Start a same-layout lending drain (`shrink = false, lend = true`) with immediate deadline.
    let (reply_tx, _reply_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Drain(
        MigrationCause::Drain,
        Some(Instant::now()),
        false,
        true,
        reply_tx,
    ));
    sched.step();

    assert!(
        stamped
            .lock()
            .unwrap()
            .iter()
            .all(|req| !matches!(req, Request::Lend { .. })),
        "same-layout drain must defer Request::Lend while dual-arena promotion carrier runs"
    );
    assert!(
        sched.control.is_draining() && !sched.control.drain_deferred_lends_is_empty(),
        "expected deferred lend waiting on dual-arena promotion"
    );

    // Finish the carrier batch -> `has_pending_dual_promotions()` clears and `Request::Lend`
    // flushes immediately.
    let carrier_batch = ScheduleOutput {
        id: carrier_id,
        group: GroupId(0),
        function: Cow::Borrowed("prefill"),
        kernels: 1,
        schedule: 1,
        revision: 0,
        copy_budget: 0,
        shape: Shape {
            function: Cow::Borrowed("prefill"),
            mode: StepMode::default(),
            rows: 0,
            tokens: 0,
            extent: BatchExtent::None,
        },
        requests: Vec::new(),
        columns: crate::batch::Columns::default(),
        media: Vec::new(),
        new_slots: Vec::new(),
    };
    sched.apply(Message::Output(
        carrier_batch,
        Ok(BatchOutput {
            calls: Vec::new(),
            timing: TimingCounters::default(),
            forward_stats: None,
        }),
    ));
    sched.step();

    assert!(
        sched.control.is_draining() && sched.control.drain_deferred_lends_is_empty(),
        "deferred lends must flush once promotion carrier completes"
    );
    assert!(
        stamped
            .lock()
            .unwrap()
            .iter()
            .any(|req| matches!(req, Request::Lend { owner: o, .. } if *o == owner)),
        "flushed Request::Lend must target the drained owner"
    );
}

#[test]
fn handoff_admit_and_lend_flush_stats_without_waiting_for_report_period() {
    let (mut sched, mut pool, out_rx, stamped) = make_dual_scheduler_stamped(64, 64);
    sched
        .handoff
        .transports
        .push(storage::runtime::TransportCode(1));
    sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
    sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
    sched.policy.config.report_period = Some(Duration::from_secs(60));
    sched.obs.published = Instant::now();
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    let drain_stats = |rx: &crossbeam_channel::Receiver<Output>| -> Vec<u64> {
        let mut running = Vec::new();
        while let Ok(out) = rx.try_recv() {
            if let Output::Stats(stats) = out {
                running.push(stats.num_running_reqs);
            }
        }
        running
    };
    let _ = drain_stats(&out_rx);

    // Steady idle step within the 60 s report_period emits no `Output::Stats`.
    sched.step();
    assert!(drain_stats(&out_rx).is_empty());

    // 1. Admitting a handed-off request (`lend: Some(..)`) flushes `Output::Stats` immediately
    //    with `num_running_reqs == 1`, without waiting for `report_period`.
    let handed_in = proto::request::GenerationRequest {
        request_id: proto::request::RequestId(42),
        trace: 0,
        prompt_token_ids: vec![7; 32],
        multimodal_inputs: proto::request::MultimodalInputs::default(),
        sampling: proto::request::SamplingParams::default(),
        max_und_tokens: 8,
        priority: 0,
        cache: proto::request::CachePolicy::default(),
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: Some(proto::request::Lend {
            endpoint: None,
            session: 2,
            owner: 99,
            tokens: 16,
            root: None,
        }),
        extras: Default::default(),
    };
    sched.apply(Message::AddRequest(
        proto::request::Request::Generation(Box::new(handed_in)),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    let mut admit_stats = Vec::new();
    for _ in 0..8 {
        sched.step();
        flush_stamped(&mut sched, &stamped);
        admit_stats.extend(drain_stats(&out_rx));
        let reqs = drain_requests(&mut pool);
        if reqs.is_empty() {
            break;
        }
        for (id, req) in reqs {
            match req {
                Request::Attach { .. } => {
                    push_completion(&mut pool, id, Completion::Attached { slot: 0 });
                }
                Request::Take { .. } => {
                    push_completion(&mut pool, id, Completion::Taken { blocks: Vec::new() });
                }
                Request::Import { .. } => {
                    // Pause before completing the import so `RecordingExecutor` does not keep
                    // a follow-up prefill batch perpetually in flight ahead of the lend drain.
                    sched.control.take(hlse_core::serving::ControlInput::Pause);
                    push_completion(
                        &mut pool,
                        id,
                        Completion::Imported {
                            pages: vec![Page {
                                arena: 0,
                                offset: 0,
                                bytes: PAGE,
                            }],
                        },
                    );
                }
                Request::Commit { .. } => {
                    push_completion(&mut pool, id, Completion::Committed);
                }
                _ => {}
            }
        }
    }
    assert!(
        admit_stats.contains(&1),
        "handoff admission must flush Output::Stats immediately with running=1, got {admit_stats:?}"
    );

    // 2. Draining with `lend = true` hands the request off (`End::Handed`) and immediately
    //    flushes `Output::Stats` with `num_running_reqs == 0` within the same 60 s window.
    let (reply_tx, _reply_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Drain(
        MigrationCause::Handoff,
        Some(Instant::now()),
        false,
        true,
        reply_tx,
    ));
    let mut saw_lend = false;
    let mut lend_stats = Vec::new();
    for _ in 0..8 {
        sched.step();
        flush_stamped(&mut sched, &stamped);
        lend_stats.extend(drain_stats(&out_rx));
        let reqs = drain_requests(&mut pool);
        if reqs.is_empty() && saw_lend {
            break;
        }
        for (id, req) in reqs {
            if matches!(req, Request::Lend { .. }) {
                saw_lend = true;
                push_completion(&mut pool, id, Completion::Done);
            }
        }
    }
    assert!(saw_lend, "drain with lend=true must issue Request::Lend");
    assert!(
        lend_stats.contains(&0),
        "End::Handed must flush Output::Stats immediately with running=0, got {lend_stats:?}"
    );
}

#[test]
fn default_report_period_none_publishes_stats_and_copy_stream_time_at_stats_period() {
    let (mut sched, mut pool, out_rx, _stamped) = make_dual_scheduler_stamped(64, 64);
    assert_eq!(
        sched.policy.config.report_period, None,
        "default SchedulerConfig leaves report_period to the runtime"
    );
    finish_initial_listing(&mut sched, &mut pool, Vec::new());
    while out_rx.try_recv().is_ok() {}

    // Record observed host-tier copy stream time as an empty copy carrier batch does.
    let mut forward = proto::report::ForwardStats::default();
    let copy_busy = proto::report::StreamTime {
        stream: "copy".to_owned(),
        state: "busy".to_owned(),
    };
    forward.stream_us.insert(copy_busy.clone(), 1_234);
    sched.count_observed(&crate::batch::BatchOutput {
        calls: Vec::new(),
        timing: crate::batch::TimingCounters::default(),
        forward_stats: Some(forward),
    });

    // Before `STATS_PERIOD` elapses, no periodic `Output::Stats` is emitted.
    sched.obs.published = sched.clock.now();
    sched.step();
    assert!(
        std::iter::from_fn(|| out_rx.try_recv().ok()).all(|out| !matches!(out, Output::Stats(_))),
        "must not emit periodic stats before STATS_PERIOD"
    );

    // Once `STATS_PERIOD` elapses with `report_period == None`, periodic stats publish and carry
    // the accumulated copy stream time.
    sched.obs.published = sched.clock.now() - crate::scheduler::STATS_PERIOD;
    sched.step();
    let published = std::iter::from_fn(|| out_rx.try_recv().ok()).find_map(|out| match out {
        Output::Stats(stats) => Some(stats),
        _ => None,
    });
    let stats = published.expect("report_period = None must publish Output::Stats at STATS_PERIOD");
    let copy_us = stats
        .worker_forward_stats
        .as_ref()
        .and_then(|worker| worker.stream_us.get(&copy_busy))
        .copied();
    assert_eq!(copy_us, Some(1_234));
}

#[test]
fn observed_copy_stream_time_from_stamp_publishes_without_follow_up_batch() {
    let (mut sched, mut pool, out_rx, _stamped) = make_dual_scheduler_stamped(64, 64);
    finish_initial_listing(&mut sched, &mut pool, Vec::new());
    while out_rx.try_recv().is_ok() {}

    let copy_busy = proto::report::StreamTime {
        stream: "copy".to_owned(),
        state: "busy".to_owned(),
    };
    let mut forward = proto::report::ForwardStats::default();
    forward.stream_us.insert(copy_busy.clone(), 1_750);
    sched.apply(Message::Observed(forward));

    sched.obs.published = sched.clock.now() - crate::scheduler::STATS_PERIOD;
    sched.step();
    let stats = std::iter::from_fn(|| out_rx.try_recv().ok())
        .find_map(|out| match out {
            Output::Stats(stats) => Some(stats),
            _ => None,
        })
        .expect("Message::Observed copy stream time must publish at STATS_PERIOD");
    assert_eq!(
        stats
            .worker_forward_stats
            .as_ref()
            .and_then(|worker| worker.stream_us.get(&copy_busy))
            .copied(),
        Some(1_750)
    );
}

/// During an in-place generation trial (`SetSchedule` -> `CommitSchedule` / `RollbackSchedule`):
/// 1. `SetSchedule` pauses prefix-cache publication on `Contexts` (`publishing() == false`), so
///    trial commits keep filled blocks private and never register them in the pool;
/// 2. Because only pre-trial trusted blocks are registered, pre-trial `Completion::Move(kv_rw ->
///    kv_ro)` moves are no longer deferred and dispatch immediately alongside intra-arena moves;
/// 3. `CommitSchedule` and `RollbackSchedule` immediately restore `publishing() == true`.
#[test]
fn generation_trial_pauses_publishing_without_deferring_pre_trial_immutable_moves() {
    let DualSchedulerFixture {
        mut sched,
        mut pool,
        mapped,
        ..
    } = make_dual_scheduler_full(512, 512);
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    assert!(
        sched.serving.contexts().publishing(),
        "publication must start active before any generation trial"
    );

    // Enter an in-place generation trial via the real `Prepare` + `SetSchedule` protocol.
    let enter_trial = |sched: &mut Scheduler| {
        let (prep_tx, prep_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Prepare(prep_tx));
        let prep = prep_rx.recv().unwrap();
        let (builtins, module, _) = built_in();
        let prepared = prep.prepare(builtins, module).unwrap();
        let (set_tx, set_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::SetSchedule(Box::new(prepared), set_tx));
        assert!(set_rx.recv().unwrap().is_ok());
    };
    enter_trial(&mut sched);
    assert!(
        !sched.serving.contexts().publishing(),
        "SetSchedule must pause prefix-cache publication during a generation trial"
    );

    // A pre-trial `kv_rw -> kv_ro` move is already trusted because trial blocks are never
    // published, so it dispatches immediately on the next scheduler step.
    let publish_move = Completion::Move {
        id: 10,
        page: Page {
            arena: 0,
            offset: 0,
            bytes: PAGE,
        },
        to: Location::Page(Page {
            arena: 1,
            offset: 0,
            bytes: PAGE,
        }),
        after: Vec::new(),
    };
    push_completion(&mut pool, RequestId(0), publish_move);
    sched.step();
    let _ = drain_requests(&mut pool);
    {
        let mapped_now = mapped.lock().unwrap();
        assert_eq!(
            mapped_now.len(),
            1,
            "pre-trial rw -> ro move must dispatch immediately during generation trial"
        );
        assert!(
            matches!(mapped_now[0], Completion::Move { id: 10, .. }),
            "expected rw -> ro move id=10, got {:?}",
            mapped_now[0]
        );
    }

    // `CommitSchedule` ends the trial and restores publication immediately.
    sched.apply(Message::CommitSchedule);
    assert!(
        sched.serving.contexts().publishing(),
        "CommitSchedule must resume prefix-cache publication"
    );

    // `RollbackSchedule` also clears `generation_trial` and restores `publishing`.
    enter_trial(&mut sched);
    assert!(!sched.serving.contexts().publishing());
    let (rb_tx, rb_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::RollbackSchedule(rb_tx));
    assert!(rb_rx.recv().unwrap().is_ok());
    assert!(
        sched.serving.contexts().publishing(),
        "RollbackSchedule must resume prefix-cache publication"
    );
}

#[test]
fn live_atomic_page_mirrors_steps_gauges_and_counters_across_stats_rollovers() {
    use std::sync::atomic::Ordering;

    use proto::report::live;
    use service::AtomicPage;

    let (mut sched, mut pool, out_rx, _stamped) = make_dual_scheduler_stamped(64, 64);
    sched.policy.config.report_period = Some(Duration::from_secs(60));
    sched.obs.published = Instant::now();
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    let page = Arc::new(AtomicPage::create(live::SLOTS).unwrap());
    let reader = AtomicPage::open(&page.descriptor().unwrap(), live::SLOTS).unwrap();
    sched.set_live_page(Arc::clone(&page));

    let base_steps = reader.load(live::STEPS, Ordering::Acquire);
    sched.step();
    assert_eq!(reader.load(live::STEPS, Ordering::Acquire), base_steps + 1);
    assert_eq!(reader.load(live::NUM_RUNNING_REQS, Ordering::Acquire), 0);
    assert_eq!(reader.load(live::NUM_WAITING_REQS, Ordering::Acquire), 0);
    assert_eq!(reader.load(live::BATCHES_IN_FLIGHT, Ordering::Acquire), 0);

    // Simulate prefix-cache hits, preemption, and speculative verification within one interval,
    // verifying immediate mirroring (and no-op on plain decodes) plus exact continuity across
    // `publish_stats_now` interval rollover.
    let make_verify_batch = |input_ids: Vec<i32>| ScheduleOutput {
        id: BatchId(1),
        group: GroupId(0),
        function: Cow::Borrowed("verify"),
        kernels: 0,
        schedule: 0,
        revision: 0,
        copy_budget: 0,
        shape: Shape {
            function: Cow::Borrowed("verify"),
            mode: StepMode::DECODE_GREEDY,
            rows: 1,
            tokens: input_ids.len() as u32,
            extent: BatchExtent::None,
        },
        requests: vec![proto::request::RequestId(1)],
        columns: crate::batch::Columns {
            rows: crate::batch::Rows {
                calls: vec![crate::batch::Row {
                    slot: 0,
                    function: Cow::Borrowed("verify"),
                    cache_group: 0,
                    rows: 0..1,
                }],
                query_offsets: vec![0, input_ids.len() as i32],
                ..crate::batch::Rows::default()
            },
            input_ids,
            ..crate::batch::Columns::default()
        },
        media: Vec::new(),
        new_slots: Vec::new(),
    };
    let make_call = |tokens: Vec<u32>| crate::batch::CallOutput {
        status: crate::batch::CallStatus::Ok,
        error_code: None,
        error_message: None,
        committed: tokens.len() as u32,
        tokens,
        token_logprobs: Vec::new(),
        prompt_logprobs: Vec::new(),
        media_output: None,
    };

    // Plain decode (no drafts) counts nothing in speculative verification slots.
    sched.count_speculation(&make_verify_batch(vec![10]), 0, &make_call(vec![11]));
    // Non-progress modes (prefill, host, expert-join, default) with multi-token query_offsets
    // carry prompt or auxiliary tokens rather than drafts and must count nothing.
    for mode in [
        StepMode::PREFILL_WRITE,
        StepMode::PREFILL_GREEDY,
        StepMode::PREFILL_OUTPUT,
        StepMode::PREFILL_SCORED,
        StepMode::HOST,
        StepMode::HOST_DEALT,
        StepMode::EXPERT_JOIN,
        StepMode::DEFAULT,
    ] {
        let mut non_progress = make_verify_batch(vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
        non_progress.function = Cow::Borrowed("prefill");
        non_progress.shape.function = Cow::Borrowed("prefill");
        non_progress.shape.mode = mode;
        sched.count_speculation(&non_progress, 0, &make_call(vec![99]));
    }
    assert_eq!(
        reader.load(live::SPEC_VERIFY_COMMITTED_TOKENS, Ordering::Acquire),
        0
    );
    assert_eq!(reader.load(live::SPEC_VERIFY_ROWS, Ordering::Acquire), 0);
    assert_eq!(
        reader.load(live::SPEC_VERIFY_DRAFT_TOKENS, Ordering::Acquire),
        0
    );
    assert!(sched.obs.stats.worker_forward_stats.is_none());

    // Verification with 4 drafts, 2 accepted + 1 bonus = 3 committed tokens.
    let verify_batch = make_verify_batch(vec![10, 11, 12, 13, 14]);
    sched.count_speculation(&verify_batch, 0, &make_call(vec![11, 12, 99]));
    assert_eq!(
        reader.load(live::SPEC_VERIFY_COMMITTED_TOKENS, Ordering::Acquire),
        3
    );
    assert_eq!(reader.load(live::SPEC_VERIFY_ROWS, Ordering::Acquire), 1);
    assert_eq!(
        reader.load(live::SPEC_VERIFY_ACCEPTED_TOKENS, Ordering::Acquire),
        2
    );
    assert_eq!(
        reader.load(live::SPEC_VERIFY_DRAFT_TOKENS, Ordering::Acquire),
        4
    );

    sched.obs.stats.prefix_cache_stats.hits += 48;
    sched.count_preempted();
    sched.step();
    assert_eq!(
        reader.load(live::PREFIX_CACHE_HIT_TOKENS, Ordering::Acquire),
        48
    );
    assert_eq!(reader.load(live::PREEMPTED_REQUESTS, Ordering::Acquire), 1);

    let now = Instant::now();
    sched.publish_stats_now(now);
    let mut emitted = None;
    while let Ok(out) = out_rx.try_recv() {
        if let Output::Stats(stats) = out {
            emitted = Some(stats);
        }
    }
    let report = emitted.expect("publish_stats_now must emit Output::Stats");
    assert_eq!(report.prefix_cache_stats.hits, 48);
    assert_eq!(report.preempted_requests, 1);
    assert_eq!(report.steps, reader.load(live::STEPS, Ordering::Acquire));
    let fwd = report
        .worker_forward_stats
        .as_ref()
        .expect("speculation must populate worker_forward_stats");
    assert_eq!(fwd.spec_verify_committed_tokens, 3);
    assert_eq!(fwd.spec_verify_rows, 1);
    assert_eq!(fwd.spec_verify_accepted_tokens, 2);
    assert_eq!(fwd.spec_verify_draft_tokens, 4);
    assert_eq!(fwd.spec_verify_rejected_tokens, 2);

    // Next interval adds more hits, preemption, and another verification (all 4 drafts accepted,
    // 5 committed) without double-counting the previous interval.
    sched.obs.stats.prefix_cache_stats.hits += 32;
    sched.count_preempted();
    sched.count_speculation(&verify_batch, 0, &make_call(vec![11, 12, 13, 14, 100]));
    sched.step();
    assert_eq!(
        reader.load(live::PREFIX_CACHE_HIT_TOKENS, Ordering::Acquire),
        80
    );
    assert_eq!(reader.load(live::PREEMPTED_REQUESTS, Ordering::Acquire), 2);
    assert_eq!(
        reader.load(live::SPEC_VERIFY_COMMITTED_TOKENS, Ordering::Acquire),
        8
    );
    assert_eq!(reader.load(live::SPEC_VERIFY_ROWS, Ordering::Acquire), 2);
    assert_eq!(
        reader.load(live::SPEC_VERIFY_ACCEPTED_TOKENS, Ordering::Acquire),
        6
    );
    assert_eq!(
        reader.load(live::SPEC_VERIFY_DRAFT_TOKENS, Ordering::Acquire),
        8
    );

    sched.publish_stats_now(now + Duration::from_secs(1));
    let mut emitted_next = None;
    while let Ok(out) = out_rx.try_recv() {
        if let Output::Stats(stats) = out {
            emitted_next = Some(stats);
        }
    }
    let next_fwd = emitted_next
        .expect("second publish_stats_now must emit Output::Stats")
        .worker_forward_stats
        .expect("second interval must carry only its own verification delta");
    assert_eq!(next_fwd.spec_verify_committed_tokens, 5);
    assert_eq!(next_fwd.spec_verify_rows, 1);
    assert_eq!(next_fwd.spec_verify_accepted_tokens, 4);
    assert_eq!(next_fwd.spec_verify_draft_tokens, 4);
    assert_eq!(next_fwd.spec_verify_rejected_tokens, 0);
}

/// A lent continuation whose KV positions are preserved by zero-copy in-place adoption / import
/// (with zero prefix-cache hit on a unique prompt) must report zero `recomputed_tokens`, while
/// any unimported tail positions beyond `view.computed` are still counted accurately.
#[test]
fn adopted_handoff_continuation_counts_only_unpreserved_tail_as_recomputed() {
    let run_case = |recorded_tokens: u32, lent_tokens: u32| -> u64 {
        let (mut sched, mut pool, out_rx, stamped) = make_dual_scheduler_stamped(64, 64);
        sched
            .handoff
            .transports
            .push(storage::runtime::TransportCode(1));
        sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
        sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
        sched.policy.config.report_period = Some(Duration::from_secs(60));
        sched.obs.published = Instant::now();
        finish_initial_listing(&mut sched, &mut pool, Vec::new());

        let req = proto::request::GenerationRequest {
            request_id: proto::request::RequestId(77),
            trace: 0,
            prompt_token_ids: vec![9; 32],
            multimodal_inputs: proto::request::MultimodalInputs::default(),
            sampling: proto::request::SamplingParams::default(),
            max_und_tokens: 8,
            priority: 0,
            cache: proto::request::CachePolicy {
                resume: Some(proto::request::CacheResume {
                    epoch: 1,
                    request_id: 77,
                    num_computed_tokens: recorded_tokens,
                }),
                ..proto::request::CachePolicy::default()
            },
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: Some(proto::request::Lend {
                endpoint: None,
                session: 2,
                owner: 99,
                tokens: lent_tokens,
                root: None,
            }),
            extras: Default::default(),
        };
        sched.apply(Message::AddRequest(
            proto::request::Request::Generation(Box::new(req)),
            std::num::NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));

        for _ in 0..8 {
            sched.step();
            flush_stamped(&mut sched, &stamped);
            let reqs = drain_requests(&mut pool);
            if reqs.is_empty() {
                break;
            }
            for (id, req) in reqs {
                match req {
                    Request::Attach { .. } => {
                        push_completion(&mut pool, id, Completion::Attached { slot: 0 });
                    }
                    Request::Take { .. } => {
                        push_completion(&mut pool, id, Completion::Taken { blocks: Vec::new() });
                    }
                    Request::Import { .. } => {
                        sched.control.take(hlse_core::serving::ControlInput::Pause);
                        push_completion(
                            &mut pool,
                            id,
                            Completion::Imported {
                                pages: vec![Page {
                                    arena: 0,
                                    offset: 0,
                                    bytes: PAGE,
                                }],
                            },
                        );
                    }
                    Request::Commit { .. } => {
                        push_completion(&mut pool, id, Completion::Committed);
                    }
                    _ => {}
                }
            }
        }
        sched.publish_stats_now(Instant::now());
        let mut recomputed = 0_u64;
        while let Ok(out) = out_rx.try_recv() {
            if let Output::Stats(stats) = out {
                recomputed += stats.recomputed_tokens;
            }
        }
        recomputed
    };

    // 100% of recorded KV preserved by zero-copy handoff -> 0 recomputed tokens.
    assert_eq!(run_case(16, 16), 0);
    // Partial handoff (16 preserved out of 20 recorded) -> exact 4 recomputed tail tokens.
    assert_eq!(run_case(20, 16), 4);
}

/// A shrinking drain flushes every published block cleanly and completes final `Resize(0)`, and
/// an active shrinking drain receiving an empty `Listing::Shrunk` forgets every vanished block
/// with zero spurious `Request::Evict`s before completing final `Resize(0)`.
#[test]
fn shrinking_drain_flushes_published_blocks_and_forgets_shrunk_blocks_cleanly() {
    let make_keys = |prefix: u8, count: u16| -> Vec<Key> {
        (0..count)
            .map(|i| {
                let mut bytes = [0u8; 32];
                bytes[0] = prefix;
                bytes[1] = (i >> 8) as u8;
                bytes[2] = (i & 0xFF) as u8;
                Key(bytes)
            })
            .collect()
    };

    // Part A: shrinking drain with 300 published blocks evicts all 300 and completes `Resize(0)`.
    {
        let (mut sched, mut pool, _, _) = make_scheduler();
        let keys = make_keys(0xA1, 300);
        let listing: Vec<_> = keys
            .iter()
            .map(|&k| (k, 0u8, 16u16, 0u8, 1u64, 0u64))
            .collect();
        finish_initial_listing(&mut sched, &mut pool, listing);
        assert_eq!(sched.blocks.catalogue.published().len(), 300);

        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Drain(
            MigrationCause::Drain,
            Some(Instant::now()),
            true,
            false,
            reply_tx,
        ));

        let mut evicted_keys: HashSet<Key> = HashSet::new();
        for _ in 0..16 {
            sched.step();
            for (id, req) in drain_requests(&mut pool) {
                match req {
                    Request::Evict { keys } => {
                        evicted_keys.extend(keys.iter().copied());
                        push_completion(&mut pool, id, Completion::Evicted { keys });
                    }
                    Request::SetTarget { arena: 0, bytes: 0 } => {
                        push_completion(&mut pool, id, Completion::Resized { bytes: 0 });
                    }
                    Request::List => {
                        push_completion(&mut pool, id, Completion::Listing { keys: Vec::new() });
                    }
                    _ => {}
                }
            }
            if reply_rx.try_recv().is_ok() {
                break;
            }
        }

        assert_eq!(
            evicted_keys.len(),
            300,
            "every published block must be evicted during shrinking drain"
        );
        assert!(sched.blocks.catalogue.published().is_empty());
        assert!(!sched.control.is_draining(), "drain must complete");
    }

    // Part B: shrinking drain receiving an empty `Listing::Shrunk` forgets vanished blocks with
    // zero spurious `Request::Evict`s and completes final `Resize(0)`.
    {
        let (mut sched, mut pool, _, _) = make_scheduler();
        let keys = make_keys(0xB2, 768);
        finish_initial_listing(
            &mut sched,
            &mut pool,
            keys.iter()
                .map(|&k| (k, 0u8, 16u16, 0u8, 1u64, 0u64))
                .collect(),
        );
        assert_eq!(sched.blocks.catalogue.published().len(), 768);

        // Simulate `Listing::Shrunk` dropping all 768 blocks before drain flushes.
        sched.relist_shrunk();
        sched.pair.post().unwrap();
        let list_id = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(id, req)| matches!(req, Request::List).then_some(id))
            .expect("relist_shrunk emits Request::List");
        push_completion(&mut pool, list_id, Completion::Listing { keys: Vec::new() });
        sched.step();
        let vanished: HashSet<Key> = keys.into_iter().collect();
        let relist_reqs = drain_requests(&mut pool);
        assert!(
            relist_reqs
                .iter()
                .all(|(_, req)| !matches!(req, Request::Evict { .. })),
            "vanished blocks must never receive spurious Request::Evict: {relist_reqs:?}"
        );

        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Drain(
            MigrationCause::Drain,
            Some(Instant::now()),
            true,
            false,
            reply_tx,
        ));

        let mut completed = false;
        let mut saw_final_shrink = false;
        for _ in 0..16 {
            sched.step();
            for (id, req) in drain_requests(&mut pool) {
                match req {
                    Request::Evict { keys } => {
                        assert!(
                            keys.iter().all(|k| !vanished.contains(k)),
                            "vanished blocks must never receive spurious Request::Evict"
                        );
                        push_completion(&mut pool, id, Completion::Evicted { keys });
                    }
                    Request::List => {
                        push_completion(&mut pool, id, Completion::Listing { keys: Vec::new() });
                    }
                    Request::SetTarget { arena: 0, bytes: 0 } => {
                        let is_final = sched.control.drain_shrinking().is_some();
                        if is_final {
                            saw_final_shrink = true;
                        }
                        push_completion(&mut pool, id, Completion::Resized { bytes: 0 });
                    }
                    _ => {}
                }
            }
            if reply_rx.try_recv().is_ok() {
                completed = true;
                break;
            }
        }

        assert!(sched.blocks.catalogue.published().is_empty());
        assert!(sched.blocks.evicts.vanished.is_empty());
        assert!(
            saw_final_shrink,
            "drain must enter final drain.shrinking Resize(0)"
        );
        assert!(
            completed && !sched.control.is_draining(),
            "shrinking drain must complete cleanly after shrunk relist"
        );
    }
}

/// A large burst of unsolicited `Completion::Freed` pages (6,000 pages across 12 batches)
/// immediately followed by `Completion::Resized { bytes: 0 }` during a shrinking drain applies
/// directly into the native `Slabs` allocator in strict FIFO order within a single `step()`,
/// completing the drain without artificial wave slicing.
#[test]
fn bulk_completion_freed_applies_natively_in_one_step_and_completes_drain() {
    let (mut sched, mut pool, _, _) = make_scheduler();
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Drain(
        MigrationCause::Drain,
        Some(Instant::now()),
        true,
        false,
        reply_tx,
    ));
    sched.step();
    let resize_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, r)| matches!(r, Request::SetTarget { arena: 0, bytes: 0 }).then_some(id))
        .expect("shrinking drain submits final Resize(0)");

    const TOTAL_FREED: usize = 6_000;
    const BATCH: usize = 500;
    for chunk_idx in 0..(TOTAL_FREED / BATCH) {
        let base = (chunk_idx * BATCH) as u64;
        let pages: Vec<Page> = (0..BATCH as u64)
            .map(|i| Page {
                arena: 0,
                offset: (base + i) * PAGE,
                bytes: PAGE,
            })
            .collect();
        push_completion(&mut pool, RequestId(0), Completion::Freed { pages });
    }
    push_completion(&mut pool, resize_id, Completion::Resized { bytes: 0 });

    sched.step();
    assert!(
        reply_rx.try_recv().is_ok(),
        "6,000 freed pages + Resized(0) should apply directly in one native step and complete drain"
    );
    assert!(!sched.control.is_draining());
}

/// Regression for atomic `Completion::Shortage { rollback_pages }`: when the buffer pool reports a
/// shortage carrying rolled-back pages, `Scheduler::step` must both deallocate those pages in the
/// scheduler's allocator and forward `Completion::Freed` to the executor in the same completion.
#[test]
fn shortage_rollback_pages_deallocates_and_forwards_freed_to_executor() {
    let (mut sched, mut pool, _, mapped) = make_scheduler();
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    // Simulate an upcall allocation placing one page in arena 0 so the allocator tracks it.
    let page = Page {
        arena: 0,
        offset: 0,
        bytes: PAGE,
    };
    push_completion(
        &mut pool,
        RequestId(0),
        Completion::Upcall {
            question: 1,
            migrate: false,
            arena: Some(0),
            demands: Vec::new(),
            held: Some(vec![page]),
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);
    mapped.lock().unwrap().clear();

    assert_eq!(
        sched
            .allocator
            .tail_pages_past_bound(0, 0)
            .get(&PAGE)
            .copied(),
        Some(1),
        "held page must be tracked before Shortage rollback"
    );

    // Submit a real `Attach` + `Grow` so the pool's `Completion::Shortage` answers a solicited
    // `RequestId` (`!= 0`), exercising both `Pair::map` (`Completion::Freed` to executor) and
    // `Scheduler::dispatch_completion` (`handle_freed` to scheduler allocator).
    let owner = OwnerId(1);
    sched.pair.submit(Request::Attach {
        owner,
        group: GroupId(0),
    });
    sched
        .pair
        .submit_grows(GroupId(0), 1, vec![(owner, vec![(0, 16)])]);
    sched.pair.post().unwrap();
    let grow_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| matches!(req, Request::Grow { .. }).then_some(id))
        .expect("Grow submitted");

    // Deliver `Completion::Shortage` carrying `rollback_pages: vec![page]`.
    push_completion(
        &mut pool,
        grow_id,
        Completion::Shortage {
            owner: Some(owner),
            rollback_pages: vec![page],
        },
    );
    sched.step();

    let forwarded = mapped.lock().unwrap().clone();
    assert!(
        forwarded
            .iter()
            .any(|c| matches!(c, Completion::Freed { pages } if pages == &vec![page])),
        "atomic Shortage rollback_pages must forward Completion::Freed to executor: {forwarded:?}"
    );
    assert!(
        sched.allocator.tail_pages_past_bound(0, 0).is_empty(),
        "atomic Shortage rollback_pages must deallocate pages in scheduler allocator"
    );
}

/// Helper that drives pool `Attach`/`Take`/`Grow` requests for active requests in a dual-arena
/// scheduler until a batch is submitted or `rounds` elapse, returning any `Request::Lend` owner
/// ids observed along the way.
fn pump_pool_for_transfer(
    sched: &mut Scheduler,
    pool: &mut QueuePair,
    stamped: &Arc<Mutex<Vec<Request>>>,
    rounds: usize,
) -> Vec<OwnerId> {
    let mut lent = Vec::new();
    for _ in 0..rounds {
        sched.step();
        flush_stamped(sched, stamped);
        let reqs = drain_requests(pool);
        if reqs.is_empty() {
            break;
        }
        for (id, req) in reqs {
            match req {
                Request::Attach { .. } => {
                    push_completion(pool, id, Completion::Attached { slot: 0 });
                }
                Request::Take { .. } => {
                    push_completion(pool, id, Completion::Taken { blocks: Vec::new() });
                }
                Request::Grow { items, .. } => {
                    for (owner, reaches) in items {
                        let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                        push_completion(
                            pool,
                            id,
                            Completion::Place {
                                owner,
                                through,
                                blocks: Vec::new(),
                            },
                        );
                    }
                }
                Request::Commit { .. } => {
                    push_completion(pool, id, Completion::Committed);
                }
                Request::Lend { owner, .. } => {
                    lent.push(owner);
                    push_completion(pool, id, Completion::Done);
                }
                Request::Release { .. } | Request::Detach { .. } => {
                    push_completion(pool, id, Completion::Done);
                }
                _ => {}
            }
        }
    }
    lent
}

fn gen_req(id: u64, prompt_len: usize, transfer: bool) -> proto::request::Request {
    proto::request::Request::Generation(Box::new(proto::request::GenerationRequest {
        request_id: proto::request::RequestId(id),
        trace: 0,
        prompt_token_ids: vec![7; prompt_len],
        multimodal_inputs: proto::request::MultimodalInputs::default(),
        sampling: proto::request::SamplingParams::default(),
        max_und_tokens: 16,
        priority: 0,
        cache: proto::request::CachePolicy::default(),
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer,
        lend: None,
        extras: Default::default(),
    }))
}

fn complete_batch_with_token(batch: ScheduleOutput, committed: u32, token: u32) -> Message {
    let calls = batch
        .requests
        .iter()
        .map(|_| crate::batch::CallOutput {
            status: crate::batch::CallStatus::Ok,
            error_code: None,
            error_message: None,
            tokens: vec![token],
            committed,
            token_logprobs: Vec::new(),
            prompt_logprobs: Vec::new(),
            media_output: None,
        })
        .collect();
    Message::Output(
        batch,
        Ok(BatchOutput {
            calls,
            timing: TimingCounters::default(),
            forward_stats: None,
        }),
    )
}

/// Builds a CPU scheduler with full prefill + decode buckets and a handoff transport so
/// `SetTransfer` tests drive real prefill/decode batches and `Input::Lend` completions cleanly.
fn make_transfer_scheduler() -> DualSchedulerFixture {
    transfer_scheduler(false)
}

/// [`make_transfer_scheduler`] over a KV region of its own (`dual = false`), or over a dual
/// arena whose writable half (`kv-rw`, the class's first region, where every page of a request is
/// placed) and read-only half (`kv-ro`) take 64 units each (`dual = true`).
fn transfer_scheduler(dual: bool) -> DualSchedulerFixture {
    let mut pool = QueuePair::create(1 << 20, 1).unwrap();
    let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
    let mut scratch = Vec::new();
    while pool.next_request(&mut scratch).unwrap() {}
    let group_id = GroupId(0);
    let kv = |name: &str| Region {
        name: name.to_owned(),
        tier: Medium::Device,
        space: "kv".to_owned(),
        unit_bytes: PAGE,
        part_bytes: PAGE,
        reserved: 0,
        units: 64,
        limit: 128,
        segments: Vec::new(),
        memory: String::new(),
    };
    let slots = Region {
        name: "slots 1".to_owned(),
        tier: Medium::Device,
        space: "slots 1".to_owned(),
        unit_bytes: 256,
        part_bytes: 256,
        reserved: 0,
        units: 4,
        limit: 4,
        segments: Vec::new(),
        memory: String::new(),
    };
    let (regions, kv_regions, opened_regions, limits) = if dual {
        (
            vec![kv("kv-rw"), kv("kv-ro"), slots],
            vec![0, 1],
            vec![(0, 64), (1, 64), (2, 4)],
            vec![128, 128, 4],
        )
    } else {
        (
            vec![kv("kv-rw"), slots],
            vec![0],
            vec![(0, 64), (1, 4)],
            vec![128, 4],
        )
    };
    let layout = Open {
        oldest: runtime::VERSIONS.oldest(),
        newest: Some(runtime::VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions,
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
        groups: vec![Group {
            id: group_id,
            memory: "memory".to_owned(),
            slots: 16,
            regions: vec![kv_regions, Vec::new()],
            receives: Vec::new(),
            parts: Vec::new(),
        }],
        schedulers: vec![vec![group_id]],
    };
    let opened = Opened {
        segments: vec![Segments::default(); opened_regions.len()],
        regions: opened_regions,
        limits,
        registers: vec![Registers { completed: vec![0] }],
        session: 1,
        version: Some(runtime::VERSIONS.newest()),
        transports: vec![storage::runtime::TransportCode(1)],
    };

    let mut cap = capacity();
    cap.call_window = 1;
    cap.kv_cache = Some(proto::config::KvCacheConfig {
        block_size: std::num::NonZeroU32::new(16),
        host_tier: false,
        ..proto::config::KvCacheConfig::default()
    });
    cap.cache_groups = vec![(hlse_core::contexts::ContextDecl::append(), 16)];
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
        1,
        BTreeMap::new(),
    )
    .remove(0);

    let (out_tx, out_rx) = crossbeam_channel::unbounded();
    let executor = RecordingExecutor::default();
    let stamped = Arc::clone(&executor.stamped);
    let mapped = Arc::clone(&executor.mapped);
    let submitted = Arc::clone(&executor.submitted);
    let sched = Scheduler::new(
        SchedulerConfig::default(),
        GenerationLimits {
            features: proto::request::GenerationFeatures::UNDERSTANDING,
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
    .expect("transfer test scheduler builds on CPU");
    DualSchedulerFixture {
        sched,
        pool,
        outputs: out_rx,
        stamped,
        mapped,
        submitted,
    }
}

/// `Message::SetTransfer` with `handoff` triggers `Input::Lend` cleanly for both:
/// 1. an active `gen > 0` decode currently idle in `Serving` (`in_flight == 0`), lending
///    immediately and emitting `Event::Migratable { cause: Handoff }` with zero `Serving` refusals;
/// 2. an active `gen > 0` decode with a step in flight (`in_flight > 0`), letting the in-flight
///    step finish cleanly and lending immediately at the next step boundary with zero extra steps.
#[test]
fn set_transfer_handoff_lends_idle_and_in_flight_decodes_with_zero_refusals() {
    let DualSchedulerFixture {
        mut sched,
        mut pool,
        outputs: out_rx,
        submitted,
        stamped,
        ..
    } = make_transfer_scheduler();
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    // --- Part 1: Idle `gen > 0` decode (`in_flight == 0`) lends immediately on `SetTransfer`. ---
    let idle_id = proto::request::RequestId(101);
    sched.apply(Message::AddRequest(
        gen_req(idle_id.0, 16, false),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    let _ = pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 8);
    let prefill_batch = submitted
        .lock()
        .unwrap()
        .pop()
        .expect("prefill batch submitted");
    // Pause before finishing the prefill so no follow-up decode batch launches automatically;
    // the request finishes with `gen = 1, in_flight = 0` and sits idle in `Serving`.
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    sched.apply(complete_batch_with_token(prefill_batch, 16, 42));
    let lent_before = pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 4);
    assert!(lent_before.is_empty(), "must not lend while transfer=false");
    let view = sched
        .serving
        .view(idle_id)
        .expect("idle request running in Serving");
    assert_eq!(view.generated, 1);
    assert_eq!(view.in_flight, 0);

    let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::SetTransfer {
        handoff: vec![idle_id],
        keep: Vec::new(),
        reply: reply_tx,
    });
    reply_rx
        .recv()
        .expect("SetTransfer reply delivered immediately");
    let lent_after = pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 6);
    assert_eq!(
        lent_after.len(),
        1,
        "idle gen>0 decode must issue Request::Lend immediately upon SetTransfer(handoff)"
    );
    let mut saw_handoff_event = false;
    while let Ok(out) = out_rx.try_recv() {
        if let Output::Events(events) = out {
            for (id, ev) in events {
                if id == idle_id
                    && matches!(
                        ev,
                        proto::request::Event::Migratable {
                            cause: MigrationCause::Handoff,
                            lend: Some(_),
                            ..
                        }
                    )
                {
                    saw_handoff_event = true;
                }
            }
        }
    }
    assert!(
        saw_handoff_event,
        "completed Request::Lend must emit Event::Migratable(Handoff) with Lend payload"
    );

    // --- Part 2: In-flight `gen > 0` decode (`in_flight > 0`) lends on step completion. ---
    sched.control.take(hlse_core::serving::ControlInput::Resume);
    let busy_id = proto::request::RequestId(102);
    sched.apply(Message::AddRequest(
        gen_req(busy_id.0, 16, false),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    let _ = pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 8);
    let prefill2 = submitted
        .lock()
        .unwrap()
        .pop()
        .expect("second prefill batch");
    sched.apply(complete_batch_with_token(prefill2, 16, 43));
    let _ = pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 8);
    let decode_in_flight = submitted
        .lock()
        .unwrap()
        .pop()
        .expect("decode batch in flight");
    let busy_view = sched
        .serving
        .view(busy_id)
        .expect("busy request running in Serving");
    assert_eq!(busy_view.generated, 1);
    assert!(busy_view.in_flight > 0, "decode step must be in flight");

    let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::SetTransfer {
        handoff: vec![busy_id],
        keep: Vec::new(),
        reply: reply_tx,
    });
    reply_rx.recv().expect("SetTransfer reply delivered");
    let lent_mid_step = pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 4);
    assert!(
        lent_mid_step.is_empty(),
        "must not lend while decode batch is still in flight"
    );

    // Finishing the in-flight decode step triggers `hands_off()` immediately with no extra batch.
    sched.apply(complete_batch_with_token(decode_in_flight, 1, 44));
    let lent_on_boundary = pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 6);
    assert_eq!(
        lent_on_boundary.len(),
        1,
        "in-flight decode must lend immediately at its step boundary"
    );
    assert!(
        submitted.lock().unwrap().is_empty(),
        "no further decode batch may launch after transfer=true"
    );
}

/// `Message::SetTransfer` handles in-flight `gen == 0` prefills in both directions:
/// 1. `handoff` marks a `transfer = false` in-flight prefill as `transfer = true` so it lends
///    automatically upon sampling its first token;
/// 2. `keep` marks a `transfer = true` in-flight prefill as `transfer = false` (and releases any
///    transfer hold) so it continues decoding locally with zero `Request::Lend`.
#[test]
fn set_transfer_marks_in_flight_prefill_for_first_token_lend_and_keep_cancels_transfer() {
    let DualSchedulerFixture {
        mut sched,
        mut pool,
        submitted,
        stamped,
        ..
    } = make_transfer_scheduler();
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    // 1. In-flight prefill (`gen == 0`, initially `transfer = false`) marked `handoff` lends at
    //    its first token.
    let prefill_handoff_id = proto::request::RequestId(201);
    sched.apply(Message::AddRequest(
        gen_req(prefill_handoff_id.0, 16, false),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    let _ = pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 8);
    let prefill_batch = submitted
        .lock()
        .unwrap()
        .pop()
        .expect("in-flight prefill batch");
    let view = sched.serving.view(prefill_handoff_id).unwrap();
    assert_eq!(view.generated, 0);
    assert!(view.in_flight > 0);

    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::SetTransfer {
        handoff: vec![prefill_handoff_id],
        keep: Vec::new(),
        reply: tx,
    });
    rx.recv().unwrap();

    sched.apply(complete_batch_with_token(prefill_batch, 16, 51));
    let lent = pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 6);
    assert_eq!(
        lent.len(),
        1,
        "gen==0 in-flight prefill marked handoff must lend immediately upon first token"
    );
    assert!(
        submitted.lock().unwrap().is_empty(),
        "must not launch a local decode step after lending at first token"
    );

    // 2. In-flight prefill (`gen == 0`, initially `transfer = true`) marked `keep` stays resident
    //    and launches local decode steps after its first token with zero `Request::Lend`.
    let prefill_keep_id = proto::request::RequestId(202);
    sched.apply(Message::AddRequest(
        gen_req(prefill_keep_id.0, 16, true),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    let _ = pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 8);
    let prefill_batch2 = submitted
        .lock()
        .unwrap()
        .pop()
        .expect("second in-flight prefill batch");

    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::SetTransfer {
        handoff: Vec::new(),
        keep: vec![prefill_keep_id],
        reply: tx,
    });
    rx.recv().unwrap();

    sched.apply(complete_batch_with_token(prefill_batch2, 16, 52));
    let lent_keep = pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 8);
    assert!(
        lent_keep.is_empty(),
        "gen==0 in-flight prefill flipped to keep must NOT lend after first token"
    );
    assert!(
        !submitted.lock().unwrap().is_empty(),
        "kept request must continue launching local decode steps"
    );
}

/// A scheduler of one worker group of 8 request slots over a KV region of 64 units (region 0)
/// and the group's `slots` region (region 1, 256 bytes a row), which opens with `slot_rows`
/// rows; with its pool's end of the queue pair, its outputs and the requests its executor
/// stamped. The initial listing is answered.
fn make_slot_region_scheduler(
    slot_rows: u32,
) -> (
    Scheduler,
    QueuePair,
    Receiver<Output>,
    Arc<Mutex<Vec<Request>>>,
) {
    let mut pool = QueuePair::create(1 << 20, 1).unwrap();
    let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
    let mut scratch = Vec::new();
    while pool.next_request(&mut scratch).unwrap() {}

    let group_id = GroupId(0);
    let layout = Open {
        oldest: runtime::VERSIONS.oldest(),
        newest: Some(runtime::VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: vec![
            Region {
                name: "kv".to_owned(),
                tier: Medium::Device,
                space: "kv".to_owned(),
                unit_bytes: PAGE,
                part_bytes: PAGE,
                reserved: 0,
                units: 64,
                limit: 64,
                segments: Vec::new(),
                memory: String::new(),
            },
            Region {
                name: "slots 1".to_owned(),
                tier: Medium::Device,
                space: "slots 1".to_owned(),
                unit_bytes: 256,
                part_bytes: 256,
                reserved: 1,
                units: slot_rows,
                limit: 9,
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
        groups: vec![Group {
            id: group_id,
            memory: "memory".to_owned(),
            slots: 1,
            regions: vec![vec![0], Vec::new()],
            receives: Vec::new(),
            parts: Vec::new(),
        }],
        schedulers: vec![vec![group_id]],
    };
    let opened = Opened {
        regions: vec![(0, 64), (1, slot_rows)],
        segments: vec![Segments::default(), Segments::default()],
        limits: vec![64, 9],
        registers: vec![Registers { completed: vec![0] }],
        session: 1,
        version: Some(runtime::VERSIONS.newest()),
        transports: Vec::new(),
    };
    let mut cap = capacity();
    cap.slots = 8;
    cap.kv_cache = Some(proto::config::KvCacheConfig::default());
    cap.functions.insert("prefill".to_owned(), 64);
    cap.buckets = CapturedShapes::from(vec![Shape {
        function: Cow::Borrowed("prefill"),
        mode: StepMode::default(),
        rows: 8,
        tokens: 128,
        extent: BatchExtent::None,
    }]);
    let group_cfg = WorkerGroupConfig::data_parallel(
        &["localhost".to_owned()],
        DeviceKind::Cpu,
        1,
        1,
        2,
        BTreeMap::new(),
    )
    .remove(0);
    let executor = RecordingExecutor::default();
    let stamped = Arc::clone(&executor.stamped);
    let (out_tx, out_rx) = crossbeam_channel::unbounded();
    let mut sched = Scheduler::new(
        SchedulerConfig::default(),
        GenerationLimits::default(),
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
    .unwrap();
    sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    (sched, pool, out_rx, stamped)
}

/// Behavioral test for off-hotpath step-page slot gating: when `group.slots` has 0 mapped slots
/// (e.g. step pages could not be pre-mapped), the scheduler refuses to admit or schedule batches
/// onto unmapped slots; resizing `group.slots` upward via `Message::Resize` updates
/// `WorkerGroup::mapped_slots` and admits exactly up to the mapped slot bound.
#[test]
fn mapped_slots_gates_admission_and_resumes_after_slot_region_resize() {
    let (mut sched, mut pool, out_rx, _) = make_slot_region_scheduler(0);

    let make_req = |id: u64| proto::request::GenerationRequest {
        request_id: proto::request::RequestId(id),
        trace: 0,
        prompt_token_ids: vec![1u32; 16],
        multimodal_inputs: proto::request::MultimodalInputs::default(),
        sampling: proto::request::SamplingParams::default(),
        max_und_tokens: 4,
        priority: 0,
        cache: proto::request::CachePolicy::default(),
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: None,
        extras: Default::default(),
    };

    // With 0 pre-mapped step slots (`opened.regions[1] == (1, 0)`), all 3 arrivals stay queued.
    assert_eq!(sched.slots(0), 0);
    for id in 1..=3 {
        sched.apply(Message::AddRequest(
            proto::request::Request::Generation(Box::new(make_req(id))),
            std::num::NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
    }
    sched.step();
    let attaches_zero: usize = drain_requests(&mut pool)
        .into_iter()
        .filter(|(_, r)| matches!(r, Request::Attach { .. }))
        .count();
    assert_eq!(
        attaches_zero, 0,
        "zero mapped step slots must prevent admitting or attaching any request"
    );
    assert_eq!(
        sched.requests.waiting.len(),
        3,
        "outputs={:?}",
        out_rx.try_iter().collect::<Vec<_>>()
    );

    // Resize slot region 1 to 2 mapped slots: scheduler admits exactly 2 requests and keeps 1 queued.
    let (tx2, rx2) = crossbeam_channel::bounded(1);
    sched.apply(Message::Resize(1, 2, tx2));
    sched.step();
    for (id, req) in drain_requests(&mut pool) {
        if let Request::SetTarget { arena: 1, bytes } = req {
            assert_eq!(bytes, 2 * 256);
            push_completion(&mut pool, id, Completion::Resized { bytes });
        }
    }
    sched.step();
    assert_eq!(rx2.try_recv(), Ok(2));
    assert_eq!(sched.slots(0), 2);
    let attaches_two: usize = drain_requests(&mut pool)
        .into_iter()
        .filter(|(_, r)| matches!(r, Request::Attach { .. }))
        .count();
    assert_eq!(attaches_two, 2);
    assert_eq!(sched.requests.waiting.len(), 1);

    // Resize slot region 1 to 4 mapped slots: the 3rd waiting request is admitted immediately.
    let (tx4, rx4) = crossbeam_channel::bounded(1);
    sched.apply(Message::Resize(1, 4, tx4));
    sched.step();
    for (id, req) in drain_requests(&mut pool) {
        if let Request::SetTarget { arena: 1, bytes } = req {
            assert_eq!(bytes, 4 * 256);
            push_completion(&mut pool, id, Completion::Resized { bytes });
        }
    }
    sched.step();
    assert_eq!(rx4.try_recv(), Ok(4));
    assert_eq!(sched.slots(0), 4);
    let attaches_third: usize = drain_requests(&mut pool)
        .into_iter()
        .filter(|(_, r)| matches!(r, Request::Attach { .. }))
        .count();
    assert_eq!(attaches_third, 1);
    assert!(sched.requests.waiting.is_empty());
}

/// Behavioral test for User Ruling (`HANDOFF.md:1500`): proactive page relief (`Scheduler::refill`)
/// uses the exact page demand of currently scheduled batches (`exec.growing` / `exec.launched`),
/// NEVER estimating future demand from `group.config.queue_depth` or unscheduled waiting queues.
#[test]
fn proactive_refill_uses_exact_scheduled_batch_demand_independent_of_queue_depth() {
    let run_case = |queue_depth: usize| -> (usize, usize, usize) {
        let (mut sched, mut pool, outputs) = make_dual_scheduler(512, 512);
        sched.groups[0].config.queue_depth = queue_depth;
        sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
        sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;

        let cold_keys: Vec<Key> = (1..=16u8).map(|i| Key([i; 32])).collect();
        finish_initial_listing(
            &mut sched,
            &mut pool,
            cold_keys.iter().map(|&k| (k, 0, 16, 1, 1, 0)).collect(),
        );
        let _ = drain_requests(&mut pool);

        // Fill `kv_ro` (`arena 1`, 512 pages) completely so any publish demand triggers LRU eviction.
        let ro_full: Vec<Page> = (0..512u64)
            .map(|i| Page {
                arena: 1,
                offset: i * PAGE,
                bytes: PAGE,
            })
            .collect();
        push_completion(
            &mut pool,
            RequestId(0),
            Completion::Upcall {
                question: 1,
                migrate: false,
                arena: Some(1),
                demands: Vec::new(),
                held: Some(ro_full),
            },
        );
        sched.control.take(hlse_core::serving::ControlInput::Pause);
        sched.step();
        sched.control.take(hlse_core::serving::ControlInput::Resume);
        let _ = drain_requests(&mut pool);
        // `kv_rw` cannot give `kv_ro` a segment, so `kv_ro` recycles its own cached blocks.
        pin_writable_donor(&mut sched, &outputs);
        let _ = drain_requests(&mut pool);

        // (A) Waiting requests with NO scheduled batch must trigger ZERO proactive eviction,
        //     regardless of `queue_depth`.
        let make_req =
            |id: u64, prompt_len: usize, write: bool| proto::request::GenerationRequest {
                request_id: proto::request::RequestId(id),
                trace: 0,
                prompt_token_ids: vec![id as u32; prompt_len],
                multimodal_inputs: proto::request::MultimodalInputs::default(),
                sampling: proto::request::SamplingParams::default(),
                max_und_tokens: 4,
                priority: 0,
                cache: proto::request::CachePolicy {
                    read: false,
                    write,
                    ..Default::default()
                },
                generated_token_ids: Vec::new(),
                adapter: 0,
                transfer: false,
                lend: None,
                extras: Default::default(),
            };
        sched.apply(Message::AddRequest(
            proto::request::Request::Generation(Box::new(make_req(1, 32, true))),
            std::num::NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
        sched.refill();
        sched.flush_evicts();
        sched.pair.post().unwrap();
        let evicts_while_waiting: usize = drain_requests(&mut pool)
            .into_iter()
            .filter_map(|(_, r)| match r {
                Request::Evict { keys } => Some(keys.len()),
                _ => None,
            })
            .sum();

        // (B) Admit and schedule an exact 2-block writing batch (`[0, 32)`, `block_size = 16`):
        //     `refill()` must evict EXACTLY 2 blocks from `kv_ro`, completely independent of
        //     `queue_depth` (1 vs 16).
        sched.admit();
        sched.control.take(hlse_core::serving::ControlInput::Pause);
        sched.step();
        for (id, r) in drain_requests(&mut pool) {
            if matches!(r, Request::Attach { .. }) {
                push_completion(&mut pool, id, Completion::Attached { slot: 1 });
            }
        }
        sched.step();
        sched.control.take(hlse_core::serving::ControlInput::Resume);
        sched.dispatch();
        sched.pair.post().unwrap();
        let (batch1_grow, batch1_owner) = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(id, r)| match r {
                Request::Grow { items, .. } => Some((id, items[0].0)),
                _ => None,
            })
            .expect("batch 1 Request::Grow");
        assert_eq!(sched.scheduled_grow_blocks(0, 0), 2);
        assert_eq!(sched.scheduled_publish_blocks(0, 0), 2);

        sched.refill();
        sched.flush_evicts();
        sched.pair.post().unwrap();
        let evicts_for_two_block_batch: usize = drain_requests(&mut pool)
            .into_iter()
            .filter_map(|(_, r)| match r {
                Request::Evict { keys } => Some(keys.len()),
                _ => None,
            })
            .sum();

        // (C) Resolve batch 1 and schedule a combined 2-row batch (`req 1` with 2 blocks `write =
        //     true` + `req 2` with 1 block `write = false`): `scheduled_grow_blocks` equals exact
        //     3 blocks while `scheduled_publish_blocks` stays at exact 2 blocks for both
        //     `queue_depth = 1` and `queue_depth = 16`.
        push_completion(
            &mut pool,
            batch1_grow,
            Completion::Shortage {
                owner: Some(batch1_owner),
                rollback_pages: Vec::new(),
            },
        );
        sched.control.take(hlse_core::serving::ControlInput::Pause);
        sched.step();
        sched.apply(Message::AddRequest(
            proto::request::Request::Generation(Box::new(make_req(2, 16, false))),
            std::num::NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
        sched.control.take(hlse_core::serving::ControlInput::Resume);
        sched.admit();
        sched.control.take(hlse_core::serving::ControlInput::Pause);
        sched.step();
        for (id, r) in drain_requests(&mut pool) {
            if matches!(r, Request::Attach { .. }) {
                push_completion(&mut pool, id, Completion::Attached { slot: 2 });
            }
        }
        sched.step();
        sched.control.take(hlse_core::serving::ControlInput::Resume);
        sched.dispatch();
        let _ = drain_requests(&mut pool);
        let grow_total = sched.scheduled_grow_blocks(0, 0) as usize;
        assert_eq!(sched.scheduled_publish_blocks(0, 0), 2);

        (evicts_while_waiting, evicts_for_two_block_batch, grow_total)
    };

    let (wait_d1, batch_d1, grow_d1) = run_case(1);
    let (wait_d16, batch_d16, grow_d16) = run_case(16);

    assert_eq!(
        wait_d1, 0,
        "waiting request with no scheduled batch must evict 0"
    );
    assert_eq!(
        wait_d16, 0,
        "waiting request with queue_depth=16 must also evict 0"
    );
    assert_eq!(
        batch_d1, 2,
        "exact 2-block scheduled batch must evict exactly 2 blocks"
    );
    assert_eq!(
        batch_d16, batch_d1,
        "proactive refill count must be 100% invariant to queue_depth (1 vs 16)"
    );
    assert_eq!(grow_d1, 3);
    assert_eq!(grow_d16, 3);
}

/// Cross-replica P/D streaming follow:
/// 1. Short prompts that fit within `chunked_prefill_size` skip follow (zero Attach/Import).
/// 2. Multi-chunk prompts attach a holder and submit one `Request::Import { follow: true }`.
/// 3. Incremental `Completion::Followed { blocks, done: false }` and terminal `done: true` mount
///    each landed block into `entry.held`.
/// 4. When the continuation arrives with a cross-host `Lend`, it adopts the follower holder and
///    its final `Request::Import { follow: false }` requests ONLY the unfollowed tail block.
#[test]
fn cross_replica_streaming_follow_streams_blocks_and_continuation_imports_only_tail() {
    let (mut sched, mut pool, _) = make_dual_scheduler(8, 8);
    sched
        .handoff
        .transports
        .push(storage::runtime::TransportCode(1));
    sched.policy.config.chunked_prefill_size = std::num::NonZeroUsize::new(32);
    sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
    sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
    finish_initial_listing(&mut sched, &mut pool, Vec::new());
    let _ = drain_requests(&mut pool);

    // 1. Short prompt (32 tokens <= chunked_prefill_size 32) must NOT start follow.
    sched.apply(Message::Follow(FollowRequest {
        endpoint: Some("10.0.0.1:9000".to_owned()),
        session: 5,
        owner: OwnerId(101),
        prompt_tokens: 32,
        trace: 0,
    }));
    sched.step();
    assert!(
        drain_requests(&mut pool).is_empty(),
        "single-chunk prompt must skip streaming follow"
    );

    // 2. Multi-chunk prompt (64 tokens = 4 full blocks > chunk 32) starts streaming follow.
    sched.apply(Message::Follow(FollowRequest {
        endpoint: Some("10.0.0.1:9000".to_owned()),
        session: 5,
        owner: OwnerId(202),
        prompt_tokens: 64,
        trace: 77,
    }));
    sched.step();
    let reqs = drain_requests(&mut pool);
    let mut holder_owner = None;
    let mut follow_req_id = None;
    for (id, req) in reqs {
        match req {
            Request::Attach { owner, .. } => {
                holder_owner = Some(owner);
                push_completion(&mut pool, id, Completion::Attached { slot: 1 });
            }
            Request::Import {
                owner,
                tables,
                lender,
                follow,
                ..
            } => {
                assert!(follow, "cross-replica follow must submit follow: true");
                assert_eq!(tables, vec![(0, 0, 4)]);
                assert_eq!(lender.endpoint.as_deref(), Some("10.0.0.1:9000"));
                assert_eq!(lender.session, 5);
                assert_eq!(lender.owner, OwnerId(202));
                holder_owner = Some(owner);
                follow_req_id = Some(id);
            }
            other => panic!("unexpected follow request: {other:?}"),
        }
    }
    let holder_owner = holder_owner.expect("holder attached");
    let follow_req_id = follow_req_id.expect("follow import submitted");
    sched.step();

    // 3. Deliver blocks 0..2 incrementally (`done: false`), then block 2 (`done: true`).
    push_completion(
        &mut pool,
        follow_req_id,
        Completion::Followed {
            blocks: vec![(0, 0), (0, 1)],
            pages: vec![
                Page {
                    arena: 0,
                    offset: 0,
                    bytes: PAGE,
                },
                Page {
                    arena: 0,
                    offset: PAGE,
                    bytes: PAGE,
                },
            ],
            done: false,
        },
    );
    sched.step();
    assert!(sched.handoff.imports[&holder_owner].is_follow_active());
    assert_eq!(sched.handoff.imports[&holder_owner].held.len(), 2);

    push_completion(
        &mut pool,
        follow_req_id,
        Completion::Followed {
            blocks: vec![(0, 2)],
            pages: vec![Page {
                arena: 0,
                offset: 2 * PAGE,
                bytes: PAGE,
            }],
            done: true,
        },
    );
    sched.step();
    assert!(!sched.handoff.imports[&holder_owner].is_follow_active());
    assert_eq!(sched.handoff.imports[&holder_owner].held.len(), 3);

    // 4. Cross-host continuation arrives covering 60 lent tokens (blocks 0..4): adopts the
    //    follower holder (`holder_owner`) and imports ONLY the unfollowed tail block `(0, 3, 1)`!
    let cont = proto::request::GenerationRequest {
        request_id: proto::request::RequestId(9),
        trace: 77,
        prompt_token_ids: vec![1; 64],
        multimodal_inputs: proto::request::MultimodalInputs::default(),
        sampling: proto::request::SamplingParams::default(),
        max_und_tokens: 8,
        priority: 0,
        cache: proto::request::CachePolicy::default(),
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: Some(proto::request::Lend {
            endpoint: Some("10.0.0.1:9000".to_owned()),
            session: 5,
            owner: 202,
            tokens: 60,
            root: Some(sched.lend_root(0)),
        }),
        extras: Default::default(),
    };
    sched.apply(Message::AddRequest(
        proto::request::Request::Generation(Box::new(cont)),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    sched.step();

    let final_reqs = drain_requests(&mut pool);
    let final_import = final_reqs.iter().find_map(|(_, req)| match req {
        Request::Import {
            owner,
            tables,
            follow,
            ..
        } => Some((*owner, tables.clone(), *follow)),
        _ => None,
    });
    assert_eq!(
        final_import,
        Some((holder_owner, vec![(0, 3, 1)], false)),
        "final handoff Import must reuse adopted follower owner and transfer ONLY unfollowed tail block 3"
    );
}

/// Target shortage on streaming follow abandons the follower, detaches its holder, marks the lender
/// non-refollowable (`noFollow`), and lets the continuation fall back cleanly to final `Import`.
#[test]
fn streaming_follow_shortage_abandons_and_marks_non_refollowable() {
    let (mut sched, mut pool, _, stamped) = make_dual_scheduler_stamped(8, 8);
    sched
        .handoff
        .transports
        .push(storage::runtime::TransportCode(1));
    sched.policy.config.chunked_prefill_size = std::num::NonZeroUsize::new(32);
    sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
    sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
    finish_initial_listing(&mut sched, &mut pool, Vec::new());
    let _ = drain_requests(&mut pool);

    let follow_req = FollowRequest {
        endpoint: Some("10.0.0.2:9000".to_owned()),
        session: 8,
        owner: OwnerId(303),
        prompt_tokens: 64,
        trace: 0,
    };
    sched.apply(Message::Follow(follow_req.clone()));
    sched.step();
    let reqs = drain_requests(&mut pool);
    let mut holder_owner = None;
    let mut follow_id = None;
    for (id, req) in reqs {
        match req {
            Request::Attach { owner, .. } => {
                holder_owner = Some(owner);
                push_completion(&mut pool, id, Completion::Attached { slot: 1 });
            }
            Request::Import { follow: true, .. } => {
                follow_id = Some(id);
            }
            _ => {}
        }
    }
    let holder_owner = holder_owner.expect("holder attached");
    let follow_id = follow_id.expect("follow submitted");

    // Pool reports Shortage -> follower must be abandoned, detached, and marked non-refollowable.
    push_completion(
        &mut pool,
        follow_id,
        Completion::Shortage {
            owner: Some(holder_owner),
            rollback_pages: Vec::new(),
        },
    );
    sched.step();
    flush_stamped(&mut sched, &stamped);
    assert!(!sched.handoff.has_holders());
    let after_short = drain_requests(&mut pool);
    assert!(
        after_short
            .iter()
            .any(|(_, req)| matches!(req, Request::Detach { owner, .. } if *owner == holder_owner)),
        "abandoned follower must submit Request::Detach"
    );

    // Re-sending the same `Message::Follow` must be ignored (`noFollow = true`).
    sched.apply(Message::Follow(follow_req));
    sched.step();
    assert!(
        drain_requests(&mut pool).is_empty(),
        "abandoned lender must never be re-followed"
    );
}

/// `Message::CancelFollow` detaches an active follower holder cleanly and leaves zero holders.
#[test]
fn cancel_follow_detaches_holder_and_leaves_zero_holders() {
    let (mut sched, mut pool, _, stamped) = make_dual_scheduler_stamped(8, 8);
    sched
        .handoff
        .transports
        .push(storage::runtime::TransportCode(1));
    sched.policy.config.chunked_prefill_size = std::num::NonZeroUsize::new(32);
    sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
    sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
    finish_initial_listing(&mut sched, &mut pool, Vec::new());
    let _ = drain_requests(&mut pool);

    sched.apply(Message::Follow(FollowRequest {
        endpoint: Some("10.0.0.3:9000".to_owned()),
        session: 9,
        owner: OwnerId(404),
        prompt_tokens: 64,
        trace: 0,
    }));
    sched.step();
    let reqs = drain_requests(&mut pool);
    let holder_owner = reqs
        .iter()
        .find_map(|(_, req)| match req {
            Request::Attach { owner, .. } => Some(*owner),
            _ => None,
        })
        .expect("holder attached");
    assert!(sched.handoff.has_holders());

    sched.apply(Message::CancelFollow {
        endpoint: Some("10.0.0.3:9000".to_owned()),
        session: 9,
        owner: OwnerId(404),
    });
    sched.step();
    flush_stamped(&mut sched, &stamped);
    assert!(!sched.handoff.has_holders());
    let after_cancel = drain_requests(&mut pool);
    assert!(
        after_cancel
            .iter()
            .any(|(_, req)| matches!(req, Request::Detach { owner, .. } if *owner == holder_owner)),
        "CancelFollow must detach the follower holder"
    );
}

/// Concurrent pre-copy follows: `Message::Precopy` with 10 concurrent predecessor
/// owners opening open-ended `u32::MAX - class_end` follow ranges must submit ALL 10 `Attach` +
/// `Import { follow: true }` requests onto `Lane::Hot` without exhausting response quota, allow
/// subsequent `Lane::Hot` operations (such as `Attach` / `Detach`), and complete cleanly.
#[test]
fn precopy_with_ten_concurrent_open_follows_never_deadlocks_hot_lane() {
    let (mut sched, mut pool, _, stamped) = make_dual_scheduler_stamped(64, 64);
    sched
        .handoff
        .transports
        .push(storage::runtime::TransportCode(1));
    sched.groups[0].capacity.slots = 16;
    sched.policy.config.max_running_requests = 16;
    sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
    finish_initial_listing(&mut sched, &mut pool, Vec::new());
    let _ = drain_requests(&mut pool);

    // Two schedulers share this listing. Each must reserve and follow ten owners,
    // even though the unfiltered listing exceeds the scheduler's slot capacity.
    sched.number(0, &[0, 1]);
    let runs: Vec<(u32, OwnerId, u8, u32, u32)> =
        (1..=20u64).map(|i| (3, OwnerId(i), 0, 0, 2)).collect();
    let (demand_tx, demand_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::PrecopyDemand(demand_tx));
    sched.step();
    let listing = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| matches!(req, Request::Owners).then_some(id))
        .expect("the demand probe must list the source owners");
    push_completion(
        &mut pool,
        listing,
        Completion::Owners { runs: runs.clone() },
    );
    sched.step();
    // Ten assigned owners each hold 2 committed blocks plus 1 unfinalized active tail block
    // imported at switch instant -> 30 * PAGE total.
    let demand = demand_rx.try_recv().unwrap();
    assert_eq!(demand.owners, 10);
    assert_eq!(
        demand.regions.iter().map(|(_, bytes)| bytes).sum::<u64>(),
        30 * PAGE
    );

    let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Precopy(reply_tx));
    sched.step();
    let owners_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| matches!(req, Request::Owners).then_some(id))
        .expect("Precopy must submit Request::Owners");
    push_completion(
        &mut pool,
        owners_id,
        Completion::Owners { runs: runs.clone() },
    );
    sched.step();

    let reqs = drain_requests(&mut pool);
    let mut attaches = 0usize;
    let mut follow_ids = Vec::new();
    for (id, req) in reqs {
        match req {
            Request::Attach { .. } => {
                attaches += 1;
                push_completion(
                    &mut pool,
                    id,
                    Completion::Attached {
                        slot: attaches as u32,
                    },
                );
            }
            Request::Import {
                tables,
                follow: true,
                ..
            } => {
                assert!(
                    tables.iter().any(|&(_, _, count)| count > 1_000_000),
                    "Precopy must submit open-ended follow range"
                );
                follow_ids.push(id);
            }
            // The confirming listing once every follow started: the owners still hold what
            // they listed.
            Request::Owners => {
                push_completion(&mut pool, id, Completion::Owners { runs: runs.clone() })
            }
            other => panic!("unexpected precopy request: {other:?}"),
        }
    }
    assert_eq!(
        attaches, 10,
        "all 10 precopy holders must Attach immediately"
    );
    assert_eq!(
        follow_ids.len(),
        10,
        "all 10 open-ended follow Imports must post on Lane::Hot without stalling"
    );

    // Deliver initial 2 blocks (`done: false`, keeping all 10 open follows outstanding on Lane::Hot).
    for (idx, follow_id) in follow_ids.iter().copied().enumerate() {
        let base = (idx as u64) * 2 * PAGE;
        push_completion(
            &mut pool,
            follow_id,
            Completion::Followed {
                blocks: vec![(0, 0), (0, 1)],
                pages: vec![
                    Page {
                        arena: 0,
                        offset: base,
                        bytes: PAGE,
                    },
                    Page {
                        arena: 0,
                        offset: base + PAGE,
                        bytes: PAGE,
                    },
                ],
                done: false,
            },
        );
    }
    sched.step();
    let retained = reply_rx.try_recv().expect(
        "Precopy with 10 concurrent open follows must complete immediately once targets land",
    );
    assert_eq!(retained.len(), 10);
    assert!(
        retained
            .iter()
            .all(|source| source.target(&[0, 1]) == Some(0))
    );
    assert!(answer_confirming_listing(&mut pool, &runs).is_empty());
    sched.step();

    // While all 10 open follows remain outstanding on `Lane::Hot`, another request (`Detach` via
    // `release_all_followers`) must post immediately without deadlocking `Lane::Hot`.
    sched.release_all_followers();
    sched.step();
    flush_stamped(&mut sched, &stamped);
    let detaches = drain_requests(&mut pool)
        .into_iter()
        .filter(|(_, req)| matches!(req, Request::Detach { .. }))
        .count();
    assert_eq!(
        detaches, 10,
        "Lane::Hot must stay unblocked for Detach while 10 open follows are outstanding"
    );
}

/// Concurrent P/D decode follows: 10 concurrent long-prompt cross-replica
/// `Message::Follow`s must all post onto `Lane::Hot` without exhausting completion quota, and
/// `Message::CancelFollow` (`Request::Detach`) must still post immediately while they remain open.
#[test]
fn pd_ten_concurrent_long_prompt_follows_never_deadlock_hot_lane() {
    let (mut sched, mut pool, _, stamped) = make_dual_scheduler_stamped(64, 64);
    sched
        .handoff
        .transports
        .push(storage::runtime::TransportCode(1));
    sched.groups[0].capacity.slots = 16;
    sched.policy.config.max_running_requests = 16;
    sched.policy.config.chunked_prefill_size = std::num::NonZeroUsize::new(32);
    sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
    sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
    finish_initial_listing(&mut sched, &mut pool, Vec::new());
    let _ = drain_requests(&mut pool);

    for i in 1..=10u64 {
        sched.apply(Message::Follow(FollowRequest {
            endpoint: Some("10.0.0.5:9000".to_owned()),
            session: 9,
            owner: OwnerId(i),
            // 131_072 tokens = 8192 blocks: previously exceeded ring/4 per follow -> deadlocked at 4!
            prompt_tokens: 131_072,
            trace: 0,
        }));
    }
    sched.step();

    let reqs = drain_requests(&mut pool);
    let mut attached = 0usize;
    let mut follows = 0usize;
    for (id, req) in reqs {
        match req {
            Request::Attach { .. } => {
                attached += 1;
                push_completion(
                    &mut pool,
                    id,
                    Completion::Attached {
                        slot: attached as u32,
                    },
                );
            }
            Request::Import { follow: true, .. } => {
                follows += 1;
            }
            other => panic!("unexpected P/D follow request: {other:?}"),
        }
    }
    assert_eq!(attached, 10, "all 10 P/D followers must Attach immediately");
    assert_eq!(
        follows, 10,
        "all 10 long-prompt P/D follows must post on Lane::Hot"
    );

    // Cancelling one open follow must immediately post `Request::Detach` on `Lane::Hot`.
    sched.apply(Message::CancelFollow {
        endpoint: Some("10.0.0.5:9000".to_owned()),
        session: 9,
        owner: OwnerId(1),
    });
    sched.step();
    flush_stamped(&mut sched, &stamped);
    let detached = drain_requests(&mut pool)
        .into_iter()
        .any(|(_, req)| matches!(req, Request::Detach { .. }));
    assert!(
        detached,
        "CancelFollow Detach must not be blocked on Lane::Hot by 10 open P/D follows"
    );
}

/// Zero-page handoff lend return: when a P/D streaming follower already copied 100% of a
/// block-aligned pure-attention prompt (`tables.is_empty()`), `Scheduler::import` must still
/// submit a zero-page `Request::Import { tables: [], lender, follow: false }` so the Storage
/// Server explicitly returns the prefill lender's standing `Lend` (same-host `give_back` or
/// cross-host `Request::Return`), and land cleanly on `Completion::Imported { pages: [] }`.
#[test]
fn pd_full_block_aligned_follow_submits_zero_page_import_to_return_lend() {
    for endpoint in [None, Some("10.0.0.8:9000".to_owned())] {
        let (mut sched, mut pool, _) = make_dual_scheduler(16, 16);
        sched
            .handoff
            .transports
            .push(storage::runtime::TransportCode(1));
        sched.policy.config.chunked_prefill_size = std::num::NonZeroUsize::new(32);
        sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
        sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
        finish_initial_listing(&mut sched, &mut pool, Vec::new());
        let _ = drain_requests(&mut pool);

        // 64 tokens = exact 4 blocks (`block_size = 16`).
        sched.apply(Message::Follow(FollowRequest {
            endpoint: endpoint.clone(),
            session: 5,
            owner: OwnerId(202),
            prompt_tokens: 64,
            trace: 0,
        }));
        sched.step();
        let mut holder_owner = None;
        let mut follow_id = None;
        for (id, req) in drain_requests(&mut pool) {
            match req {
                Request::Attach { owner, .. } => {
                    holder_owner = Some(owner);
                    push_completion(&mut pool, id, Completion::Attached { slot: 1 });
                }
                Request::Import {
                    owner,
                    follow: true,
                    ..
                } => {
                    holder_owner = Some(owner);
                    follow_id = Some(id);
                }
                _ => {}
            }
        }
        let holder_owner = holder_owner.expect("holder attached");
        let follow_id = follow_id.expect("follow submitted");

        // All 4 blocks land on the follower before handoff.
        push_completion(
            &mut pool,
            follow_id,
            Completion::Followed {
                blocks: vec![(0, 0), (0, 1), (0, 2), (0, 3)],
                pages: (0..4)
                    .map(|i| Page {
                        arena: 0,
                        offset: i * PAGE,
                        bytes: PAGE,
                    })
                    .collect(),
                done: true,
            },
        );
        sched.step();
        assert_eq!(sched.handoff.imports[&holder_owner].held.len(), 4);

        // Continuation arrives covering all 64 lent tokens (plus 1 sampled token => 65 prompt tokens
        // so `top = 64 < record = 65`). `tables` is empty, yet `Request::Import` MUST be submitted.
        let cont = proto::request::GenerationRequest {
            request_id: proto::request::RequestId(19),
            trace: 0,
            prompt_token_ids: vec![1; 65],
            multimodal_inputs: proto::request::MultimodalInputs::default(),
            sampling: proto::request::SamplingParams::default(),
            max_und_tokens: 8,
            priority: 0,
            cache: proto::request::CachePolicy::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: Some(proto::request::Lend {
                endpoint: endpoint.clone(),
                session: 5,
                owner: 202,
                tokens: 64,
                root: Some(sched.lend_root(0)),
            }),
            extras: Default::default(),
        };
        sched.apply(Message::AddRequest(
            proto::request::Request::Generation(Box::new(cont)),
            std::num::NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
        sched.step();

        let final_reqs = drain_requests(&mut pool);
        let (import_id, tables, lender) = final_reqs
            .into_iter()
            .find_map(|(id, req)| match req {
                Request::Import {
                    owner,
                    tables,
                    lender,
                    follow: false,
                    ..
                } if owner == holder_owner => Some((id, tables, lender)),
                _ => None,
            })
            .expect("full block-aligned follow must still submit zero-page Request::Import to return prefill lend");
        assert!(tables.is_empty());
        assert_eq!(lender.endpoint, endpoint);
        assert_eq!(lender.session, 5);
        assert_eq!(lender.owner, OwnerId(202));

        // Answer `Completion::Imported { pages: [] }` -> continuation lands cleanly.
        push_completion(
            &mut pool,
            import_id,
            Completion::Imported { pages: Vec::new() },
        );
        sched.step();
        assert!(
            !sched.handoff.imports.contains_key(&holder_owner),
            "Handoff import entry must clear once zero-page lend return completes"
        );
    }
}

/// FollowReady ordering: a fresh prefill request (`transfer = true, lend = None`)
/// must emit `Output::FollowReady { request, session, owner }` ONLY after `Completion::Attached`
/// confirms its owner is live in `BufferPool::workload.owners` (never before `Attach` completes).
#[test]
fn prefill_emits_follow_ready_only_after_buffer_pool_attach() {
    let (mut sched, mut pool, out_rx) = make_dual_scheduler(16, 16);
    sched.handoff.session = 17;
    sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
    sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
    finish_initial_listing(&mut sched, &mut pool, Vec::new());
    let _ = drain_requests(&mut pool);
    while out_rx.try_recv().is_ok() {}

    let req = proto::request::GenerationRequest {
        request_id: proto::request::RequestId(42),
        trace: 0,
        prompt_token_ids: vec![7; 64],
        multimodal_inputs: proto::request::MultimodalInputs::default(),
        sampling: proto::request::SamplingParams::default(),
        max_und_tokens: 8,
        priority: 0,
        cache: proto::request::CachePolicy::default(),
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: true,
        lend: None,
        extras: Default::default(),
    };
    sched.apply(Message::AddRequest(
        proto::request::Request::Generation(Box::new(req)),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    sched.step();

    // Before `Completion::Attached`, ZERO `Output::FollowReady` may be emitted.
    while let Ok(out) = out_rx.try_recv() {
        assert!(
            !matches!(out, Output::FollowReady { .. }),
            "FollowReady must NOT fire before BufferPool::attach completes: got {out:?}"
        );
    }

    let (attach_id, attached_owner) = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| match req {
            Request::Attach { owner, .. } => Some((id, owner)),
            _ => None,
        })
        .expect("prefill admission must submit Request::Attach");

    // Once `Completion::Attached` arrives, `Output::FollowReady` must fire with the exact owner.
    push_completion(&mut pool, attach_id, Completion::Attached { slot: 0 });
    sched.step();

    let mut ready = None;
    while let Ok(out) = out_rx.try_recv() {
        if let Output::FollowReady {
            request,
            session,
            owner,
        } = out
        {
            ready = Some((request, session, owner));
        }
    }
    assert_eq!(
        ready,
        Some((proto::request::RequestId(42), 17, attached_owner)),
        "FollowReady must fire on Completion::Attached with the real attached owner"
    );
}

/// Empty follower detachment: when `Completion::Followed { blocks: [], done: true }`
/// arrives for a follower that holds zero blocks, `holder_followed` must detach and release the
/// empty holder immediately rather than leaking a `groups[home].held` slot.
#[test]
fn holder_followed_empty_done_detaches_empty_holder_immediately() {
    let (mut sched, mut pool, _, stamped) = make_dual_scheduler_stamped(8, 8);
    sched
        .handoff
        .transports
        .push(storage::runtime::TransportCode(1));
    sched.policy.config.chunked_prefill_size = std::num::NonZeroUsize::new(32);
    sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
    sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
    finish_initial_listing(&mut sched, &mut pool, Vec::new());
    let _ = drain_requests(&mut pool);

    sched.apply(Message::Follow(FollowRequest {
        endpoint: Some("10.0.0.4:9000".to_owned()),
        session: 11,
        owner: OwnerId(505),
        prompt_tokens: 64,
        trace: 0,
    }));
    sched.step();
    let mut holder_owner = None;
    let mut follow_id = None;
    for (id, req) in drain_requests(&mut pool) {
        match req {
            Request::Attach { owner, .. } => {
                holder_owner = Some(owner);
                push_completion(&mut pool, id, Completion::Attached { slot: 1 });
            }
            Request::Import { follow: true, .. } => {
                follow_id = Some(id);
            }
            _ => {}
        }
    }
    let holder_owner = holder_owner.expect("holder attached");
    let follow_id = follow_id.expect("follow submitted");
    assert_eq!(sched.groups[0].held, 1);

    push_completion(
        &mut pool,
        follow_id,
        Completion::Followed {
            blocks: Vec::new(),
            pages: Vec::new(),
            done: true,
        },
    );
    sched.step();
    flush_stamped(&mut sched, &stamped);

    assert!(
        !sched.handoff.has_holders(),
        "empty holder must be removed immediately when Followed(blocks=[], done=true) arrives"
    );
    let detach_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| match req {
            Request::Detach { owner, .. } if owner == holder_owner => Some(id),
            _ => None,
        })
        .expect("empty terminal follow must immediately submit Request::Detach");
    push_completion(&mut pool, detach_id, Completion::Done);
    sched.step();
    assert_eq!(
        sched.groups[0].held, 0,
        "group slot must be freed after empty holder detaches"
    );
}

/// Reusing an open pre-copy follow: a second `Message::Precopy` arriving while an earlier pre-copy
/// holder still has an open `follow_active = true` follow must reuse that open follow (extending
/// `precopy_target` without queueing `pending_follow`) and complete as soon as the newly listed
/// committed blocks arrive, instead of deadlocking forever.
#[test]
fn second_precopy_reuses_active_open_follow_without_deadlock() {
    let (mut sched, mut pool, _) = make_dual_scheduler(16, 16);
    sched
        .handoff
        .transports
        .push(storage::runtime::TransportCode(1));
    sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
    finish_initial_listing(&mut sched, &mut pool, Vec::new());
    let _ = drain_requests(&mut pool);

    // Round 1: predecessor owner 1 has blocks 0..2 committed.
    let (tx1, rx1) = crossbeam_channel::bounded(1);
    sched.apply(Message::Precopy(tx1));
    sched.step();
    let owners1 = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| matches!(req, Request::Owners).then_some(id))
        .expect("round 1 Owners");
    push_completion(
        &mut pool,
        owners1,
        Completion::Owners {
            runs: vec![(3, OwnerId(1), 0, 0, 2)],
        },
    );
    sched.step();
    let mut holder_owner = None;
    let mut follow_id = None;
    for (id, req) in drain_requests(&mut pool) {
        match req {
            Request::Attach { owner, .. } => {
                holder_owner = Some(owner);
                push_completion(&mut pool, id, Completion::Attached { slot: 1 });
            }
            Request::Import {
                owner,
                follow: true,
                ..
            } => {
                holder_owner = Some(owner);
                follow_id = Some(id);
            }
            // The confirming listing once every follow started: the owners still hold what
            // they listed.
            Request::Owners => push_completion(
                &mut pool,
                id,
                Completion::Owners {
                    runs: vec![(3, OwnerId(1), 0, 0, 2)],
                },
            ),
            other => panic!("unexpected round 1 precopy request: {other:?}"),
        }
    }
    let holder_owner = holder_owner.expect("holder attached");
    let follow_id = follow_id.expect("round 1 open follow submitted");

    // Round 1 target blocks (0, 1) land with `done: false` -> round 1 finishes while holder keeps
    // `follow_active = true`.
    push_completion(
        &mut pool,
        follow_id,
        Completion::Followed {
            blocks: vec![(0, 0), (0, 1)],
            pages: vec![
                Page {
                    arena: 0,
                    offset: 0,
                    bytes: PAGE,
                },
                Page {
                    arena: 0,
                    offset: PAGE,
                    bytes: PAGE,
                },
            ],
            done: false,
        },
    );
    sched.step();
    rx1.try_recv().expect("round 1 Precopy must complete");
    assert!(answer_confirming_listing(&mut pool, &[(3, OwnerId(1), 0, 0, 2)]).is_empty());
    sched.step();
    assert!(sched.handoff.imports[&holder_owner].is_follow_active());

    // Round 2: predecessor owner 1 now has blocks 0..3 committed (block 2 is new).
    let (tx2, rx2) = crossbeam_channel::bounded(1);
    sched.apply(Message::Precopy(tx2));
    sched.step();
    let owners2 = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| matches!(req, Request::Owners).then_some(id))
        .expect("round 2 Owners");
    push_completion(
        &mut pool,
        owners2,
        Completion::Owners {
            runs: vec![(3, OwnerId(1), 0, 0, 3)],
        },
    );
    sched.step();
    let round2: Vec<(RequestId, Request)> = drain_requests(&mut pool);
    assert!(
        round2.iter().all(|(_, req)| matches!(req, Request::Owners)),
        "round 2 Precopy must reuse the existing open follow without submitting duplicate Attach/Import: {round2:?}"
    );
    // The confirming listing: the owner still holds blocks 0..3.
    for (id, _) in round2 {
        push_completion(
            &mut pool,
            id,
            Completion::Owners {
                runs: vec![(3, OwnerId(1), 0, 0, 3)],
            },
        );
    }
    sched.step();
    assert!(
        rx2.try_recv().is_err(),
        "round 2 Precopy must wait until newly listed block 2 arrives"
    );

    // Block 2 arrives on the existing open follow (`done: false`) -> round 2 must complete now!
    push_completion(
        &mut pool,
        follow_id,
        Completion::Followed {
            blocks: vec![(0, 2)],
            pages: vec![Page {
                arena: 0,
                offset: 2 * PAGE,
                bytes: PAGE,
            }],
            done: false,
        },
    );
    sched.step();
    rx2.try_recv()
        .expect("round 2 Precopy must complete immediately when block 2 lands on active follow");
}

/// Follower release across numerics replacement: `Scheduler::renumber` (in-place numerics/kernel switch) must
/// release all active streaming follower holders so blocks followed under prior numerics/seeds can
/// never be adopted after `Input::Replace` (preserving `KvPlane.tla`'s `ps[q] = ds[q]` invariant).
#[test]
fn renumber_releases_active_followers_so_stale_numerics_cannot_be_adopted() {
    let (mut sched, mut pool, _, stamped) = make_dual_scheduler_stamped(8, 8);
    sched
        .handoff
        .transports
        .push(storage::runtime::TransportCode(1));
    sched.policy.config.chunked_prefill_size = std::num::NonZeroUsize::new(32);
    sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
    sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
    finish_initial_listing(&mut sched, &mut pool, Vec::new());
    let _ = drain_requests(&mut pool);

    sched.apply(Message::Follow(FollowRequest {
        endpoint: Some("10.0.0.6:9000".to_owned()),
        session: 12,
        owner: OwnerId(606),
        prompt_tokens: 64,
        trace: 0,
    }));
    sched.step();
    let mut holder_owner = None;
    let mut follow_id = None;
    for (id, req) in drain_requests(&mut pool) {
        match req {
            Request::Attach { owner, .. } => {
                holder_owner = Some(owner);
                push_completion(&mut pool, id, Completion::Attached { slot: 1 });
            }
            Request::Import { follow: true, .. } => {
                follow_id = Some(id);
            }
            _ => {}
        }
    }
    let holder_owner = holder_owner.expect("holder attached");
    let follow_id = follow_id.expect("follow submitted");

    push_completion(
        &mut pool,
        follow_id,
        Completion::Followed {
            blocks: vec![(0, 0), (0, 1)],
            pages: vec![
                Page {
                    arena: 0,
                    offset: 0,
                    bytes: PAGE,
                },
                Page {
                    arena: 0,
                    offset: PAGE,
                    bytes: PAGE,
                },
            ],
            done: true,
        },
    );
    sched.step();
    assert!(sched.handoff.has_holders());

    // In-place numerics switch (`Message::Numerics`): must detach the follower holder.
    let (ack_tx, ack_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Numerics(
        Numerics(storage::Key([0x77; 32])),
        false,
        ack_tx,
    ));
    sched.step();
    ack_rx.try_recv().expect("Numerics must reply");
    flush_stamped(&mut sched, &stamped);

    assert!(
        !sched.handoff.has_holders(),
        "renumber must release all active follower holders"
    );
    assert!(
        drain_requests(&mut pool)
            .into_iter()
            .any(|(_, req)| matches!(req, Request::Detach { owner, .. } if owner == holder_owner)),
        "renumber must submit Request::Detach for released follower holder"
    );
    let cont = proto::request::GenerationRequest {
        request_id: proto::request::RequestId(99),
        trace: 0,
        prompt_token_ids: vec![1; 65],
        multimodal_inputs: proto::request::MultimodalInputs::default(),
        sampling: proto::request::SamplingParams::default(),
        max_und_tokens: 8,
        priority: 0,
        cache: proto::request::CachePolicy::default(),
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: Some(proto::request::Lend {
            endpoint: Some("10.0.0.6:9000".to_owned()),
            session: 12,
            owner: 606,
            tokens: 64,
            root: Some(sched.lend_root(0)),
        }),
        extras: Default::default(),
    };
    sched.apply(Message::AddRequest(
        proto::request::Request::Generation(Box::new(cont)),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    sched.step();
    let reqs = drain_requests(&mut pool);
    assert!(
        reqs.iter()
            .any(|(_, r)| matches!(r, Request::Attach { owner, .. } if *owner != holder_owner)),
        "after renumber, arriving handoff must attach a fresh owner rather than adopting the stale follower: {reqs:?}"
    );
}

/// Verifies incremental schedule-input synchronization (`sync_schedule_inputs`) produces the
/// exact same `Inputs` snapshot as a full rebuild across arrival, admission, home updates,
/// emission timestamp updates, live retuning, and request removal.
#[test]
fn incremental_schedule_inputs_match_full_snapshot_across_lifecycle() {
    let (mut sched, mut pool, _out_rx) = make_dual_scheduler(8, 8);
    let clock = Clock::driven();
    sched.set_clock(clock.clone());
    sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
    sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig {
        block_size: std::num::NonZeroU32::new(16),
        host_tier: false,
        ..Default::default()
    });
    sched.groups[0]
        .capacity
        .functions
        .insert("prefill".to_owned(), 16);
    sched.groups[0]
        .capacity
        .functions
        .insert("decode".to_owned(), 16);
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    // Initial sync matches empty snapshot.
    sched.sync_schedule_inputs();
    assert_eq!(sched.schedule.records().snapshot(), sched.inputs());

    // Arrive two requests with distinct extras and isolation keys.
    for (id, iso, tier) in [(101u64, Some(7u64), "gold"), (102u64, None, "silver")] {
        let req = proto::request::GenerationRequest {
            request_id: proto::request::RequestId(id),
            trace: 0,
            prompt_token_ids: vec![1; 16],
            multimodal_inputs: Default::default(),
            sampling: Default::default(),
            max_und_tokens: 4,
            priority: id as i32,
            cache: proto::request::CachePolicy {
                isolation_key: iso,
                ..Default::default()
            },
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: None,
            extras: std::collections::BTreeMap::from([("tier".to_owned(), tier.to_owned())]),
        };
        sched.apply(Message::AddRequest(
            proto::request::Request::Generation(Box::new(req)),
            std::num::NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
    }
    sched.sync_schedule_inputs();
    assert_eq!(sched.schedule.records().snapshot(), sched.inputs());
    let records = sched.schedule.records();
    assert_eq!(
        hlse::objects::Scheduler::request_extra(&records, 101, "tier").as_deref(),
        Some("gold")
    );
    assert_eq!(
        hlse::objects::Scheduler::request_extra(&records, 101, super::ISOLATION_KEY).as_deref(),
        Some("7")
    );
    assert_eq!(
        hlse::objects::Scheduler::request_extra(&records, 102, super::ISOLATION_KEY),
        None
    );

    // Home assignment, live tuning option update, and request removal stay bit-exact.
    sched
        .requests
        .homes
        .insert(proto::request::RequestId(101), 0);
    sched.sync_schedule_inputs();
    assert_eq!(sched.schedule.records().snapshot(), sched.inputs());

    let mut next_tuning = (**sched.policy.tuning.load()).clone();
    next_tuning.max_num_batched_tokens = std::num::NonZeroUsize::new(128);
    sched.retune(&next_tuning);
    sched.sync_schedule_inputs();
    assert_eq!(sched.schedule.records().snapshot(), sched.inputs());

    let _ = sched.requests.homes.remove(&proto::request::RequestId(101));
    sched.requests.waiting.clear();
    let _ = sched.remove_entry(proto::request::RequestId(101));
    let _ = sched.remove_entry(proto::request::RequestId(102));
    sched.sync_schedule_inputs();
    assert_eq!(sched.schedule.records().snapshot(), sched.inputs());

    // Arrival prefix-cache listing (`Input::Listed`) resumes the waiting request with a prefix
    // hit: incremental `sync_schedule_inputs()` MUST mark that request dirty immediately so
    // `fields` (`computed`/`pending`) and `hits` stay bit-exact with a full rebuild before any
    // subsequent `Nexted`.
    sched.policy.budget.prefix_caching = true;
    let mut cached_prompt = vec![7u32; 32];
    cached_prompt[16] = 8;
    let contexts = sched.serving.contexts();
    let chained = hlse_core::contexts::Chained::new(
        Vec::new(),
        cached_prompt.clone(),
        Vec::new(),
        sched.arenas.block_size,
        contexts.computation(),
        contexts.decls(),
    )
    .expect("chained digests for cached prompt");
    let block0_key = Key(chained.block_digests()[0][0].0);

    let cached_req = proto::request::GenerationRequest {
        request_id: proto::request::RequestId(103),
        trace: 0,
        prompt_token_ids: cached_prompt,
        multimodal_inputs: Default::default(),
        sampling: Default::default(),
        max_und_tokens: 4,
        priority: 103,
        cache: proto::request::CachePolicy {
            read: true,
            write: true,
            ..Default::default()
        },
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: None,
        extras: Default::default(),
    };
    sched.tier.relist = true;
    sched.apply(Message::AddRequest(
        proto::request::Request::Generation(Box::new(cached_req)),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    sched.step();
    // `make_dual_scheduler` uses a depth-1 pool queue: answer `Attach` so the queued
    // `Request::List` for `Listing::Arrival` flushes into the ring.
    let mut list_id = None;
    for (id, req) in drain_requests(&mut pool) {
        match req {
            Request::Attach { .. } => {
                push_completion(&mut pool, id, Completion::Attached { slot: 0 });
            }
            Request::List => list_id = Some(id),
            _ => {}
        }
    }
    if list_id.is_none() {
        sched.step();
        list_id = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(id, req)| matches!(req, Request::List).then_some(id));
    }
    let list_id = list_id.expect("relist arrival must submit Request::List for Listing::Arrival");
    // Before `Input::Listed`, request 103 is waiting on `List` (`computed == 0`).
    sched.sync_schedule_inputs();
    assert_eq!(sched.schedule.records().snapshot(), sched.inputs());
    assert_eq!(
        sched
            .serving
            .view(proto::request::RequestId(103))
            .map_or(0, |view| view.computed),
        0
    );

    // Complete `Listing::Arrival` with a real cached prefix block (`block0_key`) while paused so
    // no `Nexted` runs before we check `sync_schedule_inputs()`.
    push_completion(
        &mut pool,
        list_id,
        Completion::Listing {
            keys: vec![(block0_key, 0, 16, 0, 1, 0)],
        },
    );
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    sched.step();
    sched.sync_schedule_inputs();
    assert_eq!(
        sched
            .serving
            .view(proto::request::RequestId(103))
            .map(|view| view.computed),
        Some(16),
        "Input::Listed must match block 0 and advance computed to 16"
    );
    let records = sched.schedule.records();
    assert_eq!(
        hlse::objects::Scheduler::request_field(&records, 103, 7),
        16
    );
    assert_eq!(
        records.snapshot(),
        sched.inputs(),
        "Input::Listed must dirty the listed request so fields and hits match full snapshot"
    );
}

/// Verifies client requests attempting to forge `isolation_key` inside `extras` are rejected as
/// `RejectionKind::Invalid`, and `Scheduler::options()` reflects real TP/DP parallelism rather
/// than hardcoded `1`.
#[test]
fn forged_isolation_key_extra_is_rejected_and_options_reflect_real_topology() {
    let (mut sched, mut pool, out_rx) = make_dual_scheduler(8, 8);
    sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
    sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig {
        block_size: std::num::NonZeroU32::new(16),
        host_tier: false,
        ..Default::default()
    });
    sched.groups[0]
        .capacity
        .functions
        .insert("prefill".to_owned(), 16);
    sched.groups[0]
        .capacity
        .functions
        .insert("decode".to_owned(), 16);
    let rank0 = sched.groups[0].config.ranks[0].clone();
    sched.groups[0].config.ranks = vec![rank0; 4];
    sched.policy.data_parallel_size = 2;
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    let opts = sched.options();
    assert_eq!(opts.tensor_parallel_size, 4);
    assert_eq!(opts.data_parallel_size, 2);

    let forged = proto::request::GenerationRequest {
        request_id: proto::request::RequestId(77),
        trace: 0,
        prompt_token_ids: vec![1; 16],
        multimodal_inputs: Default::default(),
        sampling: Default::default(),
        max_und_tokens: 4,
        priority: 0,
        cache: proto::request::CachePolicy {
            isolation_key: Some(1),
            ..Default::default()
        },
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: None,
        extras: std::collections::BTreeMap::from([(
            super::ISOLATION_KEY.to_owned(),
            "999".to_owned(),
        )]),
    };
    sched.apply(Message::AddRequest(
        proto::request::Request::Generation(Box::new(forged)),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    let output = out_rx
        .try_recv()
        .expect("forged request must emit rejection");
    assert!(
        matches!(
            output,
            super::Output::Events(ref events)
                if events.iter().any(|(id, ev)| *id == proto::request::RequestId(77)
                    && matches!(ev, proto::request::Event::Rejected { kind: proto::request::RejectionKind::Invalid, .. }))
        ),
        "expected Invalid rejection for forged isolation_key extra, got {output:?}"
    );
    assert!(!sched.requests.contains_key(&proto::request::RequestId(77)));
}

/// Verifies `room_positions` and `free_holds` use the allocator's exact slot-level model rather
/// than a raw byte sum: when a hybrid arena has enough fragmented free bytes for a large state
/// page across multiple slabs but zero contiguous cells available in `Slabs`, both report zero
/// fit.
#[test]
fn room_positions_and_free_holds_respect_allocator_slab_fragmentation() {
    const SMALL: u64 = 128 * 1024;
    const LARGE: u64 = 2 * 1024 * 1024;
    let part = 2 * LARGE;
    let mut pool = QueuePair::create(1 << 20, 1).expect("QueuePair::create");
    let engine = QueuePair::open(pool.duplicate().expect("QueuePair::duplicate"), true)
        .expect("QueuePair::open");
    let mut scratch = Vec::new();
    while pool.next_request(&mut scratch).expect("drain init") {}
    let group_id = GroupId(0);
    let layout = Open {
        oldest: runtime::VERSIONS.oldest(),
        newest: Some(runtime::VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: vec![
            Region {
                name: "kv".to_owned(),
                tier: Medium::Device,
                space: "kv".to_owned(),
                unit_bytes: part,
                part_bytes: part,
                reserved: 0,
                units: 2,
                limit: 2,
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
                pages: vec![(SMALL, SMALL)],
            },
            Class {
                units: 1,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: Some(Context::Overwritten),
                pages: vec![(LARGE, LARGE)],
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
            slots: 4,
            regions: vec![vec![0], vec![0], Vec::new()],
            receives: Vec::new(),
            parts: Vec::new(),
        }],
        schedulers: vec![vec![group_id]],
    };
    let opened = Opened {
        regions: vec![(0, 2), (1, 4)],
        segments: vec![Segments::default(), Segments::default()],
        limits: vec![2, 4],
        registers: vec![Registers { completed: vec![0] }],
        session: 1,
        version: Some(runtime::VERSIONS.newest()),
        transports: Vec::new(),
    };
    let mut cap = capacity();
    cap.call_window = 0;
    cap.kv_cache = Some(proto::config::KvCacheConfig {
        block_size: std::num::NonZeroU32::new(16),
        host_tier: false,
        ..Default::default()
    });
    cap.cache_groups = vec![
        (hlse_core::contexts::ContextDecl::append(), 16),
        (hlse_core::contexts::ContextDecl::overwrite(), 1),
    ];
    cap.functions.insert("prefill".to_owned(), 16);
    cap.functions.insert("decode".to_owned(), 16);
    cap.buckets = CapturedShapes::from(vec![
        Shape::prefill(16, 64, StepMode::PREFILL_GREEDY),
        Shape::decode(16, false),
    ]);
    let group_cfg = proto::config::WorkerGroupConfig::data_parallel(
        &["localhost".to_owned()],
        DeviceKind::Cpu,
        1,
        1,
        1,
        BTreeMap::new(),
    )
    .remove(0);
    let (out_tx, _out_rx) = crossbeam_channel::unbounded();
    let mut sched = Scheduler::new(
        proto::config::SchedulerConfig::default(),
        proto::request::GenerationLimits {
            features: proto::request::GenerationFeatures::UNDERSTANDING,
            ..Default::default()
        },
        &layout,
        &opened,
        0,
        engine,
        vec![(group_cfg, cap)],
        built_in(),
        Box::new(RecordingExecutor::default()),
        out_tx,
        Arc::new(Generations::new(1, 1)),
        tuned(),
    )
    .expect("scheduler builds");

    // 1. Empty multi-size-shape shared hybrid arena (8 MiB = four 2 MiB cells sharing BOTH
    //    `SMALL = 128 KiB` appended KV and `LARGE = 2 MiB` overwritten state): MUST report true
    //    non-zero capacity (`2 * LARGE` fixed = 4 MiB, leaving `4 MiB / 128 KiB = 32` blocks =
    //    512 positions) rather than starving `LARGE` to 0 inside one `room_readonly` call.
    assert_eq!(
        sched.room_positions(0).unwrap(),
        512,
        "empty shared hybrid arena with two distinct page sizes must report true non-zero room"
    );
    assert!(
        sched.free_holds(0, 16, true).unwrap(),
        "empty shared hybrid arena must admit a request needing both overwritten and appended pages"
    );

    // 2. Fragmented arena: pin one 128 KiB small page in EACH of the four 2 MiB cells and mark
    //    all four fixed: raw free bytes = 8 MiB - 512 KiB = 7.5 MiB (> 4 MiB for 2 LARGE pages),
    //    yet ZERO 2 MiB contiguous cells remain available in `Slabs`!
    let pinned = vec![
        storage::runtime::Page {
            arena: 0,
            offset: 0,
            bytes: SMALL,
        },
        storage::runtime::Page {
            arena: 0,
            offset: LARGE,
            bytes: SMALL,
        },
        storage::runtime::Page {
            arena: 0,
            offset: 2 * LARGE,
            bytes: SMALL,
        },
        storage::runtime::Page {
            arena: 0,
            offset: 3 * LARGE,
            bytes: SMALL,
        },
    ];
    let _ = sched
        .allocator
        .answer(
            (1, false),
            Some(0),
            &[],
            Some(pinned.clone()),
            |_| None,
            |_| 0,
        )
        .expect("adopt pinned small pages");
    let _ = sched
        .allocator
        .fixed(&pinned, true)
        .expect("fix small pages");

    assert_eq!(
        sched.room_positions(0).unwrap(),
        0,
        "fragmented cells with pinned small pages cannot place an overwritten LARGE page"
    );
    assert!(
        !sched.free_holds(0, 16, true).unwrap(),
        "free_holds must reject fragmented arena that lacks contiguous LARGE slots"
    );
}

/// On a hybrid arena (small appended KV pages + large overwritten recurrent state),
/// `Message::PrecopyDemand` must account for every listed owner's unseeded committed blocks,
/// active unfinalized tail block, and overwritten live + checkpoint pages, rounded through
/// `Slabs`'s exact cell/run geometry so an arena sized to the demand satisfies `Allocator::holds`
/// without any switch-instant slab shortage.
#[test]
fn precopy_demand_sizes_hybrid_overwritten_and_slab_cells_for_switch_instant() {
    use proto::config::DeviceKind;

    const SMALL: u64 = 128 * 1024;
    const LARGE: u64 = 2 * 1024 * 1024;
    const OWNERS: u64 = 4;
    const COMMITTED_PER_OWNER: u32 = 3;

    let mut pool = QueuePair::create(1 << 20, 1).expect("QueuePair::create");
    let engine = QueuePair::open(pool.duplicate().expect("QueuePair::duplicate"), true)
        .expect("QueuePair::open");
    let mut scratch = Vec::new();
    while pool.next_request(&mut scratch).expect("drain init") {}
    let group_id = GroupId(0);
    let layout = Open {
        oldest: runtime::VERSIONS.oldest(),
        newest: Some(runtime::VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: vec![
            Region {
                name: "kv".to_owned(),
                tier: Medium::Device,
                space: "kv".to_owned(),
                unit_bytes: 2 * LARGE,
                part_bytes: 2 * LARGE,
                reserved: 0,
                units: 16,
                limit: 16,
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
                units: 8,
                limit: 8,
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
                pages: vec![(SMALL, SMALL)],
            },
            Class {
                units: 1,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: Some(Context::Overwritten),
                pages: vec![(LARGE, LARGE)],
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
            slots: 8,
            regions: vec![vec![0], vec![0], Vec::new()],
            receives: Vec::new(),
            parts: Vec::new(),
        }],
        schedulers: vec![vec![group_id]],
    };
    let opened = Opened {
        regions: vec![(0, 16), (1, 8)],
        segments: vec![Segments::default(), Segments::default()],
        limits: vec![16, 8],
        registers: vec![Registers { completed: vec![0] }],
        session: 1,
        version: Some(runtime::VERSIONS.newest()),
        transports: Vec::new(),
    };
    let mut cap = capacity();
    cap.call_window = 0;
    cap.kv_cache = Some(proto::config::KvCacheConfig {
        block_size: std::num::NonZeroU32::new(16),
        host_tier: false,
        ..Default::default()
    });
    cap.cache_groups = vec![
        (hlse_core::contexts::ContextDecl::append(), 16),
        (hlse_core::contexts::ContextDecl::overwrite(), 1),
    ];
    cap.functions.insert("prefill".to_owned(), 16);
    cap.functions.insert("decode".to_owned(), 16);
    cap.buckets = CapturedShapes::from(vec![
        Shape::prefill(16, 64, StepMode::PREFILL_GREEDY),
        Shape::decode(16, false),
    ]);
    let group_cfg = proto::config::WorkerGroupConfig::data_parallel(
        &["localhost".to_owned()],
        DeviceKind::Cpu,
        1,
        1,
        1,
        BTreeMap::new(),
    )
    .remove(0);
    let (out_tx, _out_rx) = crossbeam_channel::unbounded();
    let mut sched = Scheduler::new(
        proto::config::SchedulerConfig::default(),
        proto::request::GenerationLimits {
            features: proto::request::GenerationFeatures::UNDERSTANDING,
            ..Default::default()
        },
        &layout,
        &opened,
        0,
        engine,
        vec![(group_cfg, cap)],
        built_in(),
        Box::new(RecordingExecutor::default()),
        out_tx,
        Arc::new(Generations::new(1, 1)),
        tuned(),
    )
    .expect("scheduler builds");
    finish_initial_listing(&mut sched, &mut pool, Vec::new());
    let _ = drain_requests(&mut pool);

    let runs: Vec<(u32, OwnerId, u8, u32, u32)> = (1..=OWNERS)
        .map(|owner| (3u32, OwnerId(owner), 0u8, 0u32, COMMITTED_PER_OWNER))
        .collect();
    let (demand_tx, demand_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::PrecopyDemand(demand_tx));
    sched.step();
    let listing = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| matches!(req, Request::Owners).then_some(id))
        .expect("PrecopyDemand must list predecessor owners");
    push_completion(&mut pool, listing, Completion::Owners { runs });
    sched.step();

    let demand = demand_rx.try_recv().expect("PrecopyDemand replied");
    assert_eq!(demand.owners, OWNERS as usize);
    let demanded: u64 = demand.regions.iter().map(|(_, bytes)| *bytes).sum();

    // 4 owners * (3 committed + 1 active tail) = 16 SMALL pages (1 cell = 2 MiB)
    // + 4 owners * (1 live + 1 checkpoint) = 8 LARGE pages (8 cells = 16 MiB)
    // -> 9 whole 2 MiB cells = 18 MiB (raw bytes = 2 MiB + 16 MiB = 18 MiB).
    let expected = 9 * LARGE;
    assert_eq!(
        demanded, expected,
        "PrecopyDemand must cover committed + tail + overwritten live+checkpoint rounded to whole \
         Slabs cells"
    );

    let rooms = vec![
        hlse::allocator::Room {
            arena: 0,
            bytes: SMALL,
            align: SMALL,
            enough: OWNERS * u64::from(COMMITTED_PER_OWNER + 1),
        },
        hlse::allocator::Room {
            arena: 0,
            bytes: LARGE,
            align: LARGE,
            enough: OWNERS * 2,
        },
    ];
    assert!(
        sched
            .allocator
            .holds(&[(0, demanded)], &rooms)
            .expect("holds succeeds"),
        "arena sized to PrecopyDemand ({demanded} bytes) must hold all switch-instant pages in \
         Slabs without shortage"
    );
}

/// Verifies `live_shortage_bytes` reflects active unplaced demand on `kv_rw` and immediately
/// drops to zero once the demand resolves (no sticky historical high-water mark).
#[test]
fn live_shortage_bytes_tracks_waiting_demand_and_clears_when_satisfied() {
    let (mut sched, mut pool, _out_rx) = make_dual_scheduler(4, 4);
    sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
    sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig {
        block_size: std::num::NonZeroU32::new(16),
        host_tier: false,
        ..Default::default()
    });
    sched.groups[0]
        .capacity
        .functions
        .insert("prefill".to_owned(), 16);
    sched.groups[0]
        .capacity
        .functions
        .insert("decode".to_owned(), 16);
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    assert_eq!(sched.live_shortage_bytes(0), 0);

    // Admit a 32-token (2-block) request and hold its Grow unanswered.
    let req = proto::request::GenerationRequest {
        request_id: proto::request::RequestId(1),
        trace: 0,
        prompt_token_ids: vec![1; 32],
        multimodal_inputs: Default::default(),
        sampling: Default::default(),
        max_und_tokens: 4,
        priority: 0,
        cache: Default::default(),
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: None,
        extras: Default::default(),
    };
    sched.apply(Message::AddRequest(
        proto::request::Request::Generation(Box::new(req)),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    sched.step();
    let drained = drain_requests(&mut pool);
    for &(id, ref r) in &drained {
        if matches!(r, Request::Attach { .. }) {
            push_completion(&mut pool, id, Completion::Attached { slot: 1 });
        }
    }
    let grow_req = drained
        .into_iter()
        .find_map(|(id, r)| match r {
            Request::Grow { items, .. } => Some((id, items[0].0)),
            _ => None,
        })
        .expect("scheduled batch submits Request::Grow");

    assert!(
        sched.live_shortage_bytes(0) >= 2 * PAGE,
        "live_shortage_bytes must reflect currently unplaced 2-block Grow on kv_rw"
    );

    // Once the Grow completes (placed), live_shortage_bytes drops immediately to 0.
    push_completion(
        &mut pool,
        grow_req.0,
        Completion::Place {
            owner: grow_req.1,
            through: 32,
            blocks: vec![
                (
                    0,
                    0,
                    vec![storage::runtime::Page {
                        arena: 0,
                        offset: 0,
                        bytes: PAGE,
                    }],
                ),
                (
                    0,
                    1,
                    vec![storage::runtime::Page {
                        arena: 0,
                        offset: PAGE,
                        bytes: PAGE,
                    }],
                ),
            ],
        },
    );
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    sched.step();
    assert_eq!(
        sched.live_shortage_bytes(0),
        0,
        "live_shortage_bytes must drop immediately to 0 once demand is satisfied"
    );
}

/// Verifies that when the same `step()` poll batch observes a stalled `SetTarget` `Resized`
/// (`bytes >= current`) followed by a real progress event (`Completion::Evicted { keys: non-empty }`)
/// in the same batch, the later progress clears the arena's stalled marker so `trigger_hold_shrink`
/// still retries `SetTarget` for that arena.
#[test]
fn same_batch_evicted_progress_after_stalled_resize_still_triggers_hold_shrink() {
    let (mut sched, mut pool, _out_rx) = make_dual_scheduler(4, 4);
    sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
    sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig {
        block_size: std::num::NonZeroU32::new(16),
        host_tier: false,
        ..Default::default()
    });
    sched.groups[0]
        .capacity
        .functions
        .insert("prefill".to_owned(), 16);
    sched.groups[0]
        .capacity
        .functions
        .insert("decode".to_owned(), 16);
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    // Install a pending hold_shrink on arena 1 (`kv_ro`: currently 4 * PAGE, target 2 * PAGE).
    sched.hold_shrink(1, 2 * PAGE);
    let _ = drain_requests(&mut pool);

    // Submit a `SetTarget` and an `Evict` through `pair`, then complete BOTH in the same poll
    // batch: (1) stalled `Resized { bytes: 4 * PAGE }` first, (2) real `Evicted` progress second.
    sched.pair.submit(Request::SetTarget {
        arena: 1,
        bytes: 2 * PAGE,
    });
    sched.pair.submit(Request::Evict {
        keys: vec![storage::Key([0xAB; 32])],
    });
    sched.pair.flush(sched.executor.as_ref());
    sched.pair.post().expect("post SetTarget and Evict");
    let sent = drain_requests(&mut pool);
    let resize_id = sent
        .iter()
        .find_map(|(id, req)| matches!(req, Request::SetTarget { arena: 1, .. }).then_some(*id))
        .expect("SetTarget submitted");
    let evict_id = sent
        .iter()
        .find_map(|(id, req)| matches!(req, Request::Evict { .. }).then_some(*id))
        .expect("Evict submitted");

    push_completion(
        &mut pool,
        resize_id,
        Completion::Resized { bytes: 4 * PAGE },
    );
    push_completion(
        &mut pool,
        evict_id,
        Completion::Evicted {
            keys: vec![storage::Key([0xAB; 32])],
        },
    );

    sched.control.take(hlse_core::serving::ControlInput::Pause);
    sched.step();
    let emitted = drain_requests(&mut pool);
    assert!(
        emitted.iter().any(|(_, req)| matches!(
            req,
            Request::SetTarget {
                arena: 1,
                bytes
            } if *bytes == 2 * PAGE
        )),
        "Evicted progress after a same-batch stalled Resized must clear the stalled marker and \
         retry SetTarget(1, 2*PAGE): {emitted:?}"
    );
}

/// Behavioral test for scheduler `CacheDelta` emission (`HANDOFF.md:451-456`):
/// 1. When cache reporting is disabled (`SetCacheReporting(false)`, the default for 1-scheduler
///    deployments), cache mutations emit zero `Output::CacheDelta` messages.
/// 2. Enabling reporting (`SetCacheReporting(true)`) emits a single reset snapshot with the
///    scheduler's exact `CacheKeyScope` and live device/host tier bitmasks.
/// 3. Subsequent device reclaim, host-tier demotion/presence, and `ForgetTier` emit truthful
///    step-coalesced incremental deltas (`reset == false`) with exact tier bitmasks.
/// 4. Disabling reporting (`SetCacheReporting(false)`) stops all delta emission immediately.
#[test]
fn cache_reporting_emits_truthful_snapshot_deltas_and_respects_disable() {
    use hlse_core::contexts::KeyForm;
    use hlse_core::serving::{Catalogue, Input};
    use storage::key::{CACHE_TIER_DEVICE, CACHE_TIER_HOST, key_prefix};

    let (mut sched, mut pool, out_rx) = make_dual_scheduler(16, 16);
    let key_both = Key([0x11; 32]);
    let key_host = Key([0x22; 32]);
    let p_both = key_prefix(&key_both.0);
    let p_host = key_prefix(&key_host.0);

    let drain_deltas = |rx: &Receiver<Output>| -> Vec<proto::request::wire::CacheDelta> {
        let mut out = Vec::new();
        while let Ok(item) = rx.try_recv() {
            if let Output::CacheDelta(delta) = item {
                out.push(delta);
            }
        }
        out
    };

    // 1. Default disabled state: listing device blocks emits ZERO CacheDelta messages.
    finish_initial_listing(&mut sched, &mut pool, vec![(key_both, 0, 16, 0, 1, 0)]);
    assert!(
        drain_deltas(&out_rx).is_empty(),
        "disabled cache reporting must emit zero Output::CacheDelta messages"
    );

    // 2. Enabling reporting emits one full reset snapshot carrying real scope + device tier.
    sched.apply(Message::SetCacheReporting(true));
    sched.step();
    let initial = drain_deltas(&out_rx);
    assert_eq!(initial.len(), 1, "expected one initial reset CacheDelta");
    assert!(initial[0].reset);
    assert_eq!(initial[0].scheduler, 0);
    let wire_scope = initial[0].scope.as_ref().expect("reset carries scope");
    let scope = proto::request::cache_scope_from_wire(wire_scope).expect("valid scope");
    assert_eq!(scope.computation, sched.serving.contexts().computation().0);
    assert_eq!(scope.block_size, 16);
    assert!(
        initial[0]
            .entries
            .iter()
            .any(|e| e.key_prefix == p_both && e.tiers == u32::from(CACHE_TIER_DEVICE)),
        "initial snapshot must report key_both on device tier: {:?}",
        initial[0].entries
    );

    // Idle step with no mutations emits zero deltas.
    sched.step();
    assert!(drain_deltas(&out_rx).is_empty());

    // 3. Populate both device + host tier (`key_both`) and host-only (`key_host`), then flush.
    let id_both = sched
        .blocks
        .catalogue
        .id_of(&key_both)
        .expect("key_both catalogued");
    sched.take(Catalogue::learned(
        0,
        vec![(id_both, hlse_core::key::Key(key_both.0), 0, KeyForm::Prefix)],
        vec![
            (hlse_core::key::Key(key_both.0), 0, KeyForm::Prefix),
            (hlse_core::key::Key(key_host.0), 0, KeyForm::Prefix),
        ],
    ));
    sched.step();
    let tiered_snapshot = drain_deltas(&out_rx);
    assert_eq!(tiered_snapshot.len(), 1);
    assert!(tiered_snapshot[0].reset);
    assert!(
        tiered_snapshot[0]
            .entries
            .iter()
            .any(|e| e.key_prefix == p_both
                && e.tiers == u32::from(CACHE_TIER_DEVICE | CACHE_TIER_HOST)),
        "key_both must report DEVICE|HOST: {:?}",
        tiered_snapshot[0].entries
    );
    assert!(
        tiered_snapshot[0]
            .entries
            .iter()
            .any(|e| e.key_prefix == p_host && e.tiers == u32::from(CACHE_TIER_HOST)),
        "key_host must report HOST only: {:?}",
        tiered_snapshot[0].entries
    );

    // 4. Reclaiming `key_both` from device leaves its host copy intact (`CACHE_TIER_HOST` only).
    sched.take(Input::Reclaim { block: id_both });
    sched.step();
    let reclaimed = drain_deltas(&out_rx);
    assert_eq!(reclaimed.len(), 1);
    assert!(!reclaimed[0].reset);
    assert!(reclaimed[0].scope.is_none());
    assert_eq!(
        reclaimed[0].entries.len(),
        1,
        "only the touched key should be emitted: {:?}",
        reclaimed[0].entries
    );
    assert_eq!(reclaimed[0].entries[0].key_prefix, p_both);
    assert_eq!(reclaimed[0].entries[0].tiers, u32::from(CACHE_TIER_HOST));

    // 5. Forgetting both keys from host tier emits `tiers == 0` for both in one coalesced delta.
    sched.take(Input::ForgetTier {
        digests: vec![
            hlse_core::key::Key(key_both.0),
            hlse_core::key::Key(key_host.0),
        ],
    });
    sched.step();
    let forgotten = drain_deltas(&out_rx);
    assert_eq!(forgotten.len(), 1);
    assert!(!forgotten[0].reset);
    assert!(
        forgotten[0]
            .entries
            .iter()
            .any(|e| e.key_prefix == p_both && e.tiers == 0),
        "forgetting key_both must report tiers=0: {:?}",
        forgotten[0].entries
    );
    assert!(
        forgotten[0]
            .entries
            .iter()
            .any(|e| e.key_prefix == p_host && e.tiers == 0),
        "forgetting key_host must report tiers=0: {:?}",
        forgotten[0].entries
    );

    // 6. Disabling cache reporting silences all further mutations immediately.
    sched.apply(Message::SetCacheReporting(false));
    sched.take(Catalogue::learned(
        0,
        Vec::new(),
        vec![(hlse_core::key::Key(key_host.0), 0, KeyForm::Prefix)],
    ));
    sched.step();
    assert!(
        drain_deltas(&out_rx).is_empty(),
        "disabling cache reporting must immediately stop delta emission"
    );
}

/// A dual-arena target (`kv_rw` 2 pages, `kv_ro` 1 page at its 1-segment floor, no free pool,
/// numbered up to 8 pages) whose migrated continuation from the leaving epoch needs 4 pages of
/// `kv_rw`, once post-switch growth and dual expansion settled without adding a page: the
/// import lacks 2 pages that only the leaving epoch holds. Returns the scheduler, its pool, its
/// outputs, the continuation's owner and every output the scheduler sent so far.
fn short_continuation() -> (Scheduler, QueuePair, Receiver<Output>, OwnerId, Vec<Output>) {
    use super::handoff::ImportPhase;

    // Dual-arena target with `kv_rw = 2` pages, `kv_ro = 1` page (at its 1-segment floor,
    // `free_pool = 0`), numbered up to 8 pages with post-switch growth initially outstanding.
    let (mut sched, mut pool, out_rx) = make_dual_scheduler(2, 1);
    sched.policy.config.lease = None;
    sched.arenas.numbered_bytes.insert(0, 8 * PAGE);
    sched.arenas.part_bytes.insert(0, PAGE);
    sched.arenas.part_bytes.insert(1, PAGE);
    sched
        .handoff
        .transports
        .push(storage::runtime::TransportCode(1));
    sched.groups[0].capacity.slots = 8;
    sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
    sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
    sched.policy.config.max_running_requests = 8;
    finish_initial_listing(&mut sched, &mut pool, Vec::new());
    let _ = drain_requests(&mut pool);

    // Post-switch growth is still outstanding up to 8 pages, so admission accepts a 4-page
    // migrated continuation and parks its import waiting for room.
    sched.apply(Message::Growing(0, Some(8)));
    let cont = proto::request::GenerationRequest {
        request_id: proto::request::RequestId(701),
        trace: 0,
        prompt_token_ids: vec![1; 65],
        multimodal_inputs: proto::request::MultimodalInputs::default(),
        sampling: proto::request::SamplingParams::default(),
        max_und_tokens: 8,
        priority: 0,
        cache: proto::request::CachePolicy {
            resume: Some(proto::request::CacheResume {
                epoch: sched.policy.epoch + 1,
                request_id: 701,
                num_computed_tokens: 64,
            }),
            ..proto::request::CachePolicy::default()
        },
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: Some(proto::request::Lend {
            endpoint: None,
            session: 9,
            owner: 42,
            tokens: 64,
            root: Some(sched.lend_root(0)),
        }),
        extras: Default::default(),
    };
    sched.apply(Message::AddRequest(
        proto::request::Request::Generation(Box::new(cont)),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));

    // Pump scheduler steps until off-thread chain hashing completes, answering pipelined
    // `Attach` and `Take` requests so the handoff reaches `ImportPhase::Handoff`.
    let mut attached_owner = None;
    let mut take_answered = false;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while (attached_owner.is_none() || !take_answered) && std::time::Instant::now() < deadline {
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                Request::Attach { owner, .. } => {
                    attached_owner = Some(owner);
                    push_completion(&mut pool, id, Completion::Attached { slot: 0 });
                }
                Request::Take { .. } => {
                    take_answered = true;
                    push_completion(&mut pool, id, Completion::Taken { blocks: Vec::new() });
                }
                _ => {}
            }
        }
    }
    let owner = attached_owner.expect("continuation attached");
    sched.step();
    assert!(
        matches!(
            sched.handoff.imports.get(&owner).map(|p| &p.phase),
            Some(ImportPhase::Handoff { .. })
        ),
        "handoff must stay parked while post-switch growth is still outstanding"
    );
    let mut outputs: Vec<Output> = out_rx.try_iter().collect();
    assert!(
        !outputs
            .iter()
            .any(|out| matches!(out, Output::DrainFailed(_))),
        "must not emit DrainFailed while Message::Growing is still active: {outputs:?}"
    );

    // Post-switch growth and dual-arena expansion both settle without adding a page
    // (`Message::CancelExpand` + `Message::Growing(0, None)`): the 4-page import exceeds the
    // 2-page `kv_rw` with `ro` at its 1-segment floor and `free_pool == 0`.
    let flight_id = sched
        .arenas
        .expand
        .active_flight_id(0)
        .map_or(ExpandFlightId::Policy(1), ExpandFlightId::Policy);
    sched.apply(Message::CancelExpand {
        target: 0,
        flight_id,
        free_units: Some((0, 1)),
        donor_pinned: true,
    });
    sched.apply(Message::Growing(0, None));
    sched.step();
    outputs.extend(out_rx.try_iter());
    (sched, pool, out_rx, owner, outputs)
}

/// While its epoch takes requests over, a continuation whose import lacks room that only the
/// leaving epoch holds asks for exactly the bytes its arena lacks (the writable half's need less
/// its capacity, what it holds and what imports in flight reserve), on the read-only half the
/// writable half takes its segments from, and waits for the answer: it neither fails the update
/// nor asks again while the demand is unanswered.
#[test]
fn a_short_continuation_demands_the_exact_bytes_its_arena_lacks_once() {
    use super::handoff::ImportPhase;

    let (mut sched, mut pool, out_rx, owner, outputs) = short_continuation();
    assert!(
        !outputs
            .iter()
            .any(|out| matches!(out, Output::DrainFailed(_))),
        "a continuation waiting for its demand's answer must not fail the update: {outputs:?}"
    );
    let demands: Vec<(u8, u64, u64)> = outputs
        .iter()
        .filter_map(|out| match out {
            Output::Demand {
                region,
                bytes,
                baseline,
            } => Some((*region, *bytes, *baseline)),
            _ => None,
        })
        .collect();
    assert_eq!(
        demands,
        vec![(1, 2 * PAGE, 3 * PAGE)],
        "the import lacks 2 pages of kv_rw, asked of kv_ro past the 3-page dual-pair baseline (2 rw + 1 ro)"
    );
    assert!(matches!(
        sched.handoff.imports.get(&owner).map(|p| &p.phase),
        Some(ImportPhase::Handoff { .. })
    ));

    // Further passes over the waiting import ask nothing more of the region before the answer.
    for _ in 0..3 {
        sched.submit_roomed_imports();
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            if let Request::Lease { .. } = req {
                push_completion(&mut pool, id, Completion::Done);
            }
        }
    }
    let again: Vec<Output> = out_rx
        .try_iter()
        .filter(|out| matches!(out, Output::Demand { .. } | Output::DrainFailed(_)))
        .collect();
    assert!(
        again.is_empty(),
        "a region has one unanswered demand at a time: {again:?}"
    );
}

/// A given demand grew the read-only half before its answer: the import is judged again and the
/// dual expansion shifts the new segments across the frontier to the writable half, with no
/// update failed.
#[test]
fn a_given_demand_resumes_the_import_through_the_dual_expansion() {
    let (mut sched, mut pool, out_rx, _owner, _) = short_continuation();
    let _ = drain_requests(&mut pool);

    // The engine head granted 2 more pages of kv_ro and resized the region to them.
    sched.arenas.numbered_bytes.insert(1, 8 * PAGE);
    let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Resize(1, 3, reply_tx));
    sched.step();
    for (id, req) in drain_requests(&mut pool) {
        match req {
            Request::Lease { .. } => push_completion(&mut pool, id, Completion::Done),
            Request::SetTarget { arena: 1, .. } => {
                push_completion(&mut pool, id, Completion::Resized { bytes: 3 * PAGE });
            }
            _ => {}
        }
    }
    sched.step();
    assert_eq!(reply_rx.try_recv(), Ok(3));

    sched.apply(Message::Answered {
        region: 1,
        refusal: None,
    });
    sched.step();
    let outputs: Vec<Output> = out_rx.try_iter().collect();
    assert!(
        !outputs
            .iter()
            .any(|out| matches!(out, Output::DrainFailed(_))),
        "a given demand must not fail the update: {outputs:?}"
    );
    assert!(
        outputs.iter().any(|out| matches!(
            out,
            Output::ExpandArena {
                target: 0,
                donor: 1,
                ..
            }
        )),
        "the import must continue by shifting kv_ro's new segments to kv_rw: {outputs:?}"
    );
}

/// When an arena's raw free bytes (`capacity - held`) cover `need`, yet a real slab-fragmentation
/// shortage (`shortage` non-empty) prevented placing a page of a needed slab size, `demand_room`
/// must demand the exact slab shortfall (and return `true` to defer instead of spinning while the
/// demand is in flight).
#[test]
fn demand_room_demands_slab_shortage_when_raw_free_bytes_cover_need() {
    let (mut sched, _pool, out_rx, _owner, _) = short_continuation();
    // Clear the initial demand from `short_continuation()` so we test a fresh slab-fragmented
    // shortage where raw free bytes on `kv_rw` (arena 0) >= `need`.
    sched.arenas.demands.clear();
    let _ = out_rx.try_iter().collect::<Vec<_>>();

    let (held, capacity) = sched.allocator.usage(0);
    let room = capacity.saturating_sub(held);
    assert!(
        room >= PAGE,
        "fixture kv_rw should have at least 1 free page"
    );

    let needs = HashMap::from([(0u32, PAGE)]);
    let in_flight = HashMap::new();
    let shortage = HashMap::from([(0u32, PAGE)]);

    // Without `shortage`, raw byte check sees `room >= PAGE` and asks nothing.
    assert!(!sched.demand_room(&needs, &in_flight, None));
    assert!(out_rx.try_iter().next().is_none());

    // With slab-aware `shortage`, `demand_room` demands exact `PAGE` on donor `kv_ro` (region 1)
    // and returns `true` so `relief.rs` defers instead of spinning `Grow -> Shortage`.
    assert!(sched.demand_room(&needs, &in_flight, Some(&shortage)));
    let demands: Vec<(u8, u64, u64)> = out_rx
        .try_iter()
        .filter_map(|out| match out {
            Output::Demand {
                region,
                bytes,
                baseline,
            } => Some((region, bytes, baseline)),
            _ => None,
        })
        .collect();
    assert_eq!(demands, vec![(1, PAGE, 3 * PAGE)]);

    // While that demand is in flight, repeated calls with `shortage` continue returning `true`
    // without emitting duplicate demands.
    assert!(sched.demand_room(&needs, &in_flight, Some(&shortage)));
    assert!(out_rx.try_iter().next().is_none());
}

/// Regression for shared-`kv_ro` cross-epoch `Output::Demand`: when `kv_ro` (region 1) is shared
/// with a co-resident epoch (`region_sessions(1) > 1`), `DualExpandPolicy` forbids `RoToRw`
/// migration across `kv_ro`, so a `kv_rw` (region 0) shortfall must demand directly on epoch-private
/// `kv_rw` with `baseline == bytes(0)` instead of demanding on `kv_ro`. If `region_sessions(1)`
/// later drops to `1` while that `kv_rw` demand is still unanswered, `arena_demanding(0)` must
/// remain `true` until `Message::Answered { region: 0, .. }` arrives.
#[test]
fn demand_room_targets_rw_directly_when_kv_ro_is_shared_and_tracks_demand_across_session_drop() {
    let (mut sched, _pool, out_rx, _owner, _) = short_continuation();
    sched.arenas.demands.clear();
    let _ = out_rx.try_iter().collect::<Vec<_>>();

    // Mark `kv_ro` (region 1) as shared across two co-resident epochs (`region_sessions == 2`).
    sched.apply(Message::RegionSessions(1, 2, 1));

    let needs = HashMap::from([(0u32, PAGE)]);
    let in_flight = HashMap::new();
    let shortage = HashMap::from([(0u32, PAGE)]);

    assert!(sched.demand_room(&needs, &in_flight, Some(&shortage)));
    let demands: Vec<(u8, u64, u64)> = out_rx
        .try_iter()
        .filter_map(|out| match out {
            Output::Demand {
                region,
                bytes,
                baseline,
            } => Some((region, bytes, baseline)),
            _ => None,
        })
        .collect();
    assert_eq!(
        demands,
        vec![(0, PAGE, 2 * PAGE)],
        "shared kv_ro must emit Output::Demand on epoch-private kv_rw (region 0) with rw-only baseline"
    );
    assert!(sched.arena_demanding(0));

    // Even if `kv_ro` becomes unshared before `region 0`'s demand is answered, `arena_demanding(0)`
    // still sees the in-flight `kv_rw` demand.
    sched.apply(Message::RegionSessions(1, 1, 2));
    assert!(
        sched.arena_demanding(0),
        "in-flight kv_rw demand must remain visible after RegionSessions drops to 1"
    );

    // Once `region 0` is answered, `region 0` is removed from `demands` and waking the short
    // continuation under now-unshared `kv_ro` (`region_sessions(1) == 1`) routes the fresh demand
    // to `kv_ro` (region 1) with the combined dual baseline `bytes(0) + bytes(1)`.
    sched.apply(Message::Answered {
        region: 0,
        refusal: None,
    });
    assert!(
        !sched.arenas.demands.contains_key(&0),
        "Message::Answered(0) must clear region 0's pending demand"
    );
    let unshared_demands: Vec<(u8, u64, u64)> = out_rx
        .try_iter()
        .filter_map(|out| match out {
            Output::Demand {
                region,
                bytes,
                baseline,
            } => Some((region, bytes, baseline)),
            _ => None,
        })
        .collect();
    assert_eq!(
        unshared_demands.len(),
        1,
        "waking the short continuation after region 0 answered must emit one unshared demand: {unshared_demands:?}"
    );
    assert_eq!(unshared_demands[0].0, 1);
    assert_eq!(unshared_demands[0].2, 3 * PAGE);
    assert!(sched.arena_demanding(0));
}

/// A refused demand states its exact shortfall and fails the update (`Output::DrainFailed`, so
/// `EpochLoop` reports `FaultKind::Drain` and the update rolls back); the import no room will
/// hold then submits a zero-page `Request::Import { tables: [] }` that returns the lender's
/// standing lend instead of waiting forever.
#[test]
fn a_refused_demand_fails_the_update_with_its_shortfall_and_returns_the_lend() {
    use super::handoff::ImportPhase;

    let (mut sched, mut pool, out_rx, owner, _) = short_continuation();
    sched.apply(Message::Answered {
        region: 1,
        refusal: Some(super::Refusal {
            shortfall: 2 * PAGE,
            cause: "the leaving epoch's release plan leaves the demand short".to_owned(),
        }),
    });
    sched.step();

    let failures: Vec<String> = out_rx
        .try_iter()
        .filter_map(|out| match out {
            Output::DrainFailed(reason) => Some(reason),
            _ => None,
        })
        .collect();
    let shortfall = (2 * PAGE).to_string();
    assert!(
        failures.iter().any(|reason| reason.contains(&shortfall)),
        "a refused demand must fail the update with its exact shortfall: {failures:?}"
    );
    let return_req = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| match req {
            Request::Import {
                owner: rpc_owner,
                tables,
                lender,
                follow: false,
                ..
            } if rpc_owner == owner && tables.is_empty() && lender.owner == OwnerId(42) => Some(id),
            _ => None,
        });
    let return_id = return_req.expect(
        "unrecoverable handoff must submit zero-page Request::Import to return standing lend",
    );
    assert!(matches!(
        sched.handoff.imports.get(&owner).map(|p| &p.phase),
        Some(ImportPhase::Returning { .. })
    ));

    // Once the zero-page lend-return completes, `ImportPhase::Returning` cleans up cleanly.
    push_completion(
        &mut pool,
        return_id,
        Completion::Imported { pages: Vec::new() },
    );
    sched.step();
    assert!(!sched.handoff.imports.contains_key(&owner));
}

/// Rollback `Message::Resume` during a stuck drain (including with `kv_cache_config.lease == None`)
/// must immediately cancel `lifecycle.draining`, drop `drain.reply` so the detached waiter
/// unblocks, uncordon `Serving`, and resume accepting new requests.
#[test]
fn resume_cancels_stuck_drain_immediately_and_resumes_serving() {
    let (mut sched, mut pool, _out_rx) = make_dual_scheduler(8, 8);
    sched.policy.config.lease = None;
    sched.groups[0].capacity.slots = 8;
    sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
    sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
    sched.policy.config.max_running_requests = 8;
    finish_initial_listing(&mut sched, &mut pool, Vec::new());
    let _ = drain_requests(&mut pool);

    // Start a lending drain with a standing lent owner keeping the drain open while an
    // in-flight batch is simulated on group 0.
    let (drain_tx, drain_rx) = crossbeam_channel::bounded(1);
    sched.lifecycle.drain = Some(lifecycle::DrainHandles {
        reply: drain_tx,
        cause: MigrationCause::Drain,
        deadline: Some(sched.clock.now()),
        fallback: None,
    });
    sched
        .control
        .take(hlse_core::serving::ControlInput::BeginDrain {
            shrink: true,
            lend: true,
        });
    while sched.control.next().is_some() {}
    sched
        .control
        .take(hlse_core::serving::ControlInput::RecordDrainLent {
            owner: OwnerId(99).0,
            request: proto::request::RequestId(501),
        });
    sched.groups[0].in_flight = 1;
    sched.take(hlse_core::serving::Input::Drain {
        deadline: None,
        lend: true,
        fallback: None,
        wave_limit: Some(usize::MAX),
    });
    sched.perform();
    // The drain's reply may not have fired yet while the drain is stuck.
    assert!(matches!(
        drain_rx.try_recv(),
        Err(crossbeam_channel::TryRecvError::Empty)
    ));

    // Rollback `Message::Resume` arrives while the drain is still stuck:
    // immediately cancels the drain, drops its reply (disconnected, not parked), and uncordons.
    sched.groups[0].in_flight = 0;
    sched.apply(Message::Resume);
    assert!(!sched.control.is_draining());
    assert!(!sched.control.is_paused());
    assert!(matches!(
        drain_rx.try_recv(),
        Err(crossbeam_channel::TryRecvError::Disconnected)
    ));

    // A fresh request submitted after rollback `Resume` is admitted immediately (not rejected as
    // draining).
    let fresh = proto::request::GenerationRequest {
        request_id: proto::request::RequestId(702),
        trace: 0,
        prompt_token_ids: vec![1; 16],
        multimodal_inputs: proto::request::MultimodalInputs::default(),
        sampling: proto::request::SamplingParams::default(),
        max_und_tokens: 4,
        priority: 0,
        cache: proto::request::CachePolicy::default(),
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: None,
        extras: Default::default(),
    };
    sched.apply(Message::AddRequest(
        proto::request::Request::Generation(Box::new(fresh)),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    sched.step();
    assert!(
        sched.requests.contains_key(&proto::request::RequestId(702)),
        "scheduler must admit fresh requests immediately after Resume cancels a stuck drain"
    );
}

/// A same-epoch P/D continuation (`cache.resume.epoch == sched.policy.epoch`) that cannot fit —
/// either rejected before `Attach` (`exceeds_capacity`) or settled in `submit_roomed_imports` —
/// must return its standing lend via zero-page `Request::Import { tables: [] }` so `lease == None`
/// never leaks prefill pages, yet must NEVER emit `Output::DrainFailed` (which would roll back an
/// unrelated `Stage::Trial` update).
#[test]
fn same_epoch_pd_handoff_cannot_fit_returns_lend_without_drain_failed() {
    let (mut sched, mut pool, out_rx, stamped) = make_dual_scheduler_stamped(2, 1);
    sched.policy.config.lease = None;
    sched.arenas.numbered_bytes.insert(0, 8 * PAGE);
    sched.arenas.part_bytes.insert(0, PAGE);
    sched.arenas.part_bytes.insert(1, PAGE);
    sched
        .handoff
        .transports
        .push(storage::runtime::TransportCode(1));
    sched.groups[0].capacity.slots = 8;
    sched.groups[0].mapped_slots = 8;
    sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
    sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
    sched.policy.config.max_running_requests = 8;
    finish_initial_listing(&mut sched, &mut pool, Vec::new());
    let _ = drain_requests(&mut pool);

    // 1. Pre-attach `exceeds_capacity` rejection for a same-epoch P/D continuation: prompt (256
    //    tokens -> 16 pages) exceeds `numbered_bytes` (8 pages).
    let oversized_pd = proto::request::GenerationRequest {
        request_id: proto::request::RequestId(710),
        trace: 0,
        prompt_token_ids: vec![2; 256],
        multimodal_inputs: proto::request::MultimodalInputs::default(),
        sampling: proto::request::SamplingParams::default(),
        max_und_tokens: 4,
        priority: 0,
        cache: proto::request::CachePolicy {
            resume: Some(proto::request::CacheResume {
                epoch: sched.policy.epoch,
                request_id: 710,
                num_computed_tokens: 240,
            }),
            ..proto::request::CachePolicy::default()
        },
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: Some(proto::request::Lend {
            endpoint: None,
            session: 9,
            owner: 7100,
            tokens: 240,
            root: Some(sched.lend_root(0)),
        }),
        extras: Default::default(),
    };
    sched.apply(Message::AddRequest(
        proto::request::Request::Generation(Box::new(oversized_pd)),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    let mut returned_7100 = false;
    let mut transient_owner = None;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !returned_7100 && std::time::Instant::now() < deadline {
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                Request::Attach { owner, .. } => {
                    transient_owner = Some(owner);
                    push_completion(&mut pool, id, Completion::Attached { slot: 0 });
                }
                Request::Import {
                    owner,
                    tables,
                    lender,
                    follow,
                    ..
                } if tables.is_empty() && !follow && lender.owner == OwnerId(7100) => {
                    returned_7100 = true;
                    assert_eq!(Some(owner), transient_owner);
                    push_completion(&mut pool, id, Completion::Imported { pages: Vec::new() });
                }
                _ => {}
            }
        }
    }
    assert!(
        returned_7100,
        "exceeds_capacity rejection must return standing lend via zero-page Import"
    );
    // Transient returning owner must be detached and release its held slot.
    sched.step();
    let to_submit = std::mem::take(&mut *stamped.lock().unwrap());
    if !to_submit.is_empty() {
        sched.apply(Message::Submit(to_submit));
    }
    sched.step();
    let detach_reqs = drain_requests(&mut pool);
    let detach_id = detach_reqs
        .iter()
        .find_map(|(id, req)| {
            matches!(req, Request::Detach { owner, .. } if Some(*owner) == transient_owner)
                .then_some(*id)
        })
        .expect("transient returning owner must submit Request::Detach");
    push_completion(&mut pool, detach_id, Completion::Done);
    sched.step();
    assert_eq!(
        sched.groups[0].held, 0,
        "transient return slot must be released"
    );

    // 2. Settled arena shortage for a same-epoch P/D continuation: returns lend, emits ZERO
    //    `Output::DrainFailed`.
    sched.apply(Message::Growing(0, Some(8)));
    let settled_pd = proto::request::GenerationRequest {
        request_id: proto::request::RequestId(711),
        trace: 0,
        prompt_token_ids: vec![3; 65],
        multimodal_inputs: proto::request::MultimodalInputs::default(),
        sampling: proto::request::SamplingParams::default(),
        max_und_tokens: 4,
        priority: 0,
        cache: proto::request::CachePolicy {
            resume: Some(proto::request::CacheResume {
                epoch: sched.policy.epoch,
                request_id: 711,
                num_computed_tokens: 64,
            }),
            ..proto::request::CachePolicy::default()
        },
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: Some(proto::request::Lend {
            endpoint: None,
            session: 9,
            owner: 7110,
            tokens: 64,
            root: Some(sched.lend_root(0)),
        }),
        extras: Default::default(),
    };
    sched.apply(Message::AddRequest(
        proto::request::Request::Generation(Box::new(settled_pd)),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    let mut attached = false;
    let mut take_done = false;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while (!attached || !take_done) && std::time::Instant::now() < deadline {
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                Request::Attach { .. } => {
                    attached = true;
                    push_completion(&mut pool, id, Completion::Attached { slot: 0 });
                }
                Request::Take { .. } => {
                    take_done = true;
                    push_completion(&mut pool, id, Completion::Taken { blocks: Vec::new() });
                }
                _ => {}
            }
        }
    }
    sched.step();
    let flight_id = sched
        .arenas
        .expand
        .active_flight_id(0)
        .map_or(ExpandFlightId::Policy(1), ExpandFlightId::Policy);
    sched.apply(Message::CancelExpand {
        target: 0,
        flight_id,
        free_units: Some((0, 1)),
        donor_pinned: true,
    });
    sched.apply(Message::Growing(0, None));
    sched.step();
    let reqs = drain_requests(&mut pool);
    assert!(
        reqs.iter().any(|(_, req)| matches!(
            req,
            Request::Import { tables, lender, follow: false, .. }
                if tables.is_empty() && lender.owner == OwnerId(7110)
        )),
        "same-epoch P/D handoff must still return its standing lend when arena cannot fit: {reqs:?}"
    );
    while let Ok(out) = out_rx.try_recv() {
        assert!(
            !matches!(out, Output::DrainFailed(_)),
            "same-epoch P/D handoff must never emit Output::DrainFailed: {out:?}"
        );
    }
}

/// Verifies monotonic versioning and flight-ID scoping on the lock-free `DualExpandPolicy` mirror:
/// 1. Stale `PoolCapacity`, `PoolFree`, and `RegionSessions` messages with lower version numbers
///    are rejected without overwriting newer mirror state or failing the scheduler;
/// 2. Stale `CancelExpand` carrying a mismatched `Policy` or `PrivateQuota` flight ID does not
///    cancel an active newer flight, while matching `CancelExpand { free_units: None }` settles
///    the flight cleanly without wiping live `free_units`.
#[test]
fn dual_mirror_rejects_stale_versions_and_mismatched_flight_ids() {
    let (mut sched, mut pool, out_rx) = make_dual_scheduler(4, 4);
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    // 1. Apply fresh versioned mirror state (`version = 10` for pool, `version = 20` for sessions).
    sched.apply(Message::PoolCapacity(0, 12, 10));
    sched.apply(Message::PoolFree(0, 4, 10));
    sched.apply(Message::RegionSessions(0, 1, 20));
    sched.apply(Message::RegionSessions(1, 1, 20));
    assert!(!sched.control.is_stopped());
    assert_eq!(sched.arenas.expand.free_units(0), Some(4));
    assert_eq!(sched.free_pool_bytes(0, 1).unwrap(), 4 * PAGE);
    assert_eq!(sched.arenas.region_sessions.get(&1), Some(&(1, 20)));

    // Out-of-order stale snapshots (`version = 9` / `19`) must be ignored without corrupting state.
    sched.apply(Message::PoolCapacity(0, 8, 9));
    sched.apply(Message::PoolFree(0, 0, 9));
    sched.apply(Message::RegionSessions(1, 2, 19));
    assert!(!sched.control.is_stopped());
    assert_eq!(
        sched.arenas.expand.free_units(0),
        Some(4),
        "stale PoolFree/PoolCapacity must not overwrite newer mirror snapshot"
    );
    assert_eq!(
        sched.arenas.region_sessions.get(&1),
        Some(&(1, 20)),
        "stale RegionSessions must not overwrite newer session count"
    );

    // 2. Policy flight: mismatched flight ID must not cancel active expansion; matching flight ID
    //    with `free_units: None` cancels the flight while preserving `free_units == 4`.
    assert!(sched.expand_arena(0, PAGE));
    let policy_flight = match out_rx.try_recv() {
        Ok(Output::ExpandArena {
            target: 0,
            flight_id: ExpandFlightId::Policy(id),
            ..
        }) => id,
        other => panic!("expected Policy ExpandArena(0), got {other:?}"),
    };
    assert!(sched.arenas.expand.is_expanding(0));

    sched.apply(Message::CancelExpand {
        target: 0,
        flight_id: ExpandFlightId::Policy(policy_flight + 99),
        free_units: Some((0, 11)),
        donor_pinned: true,
    });
    assert!(
        sched.arenas.expand.is_expanding(0),
        "stale Policy CancelExpand with mismatched flight ID must not cancel active flight"
    );
    assert_eq!(
        sched.arenas.expand.free_units(0),
        Some(4),
        "mismatched CancelExpand must not alter free_units"
    );

    sched.apply(Message::CancelExpand {
        target: 0,
        flight_id: ExpandFlightId::Policy(policy_flight),
        free_units: None,
        donor_pinned: false,
    });
    assert!(!sched.arenas.expand.is_expanding(0));
    assert_eq!(
        sched.arenas.expand.free_units(0),
        Some(4),
        "CancelExpand with free_units: None must preserve existing free_units"
    );

    // 3. Epoch-private quota flight under shared `kv_ro` (`ro_sessions == 2`): issued directly by
    //    `DualExpandPolicy` with monotonic `ExpandFlightId::Policy`; mismatched flight ID leaves
    //    active flight intact, matching flight ID settles and marks `rw_quota_exhausted`.
    sched.apply(Message::PoolFree(0, 0, 11));
    sched.apply(Message::RegionSessions(1, 2, 21));
    assert!(sched.expand_arena(0, PAGE));
    let quota_flight = match out_rx.try_recv() {
        Ok(Output::ExpandArena {
            target: 0,
            flight_id: ExpandFlightId::Policy(id),
            ..
        }) => id,
        other => panic!("expected Policy ExpandArena(0), got {other:?}"),
    };
    assert_eq!(sched.arenas.expand.active_flight_id(0), Some(quota_flight));

    sched.apply(Message::CancelExpand {
        target: 0,
        flight_id: ExpandFlightId::Policy(quota_flight + 7),
        free_units: None,
        donor_pinned: false,
    });
    assert_eq!(
        sched.arenas.expand.active_flight_id(0),
        Some(quota_flight),
        "stale CancelExpand must not clear newer active private-quota flight"
    );
    assert!(!sched.arenas.expand.rw_quota_exhausted(0));

    sched.apply(Message::CancelExpand {
        target: 0,
        flight_id: ExpandFlightId::Policy(quota_flight),
        free_units: None,
        donor_pinned: false,
    });
    assert_eq!(sched.arenas.expand.active_flight_id(0), None);
    assert!(sched.arenas.expand.rw_quota_exhausted(0));
    assert!(!sched.control.is_stopped());
}

/// Verifies missing dual-arena mirror metadata or zero `part_bytes` fails explicitly with
/// `Error::Storage` instead of fabricating `0`/`1` defaults.
#[test]
fn dual_mirror_missing_arena_or_zero_part_bytes_fails_explicitly_instead_of_fabricating_defaults() {
    // 1. Constructing a dual-arena scheduler with `part_bytes == 0` fails with `Error::Storage`.
    let mut pool = QueuePair::create(1 << 20, 1).unwrap();
    let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
    let mut scratch = Vec::new();
    while pool.next_request(&mut scratch).unwrap() {}
    let group_id = GroupId(0);
    let layout = Open {
        oldest: runtime::VERSIONS.oldest(),
        newest: Some(runtime::VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: vec![
            Region {
                name: "kv-rw".to_owned(),
                tier: Medium::Device,
                space: "kv".to_owned(),
                unit_bytes: PAGE,
                part_bytes: 0,
                reserved: 0,
                units: 4,
                limit: 8,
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
                units: 4,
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
        regions: vec![(0, 4), (1, 4), (2, 4)],
        segments: vec![Segments::default(); 3],
        limits: vec![8, 8, 4],
        registers: vec![Registers { completed: vec![0] }],
        session: 1,
        version: Some(runtime::VERSIONS.newest()),
        transports: Vec::new(),
    };
    let group_cfg = proto::config::WorkerGroupConfig::data_parallel(
        &["localhost".to_owned()],
        DeviceKind::Cpu,
        1,
        1,
        2,
        BTreeMap::new(),
    )
    .remove(0);
    let (out_tx, _out_rx) = crossbeam_channel::unbounded();
    let err = Scheduler::new(
        proto::config::SchedulerConfig::default(),
        proto::request::GenerationLimits::default(),
        &layout,
        &opened,
        0,
        engine,
        vec![(group_cfg, capacity())],
        built_in(),
        Box::new(RecordingExecutor::default()),
        out_tx,
        Arc::new(Generations::new(1, 1)),
        tuned(),
    )
    .err()
    .expect("zero part_bytes on dual-arena region must return Err(Error::Storage)");
    assert!(
        matches!(err, Error::Storage(_)),
        "expected Error::Storage, got {err:?}"
    );

    // 2. Unknown arena in `PoolCapacity`, `PoolFree`, `RegionSessions`, and `CancelExpand` fails
    //    explicitly via `Output::Failed(Error::Storage(_))` and stops the scheduler.
    for (label, msg) in [
        ("PoolCapacity", Message::PoolCapacity(99, 4, 1)),
        ("PoolFree", Message::PoolFree(99, 2, 1)),
        ("RegionSessions", Message::RegionSessions(99, 1, 1)),
        (
            "CancelExpand",
            Message::CancelExpand {
                target: 99,
                flight_id: ExpandFlightId::Policy(1),
                free_units: None,
                donor_pinned: false,
            },
        ),
    ] {
        let (mut sched, mut pool, out_rx) = make_dual_scheduler(4, 4);
        finish_initial_listing(&mut sched, &mut pool, Vec::new());
        sched.apply(msg);
        assert!(
            sched.control.is_stopped(),
            "{label} for unregistered arena must stop scheduler"
        );
        let mut saw_storage_failure = false;
        while let Ok(out) = out_rx.try_recv() {
            if matches!(out, Output::Failed(Error::Storage(_))) {
                saw_storage_failure = true;
            }
        }
        assert!(
            saw_storage_failure,
            "{label} for unregistered arena must emit Output::Failed(Error::Storage)"
        );
    }
}

/// Verifies P0-2 Path A (`Scheduler::resume` returns standing `drain.lent` owners via zero-page
/// self-`Request::Import` so `kv_cache_config.lease == None` never leaks GPU KV pages or
/// `handoffs.lends`) and P0-3a/b/c (`import_cannot_fit_settled` waits while `exec.detaching` is
/// non-empty or dual partner `ro` is resizing, and `import_short` does not fast-retry livelock
/// when `rollback_pages` yields zero net room gain).
#[test]
fn resume_returns_standing_drain_lends_and_guards_settled_shortage() {
    let (mut sched, mut pool, out_rx) = make_dual_scheduler(4, 2);
    sched.policy.config.lease = None;
    sched.handoff.session = 55;
    sched.arenas.numbered_bytes.insert(0, 8 * PAGE);
    sched.arenas.part_bytes.insert(0, PAGE);
    sched.arenas.part_bytes.insert(1, PAGE);
    sched
        .handoff
        .transports
        .push(storage::runtime::TransportCode(1));
    sched.groups[0].capacity.slots = 8;
    sched.groups[0].mapped_slots = 8;
    sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
    sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
    sched.policy.config.max_running_requests = 8;
    finish_initial_listing(&mut sched, &mut pool, Vec::new());
    let _ = drain_requests(&mut pool);

    // 1. A drain with the standing lent owner 9001, cancelled by `Message::Resume`, ends the lend
    //    by the lender's `Detach` of that owner, and attaches no owner for it: the lend's end
    //    takes no slot row.
    let (reply_tx, _reply_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Drain(
        proto::request::MigrationCause::Drain,
        None,
        true,
        true,
        reply_tx,
    ));
    assert!(sched.control.is_draining());
    sched
        .control
        .take(hlse_core::serving::ControlInput::RecordDrainLent {
            owner: OwnerId(9001).0,
            request: proto::request::RequestId(9001),
        });
    sched.apply(Message::Resume);
    sched.step();
    let reqs = drain_requests(&mut pool);
    assert!(
        reqs.iter().any(|(_, req)| matches!(
            req,
            Request::Detach { owner, .. } if *owner == OwnerId(9001)
        )),
        "Resume cancelling a drain must end its standing lend by detaching the lent owner: {reqs:?}"
    );
    assert!(
        !reqs
            .iter()
            .any(|(_, req)| matches!(req, Request::Attach { .. })),
        "the end of a standing lend must take no slot row: {reqs:?}"
    );

    // 2. P0-3a & P0-3b: Cross-epoch handoff needing 3 pages while 2 pages are held (4 total, 2
    //    free) must NOT emit `Output::DrainFailed` while `exec.detaching` is non-empty (e.g.
    //    just-abandoned follower) OR while dual partner `ro` (arena 1) is resizing.
    let (h_id, h_owner) = (proto::request::RequestId(9002), OwnerId(9002));
    push_completion(
        &mut pool,
        RequestId(0),
        Completion::Upcall {
            question: 1,
            migrate: false,
            arena: Some(0),
            demands: Vec::new(),
            held: Some(vec![
                Page {
                    arena: 0,
                    offset: 0,
                    bytes: PAGE,
                },
                Page {
                    arena: 0,
                    offset: PAGE,
                    bytes: PAGE,
                },
            ]),
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);
    sched
        .control
        .take(hlse_core::serving::ControlInput::StartDetach {
            owner: OwnerId(8888).0,
            home: 0,
        });
    let (resize_tx, _resize_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Resize(1, 1, resize_tx));
    sched.step();
    let resize_reqs = drain_requests(&mut pool);
    let ro_resize_id = resize_reqs
        .iter()
        .find_map(|(id, req)| matches!(req, Request::SetTarget { arena: 1, .. }).then_some(*id))
        .expect("partner ro SetTarget submitted");
    let cont = proto::request::GenerationRequest {
        request_id: h_id,
        trace: 0,
        prompt_token_ids: vec![4; 49],
        multimodal_inputs: proto::request::MultimodalInputs::default(),
        sampling: proto::request::SamplingParams::default(),
        max_und_tokens: 4,
        priority: 0,
        cache: proto::request::CachePolicy {
            resume: Some(proto::request::CacheResume {
                epoch: sched.policy.epoch + 1,
                request_id: h_id.0,
                num_computed_tokens: 48,
            }),
            ..proto::request::CachePolicy::default()
        },
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: Some(proto::request::Lend {
            endpoint: None,
            session: 9,
            owner: h_owner.0,
            tokens: 48,
            root: Some(sched.lend_root(0)),
        }),
        extras: Default::default(),
    };
    sched.apply(Message::AddRequest(
        proto::request::Request::Generation(Box::new(cont)),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    let mut attached_owner = None;
    let mut take_done = false;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while (attached_owner.is_none() || !take_done) && std::time::Instant::now() < deadline {
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                Request::Attach { owner, .. } => {
                    attached_owner = Some(owner);
                    push_completion(&mut pool, id, Completion::Attached { slot: 0 });
                }
                Request::Take { .. } => {
                    take_done = true;
                    push_completion(&mut pool, id, Completion::Taken { blocks: Vec::new() });
                }
                _ => {}
            }
        }
    }
    let owner = attached_owner.expect("attached");
    sched.step();
    while let Ok(out) = out_rx.try_recv() {
        assert!(
            !matches!(out, Output::DrainFailed(_)),
            "must not emit DrainFailed while exec.detaching or partner ro resizing is active: {out:?}"
        );
    }

    // Complete partner ro resizing while keeping exec.detaching non-empty -> STILL must not fail.
    push_completion(&mut pool, ro_resize_id, Completion::Resized { bytes: PAGE });
    sched.step();
    while let Ok(out) = out_rx.try_recv() {
        assert!(
            !matches!(out, Output::DrainFailed(_)),
            "must not emit DrainFailed while exec.detaching still holds pending freed pages: {out:?}"
        );
    }
    assert!(
        sched.handoff.imports.contains_key(&owner),
        "handoff must remain pending while detaching is in flight"
    );

    // 3. P0-3c: Simulate a `Completion::Shortage` with non-empty `rollback_pages` that yields ZERO
    //    net increase in available bytes (`avail_after <= submitted_avail`): `import_short` must
    //    park `shortage_wait = true` rather than fast-retrying in a livelock.
    // Free the 2 held pages so the import submits cleanly, then answer with a `Shortage` whose
    // `rollback_pages` contains an unheld tentative page (zero net increase over `submitted_avail`).
    push_completion(
        &mut pool,
        RequestId(0),
        Completion::Freed {
            pages: vec![
                Page {
                    arena: 0,
                    offset: 0,
                    bytes: PAGE,
                },
                Page {
                    arena: 0,
                    offset: PAGE,
                    bytes: PAGE,
                },
            ],
        },
    );
    sched.step();
    let import_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| {
            matches!(req, Request::Import { owner: o, tables, .. } if o == owner && !tables.is_empty())
                .then_some(id)
        })
        .expect("import submitted once room appeared");
    push_completion(
        &mut pool,
        import_id,
        Completion::Shortage {
            owner: Some(owner),
            rollback_pages: vec![Page {
                arena: 0,
                offset: 3 * PAGE,
                bytes: PAGE,
            }],
        },
    );
    sched.step();
    assert!(
        sched
            .handoff
            .imports
            .get(&owner)
            .and_then(|p| p.transfer())
            .is_some_and(|t| t.shortage_wait),
        "Shortage with rollback_pages yielding zero net room gain must park shortage_wait = true"
    );
}

/// Follower abandonment under import shortage: when `import_short` triggers
/// `abandon_followers_on_group` while both an active follower (`follow_active == true`) and a
/// finished follower (`follow_active == false`) exist on that group and their continuations are
/// waiting, detaching followers must never re-entrantly admit a continuation that adopts a later
/// victim's `OwnerId` and then strip that live `ImportPhase::Handoff` entry (dropping its
/// `hlse_core::serving::Import` token and detaching its live owner). Also verifies that ready
/// continuations are not head-of-line blocked by a single lagging active follow and that
/// `abandon_follower`/`release_holder` cannot remove or detach a live `ImportPhase::Handoff` entry.
#[test]
fn a_short_import_keeps_every_precopy_holder_and_continuation() {
    let (mut sched, mut pool, _) = make_dual_scheduler(16, 16);
    sched
        .handoff
        .transports
        .push(storage::runtime::TransportCode(1));
    sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
    sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
    // Ensure group 0 has ample mapped slots so `abandon_followers_on_group` -> `admit()` has room
    // to immediately admit waiting continuations on the same step without waiting for `Detach`
    // completions (matching production 64+ slot deployments).
    sched.groups[0].mapped_slots = 16;
    finish_initial_listing(&mut sched, &mut pool, Vec::new());
    let _ = drain_requests(&mut pool);
    let root = sched.lend_root(0);

    // Pre-copy three predecessor owners on session 3: owners 10, 20, and 40 (each 2 blocks = 32 tok).
    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Precopy(tx));
    sched.step();
    let owners_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| matches!(req, Request::Owners).then_some(id))
        .expect("Precopy Owners request");
    let runs = vec![
        (3, OwnerId(10), 0, 0, 2),
        (3, OwnerId(20), 0, 0, 2),
        (3, OwnerId(40), 0, 0, 2),
    ];
    push_completion(
        &mut pool,
        owners_id,
        Completion::Owners { runs: runs.clone() },
    );
    sched.step();

    let mut holder_10 = None;
    let mut holder_20 = None;
    let mut holder_40 = None;
    let mut follow_10 = None;
    let mut follow_20 = None;
    let mut follow_40 = None;
    let mut next_slot = 1u32;
    for (id, req) in drain_requests(&mut pool) {
        match req {
            Request::Attach { .. } => {
                push_completion(&mut pool, id, Completion::Attached { slot: next_slot });
                next_slot += 1;
            }
            Request::Import {
                owner,
                lender,
                follow: true,
                ..
            } => {
                if lender.owner == OwnerId(10) {
                    holder_10 = Some(owner);
                    follow_10 = Some(id);
                } else if lender.owner == OwnerId(20) {
                    holder_20 = Some(owner);
                    follow_20 = Some(id);
                } else if lender.owner == OwnerId(40) {
                    holder_40 = Some(owner);
                    follow_40 = Some(id);
                }
            }
            // The confirming listing once every follow started: the owners still hold what
            // they listed.
            Request::Owners => {
                push_completion(&mut pool, id, Completion::Owners { runs: runs.clone() })
            }
            other => panic!("unexpected precopy request: {other:?}"),
        }
    }
    let holder_10 = holder_10.expect("holder for owner 10");
    let holder_20 = holder_20.expect("holder for owner 20");
    let holder_40 = holder_40.expect("holder for owner 40");
    let follow_10 = follow_10.expect("follow for owner 10");
    let follow_20 = follow_20.expect("follow for owner 20");
    let follow_40 = follow_40.expect("follow for owner 40");

    // All three followers catch up: owners 10 and 40 stay `follow_active = true` (`done: false`),
    // while owner 20 finishes following (`done: true` -> `follow_active = false`, holding 2 blocks).
    push_completion(
        &mut pool,
        follow_10,
        Completion::Followed {
            blocks: vec![(0, 0), (0, 1)],
            pages: vec![
                Page {
                    arena: 0,
                    offset: 0,
                    bytes: PAGE,
                },
                Page {
                    arena: 0,
                    offset: PAGE,
                    bytes: PAGE,
                },
            ],
            done: false,
        },
    );
    push_completion(
        &mut pool,
        follow_20,
        Completion::Followed {
            blocks: vec![(0, 0), (0, 1)],
            pages: vec![
                Page {
                    arena: 0,
                    offset: 2 * PAGE,
                    bytes: PAGE,
                },
                Page {
                    arena: 0,
                    offset: 3 * PAGE,
                    bytes: PAGE,
                },
            ],
            done: true,
        },
    );
    push_completion(
        &mut pool,
        follow_40,
        Completion::Followed {
            blocks: vec![(0, 0), (0, 1)],
            pages: vec![
                Page {
                    arena: 0,
                    offset: 4 * PAGE,
                    bytes: PAGE,
                },
                Page {
                    arena: 0,
                    offset: 5 * PAGE,
                    bytes: PAGE,
                },
            ],
            done: false,
        },
    );
    sched.step();
    rx.try_recv().expect("Precopy caught up");
    assert!(answer_confirming_listing(&mut pool, &runs).is_empty());
    sched.step();
    assert!(sched.handoff.imports[&holder_10].is_follow_active());
    assert!(!sched.handoff.imports[&holder_20].is_follow_active());
    assert!(sched.handoff.imports[&holder_40].is_follow_active());

    // First arrive an already-in-flight continuation for owner 30 (no follower) so
    // `has_pending_imports()` is true and we can trigger `import_short` on it.
    let make_gen = |req_id: u64, prompt_tok: u32, lender_owner: Option<u64>| {
        let req = proto::request::GenerationRequest {
            request_id: proto::request::RequestId(req_id),
            trace: 0,
            prompt_token_ids: vec![prompt_tok; 41],
            multimodal_inputs: proto::request::MultimodalInputs::default(),
            sampling: proto::request::SamplingParams::default(),
            max_und_tokens: 4,
            priority: 0,
            cache: proto::request::CachePolicy::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: lender_owner.map(|owner| proto::request::Lend {
                endpoint: None,
                session: 3,
                owner,
                tokens: 40,
                root: Some(root),
            }),
            extras: Default::default(),
        };
        Message::AddRequest(
            proto::request::Request::Generation(Box::new(req)),
            std::num::NonZeroU32::new(16).unwrap(),
            Vec::new(),
        )
    };
    sched.apply(make_gen(1, 1, Some(30)));
    let mut import_1_id = None;
    for _ in 0..4 {
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                Request::Attach { .. } => {
                    push_completion(&mut pool, id, Completion::Attached { slot: next_slot });
                    next_slot += 1;
                }
                Request::Take { .. } => {
                    push_completion(&mut pool, id, Completion::Taken { blocks: Vec::new() });
                }
                Request::Import { follow: false, .. } => {
                    import_1_id = Some(id);
                }
                _ => {}
            }
        }
        if import_1_id.is_some() {
            break;
        }
    }
    let import_1_id = import_1_id.expect("continuation 1 handoff import submitted");

    // Arrive continuation 2 (lender 10, active follow) FIRST, then continuation 3 (lender 20,
    // finished follow), plus a fresh non-continuation request 4.
    sched.apply(make_gen(2, 2, Some(10)));
    sched.apply(make_gen(3, 3, Some(20)));
    sched.apply(make_gen(4, 9, None));
    let mut import_3_id = None;
    for _ in 0..4 {
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                Request::Attach { .. } => {
                    push_completion(&mut pool, id, Completion::Attached { slot: next_slot });
                    next_slot += 1;
                }
                Request::Take { .. } => {
                    push_completion(&mut pool, id, Completion::Taken { blocks: Vec::new() });
                }
                Request::Import {
                    owner,
                    follow: false,
                    ..
                } if owner == holder_20 => {
                    import_3_id = Some(id);
                }
                _ => {}
            }
        }
        if import_3_id.is_some() {
            break;
        }
    }

    // Non-HOL check: continuation 3 (whose follow already ended) must have adopted `holder_20`
    // immediately without waiting behind continuation 2's active follow, while fresh request 4
    // remains waiting because handoff imports are pending.
    assert!(
        matches!(
            sched.handoff.imports.get(&holder_20).map(|e| &e.phase),
            Some(crate::scheduler::handoff::ImportPhase::Handoff { .. })
        ),
        "continuation 3 must adopt finished holder_20 immediately without HOL blocking behind continuation 2"
    );
    assert!(
        sched
            .requests
            .waiting
            .contains(&proto::request::RequestId(2)),
        "continuation 2 waits until active follow holder_10 closes or is abandoned"
    );
    assert!(
        sched
            .requests
            .waiting
            .contains(&proto::request::RequestId(4)),
        "fresh non-continuation request 4 must wait while handoff imports are pending"
    );

    // Public phase-guard check: `Message::CancelFollow` for lender 20 (whose follower `holder_20`
    // was already adopted into `ImportPhase::Handoff`) must be a strict no-op on live `Handoff`
    // entries (never removing them or detaching their live owner).
    sched.apply(Message::CancelFollow {
        endpoint: None,
        session: 3,
        owner: OwnerId(20),
    });
    sched.step();
    assert!(
        matches!(
            sched.handoff.imports.get(&holder_20).map(|e| &e.phase),
            Some(crate::scheduler::handoff::ImportPhase::Handoff { .. })
        ),
        "CancelFollow must never remove an adopted Handoff entry"
    );
    assert!(
        !drain_requests(&mut pool)
            .iter()
            .any(|(_, req)| matches!(req, Request::Detach { owner, .. } if *owner == holder_20)),
        "CancelFollow must never Detach an adopted Handoff owner"
    );

    // Arrive continuation 5 (lender 40) while `holder_40` is still active so req 5 sits in
    // `waiting`, then flip `holder_40` to `follow_active = false` before the pool answers
    // continuation 1's import short of room, with an active follower (`holder_10`) and a finished
    // one (`holder_40`) on the group.
    sched.apply(make_gen(5, 5, Some(40)));
    sched.step();
    assert!(
        sched
            .requests
            .waiting
            .contains(&proto::request::RequestId(5)),
        "continuation 5 waits while holder_40 is active"
    );
    if let Some(crate::scheduler::handoff::ImportPhase::Following { follow_active, .. }) = sched
        .handoff
        .imports
        .get_mut(&holder_40)
        .map(|e| &mut e.phase)
    {
        *follow_active = false;
    }

    push_completion(
        &mut pool,
        import_1_id,
        Completion::Shortage {
            owner: None,
            rollback_pages: Vec::new(),
        },
    );
    sched.step();

    // Both pre-copy holders stay: neither is detached, and each is still the follower or the
    // import of its continuation.
    let after_short = drain_requests(&mut pool);
    assert!(
        !after_short.iter().any(|(_, req)| matches!(
            req,
            Request::Detach { owner, .. } if *owner == holder_10 || *owner == holder_40
        )),
        "a short import must detach no pre-copy holder: {after_short:?}"
    );
    assert!(
        sched.handoff.imports.contains_key(&holder_10)
            && sched.handoff.imports.contains_key(&holder_40),
        "a short import must keep every pre-copy holder"
    );
    // No continuation is lost: each holds a live `Handoff`/`Adopting` entry or still waits for
    // the holder it imports from.
    let handoff_reqs: std::collections::BTreeSet<proto::request::RequestId> = sched
        .handoff
        .imports
        .values()
        .filter_map(|entry| match &entry.phase {
            crate::scheduler::handoff::ImportPhase::Handoff { token, .. }
            | crate::scheduler::handoff::ImportPhase::Adopting { token, .. } => {
                Some(token.request())
            }
            _ => None,
        })
        .collect();
    for id in [1, 2, 3, 5].map(proto::request::RequestId) {
        assert!(
            handoff_reqs.contains(&id) || sched.requests.waiting.contains(&id),
            "continuation {id:?} must keep its import or keep waiting for its holder after a \
             short import: {handoff_reqs:?}"
        );
    }

    // The active follow of `holder_10` ends, so continuation 2 adopts it.
    push_completion(
        &mut pool,
        follow_10,
        Completion::Followed {
            blocks: Vec::new(),
            pages: Vec::new(),
            done: true,
        },
    );
    let mut next_requests = after_short;

    // Complete all 4 handoff imports -> `has_pending_imports()` must drop to false and fresh
    // waiting request 4 must be admitted (zero permanent `running=N, waiting=M, 0 tok/s` stall).
    let mut inflight_imports: Vec<storage::runtime::RequestId> = import_3_id.into_iter().collect();
    for _ in 0..8 {
        next_requests.extend(drain_requests(&mut pool));
        for (id, req) in std::mem::take(&mut next_requests) {
            match req {
                Request::Attach { .. } => {
                    push_completion(&mut pool, id, Completion::Attached { slot: next_slot });
                    next_slot += 1;
                }
                Request::Take { .. } => {
                    push_completion(&mut pool, id, Completion::Taken { blocks: Vec::new() });
                }
                Request::Detach { .. } => {
                    push_completion(&mut pool, id, Completion::Done);
                }
                Request::Import { follow: false, .. } => {
                    inflight_imports.push(id);
                }
                _ => {}
            }
        }
        for id in inflight_imports.drain(..) {
            push_completion(&mut pool, id, Completion::Imported { pages: Vec::new() });
        }
        sched.step();
    }
    assert!(
        !sched.serving.has_pending_imports(),
        "all 4 continuations must land with no orphaned Import token in Serving"
    );
    assert!(
        !sched
            .requests
            .waiting
            .contains(&proto::request::RequestId(4)),
        "waiting fresh request 4 must be admitted once all handoff imports land"
    );
}

/// `Scheduler::next_deadline` must include the earliest `passed_over` starvation deadline whenever
/// `starvation_timeout` is configured (so starvation takeover wakes promptly even when
/// `report_period` is much longer than `starvation_timeout`), and must emit `None` from
/// `starvation_due()` when `starvation_timeout` is unset or no request is passed over.
#[test]
fn next_deadline_tracks_starvation_timeout_of_passed_over_requests() {
    let (mut sched, _pool, _out_rx) = make_dual_scheduler(16, 16);
    sched.policy.config.report_period = Some(std::time::Duration::from_secs(60));
    sched.policy.config.starvation_timeout = None;
    assert_eq!(sched.starvation_due(), None);

    let now = sched.clock.now();
    sched
        .requests
        .passed_over
        .insert(proto::request::RequestId(1), now);
    assert_eq!(
        sched.starvation_due(),
        None,
        "unset starvation_timeout must not schedule a starvation wakeup"
    );

    let bound = std::time::Duration::from_millis(250);
    sched.policy.config.starvation_timeout = Some(bound);
    let later = now + std::time::Duration::from_millis(50);
    sched
        .requests
        .passed_over
        .insert(proto::request::RequestId(2), later);
    let expected = now + bound + std::time::Duration::from_nanos(1);
    assert_eq!(sched.starvation_due(), Some(expected));

    let before = std::time::Instant::now();
    let deadline = sched
        .next_deadline()
        .expect("next_deadline must include starvation_due");
    let remaining = deadline.saturating_duration_since(before);
    assert!(
        remaining <= std::time::Duration::from_secs(2),
        "next_deadline must wake near 250ms starvation_timeout instead of 60s report_period \
         (remaining={remaining:?})"
    );

    sched.requests.passed_over.clear();
    assert_eq!(
        sched.starvation_due(),
        None,
        "clearing passed_over must immediately clear starvation_due"
    );
}

/// Regression for the `fig2` permanent zero-throughput stall (`running=0, waiting=17, GPU=0%`):
/// when all `mapped_slots` (`16`) on a newly promoted target epoch are occupied by pre-copy
/// follower holders (`groups[0].held == 16 == mapped_slots`, `free == 0`) and a non-adopting
/// request (`Message::WarmUp` or a fresh client arrival) lands at `waiting[0]` ahead of the 16
/// migrated continuations (`waiting[1..=16]`), `Scheduler::admit()` must adopt every ready
/// holder-backed continuation immediately (consuming 0 extra slots) instead of breaking at
/// `waiting[0]` in a permanent head-of-line deadlock.
#[test]
fn adoptable_continuations_bypass_full_slot_hol_waiting_warmup_and_new_arrivals() {
    let (mut sched, mut pool, _) = make_dual_scheduler(64, 64);
    sched
        .handoff
        .transports
        .push(storage::runtime::TransportCode(1));
    sched.groups[0].capacity.slots = 128;
    sched.groups[0].mapped_slots = 16;
    sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
    sched.policy.config.max_running_requests = 128;
    sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
    finish_initial_listing(&mut sched, &mut pool, Vec::new());
    let _ = drain_requests(&mut pool);
    let root = sched.lend_root(0);

    // Pre-copy 16 predecessor owners (`44..60`), filling all 16 pre-mapped step-page slots.
    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Precopy(tx));
    sched.step();
    let owners_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| matches!(req, Request::Owners).then_some(id))
        .expect("Precopy Owners request");
    let runs: Vec<(u32, OwnerId, u8, u32, u32)> =
        (44..60).map(|owner| (1, OwnerId(owner), 0, 0, 2)).collect();
    push_completion(
        &mut pool,
        owners_id,
        Completion::Owners { runs: runs.clone() },
    );
    sched.step();

    let mut follows = Vec::new();
    let mut next_slot = 1u32;
    for (id, req) in drain_requests(&mut pool) {
        match req {
            Request::Attach { .. } => {
                push_completion(&mut pool, id, Completion::Attached { slot: next_slot });
                next_slot += 1;
            }
            Request::Import {
                owner,
                lender,
                follow: true,
                ..
            } => {
                follows.push((id, owner, lender.owner.0));
            }
            // The confirming listing once every follow started: the owners still hold what
            // they listed.
            Request::Owners => {
                push_completion(&mut pool, id, Completion::Owners { runs: runs.clone() })
            }
            other => panic!("unexpected precopy request: {other:?}"),
        }
    }
    assert_eq!(follows.len(), 16);
    assert_eq!(sched.groups[0].held, 16);
    assert_eq!(sched.slots(0), 16);

    // Catch up all 16 pre-copy followers (`done: false` so follow stays open until lend).
    for (idx, &(follow_id, _, _)) in follows.iter().enumerate() {
        let base = (idx as u64) * 2 * PAGE;
        push_completion(
            &mut pool,
            follow_id,
            Completion::Followed {
                blocks: vec![(0, 0), (0, 1)],
                pages: vec![
                    Page {
                        arena: 0,
                        offset: base,
                        bytes: PAGE,
                    },
                    Page {
                        arena: 0,
                        offset: base + PAGE,
                        bytes: PAGE,
                    },
                ],
                done: false,
            },
        );
    }
    sched.step();
    rx.try_recv().expect("streaming pre-copy caught up");
    assert!(answer_confirming_listing(&mut pool, &runs).is_empty());
    sched.step();

    // Promote: `WarmUp` arrives first at `waiting[0]` while `groups[0].held == 16 == mapped_slots`.
    let make_req = |req_id: u64, prompt: Vec<u32>, max_und_tokens: usize, lend| {
        proto::request::GenerationRequest {
            request_id: proto::request::RequestId(req_id),
            trace: 0,
            prompt_token_ids: prompt,
            multimodal_inputs: proto::request::MultimodalInputs::default(),
            sampling: proto::request::SamplingParams::default(),
            max_und_tokens,
            priority: 0,
            cache: proto::request::CachePolicy::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend,
            extras: Default::default(),
        }
    };
    let warmup = make_req(0, vec![1], 2, None);
    sched.apply(Message::WarmUp(
        Box::new(warmup),
        std::num::NonZeroU32::new(16).unwrap(),
    ));
    sched.step();
    assert_eq!(
        sched.requests.waiting.len(),
        1,
        "WarmUp must wait when all 16 mapped slots are occupied by pre-copy holders"
    );

    // All 16 migrated continuations arrive behind `WarmUp` (`waiting.len() == 17`), then the
    // predecessor lends all 16 owners so their streaming follows emit `Followed { done: true }`.
    for (idx, &(_, _, lender_owner)) in follows.iter().enumerate() {
        let req = make_req(
            100 + idx as u64,
            vec![(idx as u32) + 2; 34],
            8,
            Some(proto::request::Lend {
                endpoint: None,
                session: 1,
                owner: lender_owner,
                tokens: 34,
                root: Some(root),
            }),
        );
        sched.apply(Message::AddRequest(
            proto::request::Request::Generation(Box::new(req)),
            std::num::NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
    }
    sched.step();
    assert_eq!(
        sched.requests.waiting.len(),
        17,
        "1 WarmUp + 16 continuations wait while follows are still active"
    );

    for &(follow_id, _, _) in &follows {
        push_completion(
            &mut pool,
            follow_id,
            Completion::Followed {
                blocks: Vec::new(),
                pages: Vec::new(),
                done: true,
            },
        );
    }

    // Pump scheduler steps until background prompt hashing completes and all 16 continuations adopt
    // their pre-copy holders and finish their final imports.
    let mut final_imports = 0usize;
    for _ in 0..20 {
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                Request::Take { .. } => {
                    push_completion(&mut pool, id, Completion::Taken { blocks: Vec::new() });
                }
                Request::Import { follow: false, .. } => {
                    final_imports += 1;
                    push_completion(&mut pool, id, Completion::Imported { pages: Vec::new() });
                }
                Request::Attach { .. } => {
                    panic!("holder-adopting continuation must reuse its holder without Attach");
                }
                _ => {}
            }
        }
        if sched.serving.held().len() == 16 && !sched.serving.has_pending_imports() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }

    assert_eq!(
        sched.serving.held().len(),
        16,
        "all 16 continuations must adopt their holders without HOL deadlock behind WarmUp"
    );
    assert_eq!(final_imports, 16);
    assert_eq!(
        sched.groups[0].held, 16,
        "adopting holders must not overbook mapped_slots"
    );
    assert_eq!(
        sched.requests.waiting.len(),
        1,
        "only WarmUp should remain waiting while all 16 mapped slots are occupied"
    );

    // Once post-drain growth raises `mapped_slots` above 16, `WarmUp` enters cleanly.
    sched.groups[0].mapped_slots = 24;
    sched.step();
    assert!(
        sched.requests.waiting.is_empty(),
        "WarmUp must enter immediately once a slot becomes free"
    );
    assert_eq!(sched.serving.held().len(), 17);
}

/// Waiting continuations backed by an attached follower holder on a valid home already own their
/// slot (`groups[home].held`) and must not inflate `contended()` slot demand or get blocked behind
/// slot-starved requests in `enter_named()`.
#[test]
fn contended_and_enter_named_exclude_holder_backed_continuations_from_free_slot_contention() {
    let (mut sched, mut pool, _) = make_dual_scheduler(16, 16);
    sched
        .handoff
        .transports
        .push(storage::runtime::TransportCode(1));
    sched.groups[0].capacity.slots = 16;
    sched.groups[0].mapped_slots = 3;
    sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
    sched.policy.config.max_running_requests = 16;
    sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
    finish_initial_listing(&mut sched, &mut pool, Vec::new());
    let _ = drain_requests(&mut pool);
    let root = sched.lend_root(0);

    // Attach 2 pre-copy followers -> `held == 2`, `mapped_slots == 3`, so `free == 1`.
    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Precopy(tx));
    sched.step();
    let owners_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| matches!(req, Request::Owners).then_some(id))
        .expect("Owners");
    push_completion(
        &mut pool,
        owners_id,
        Completion::Owners {
            runs: vec![(1, OwnerId(10), 0, 0, 1), (1, OwnerId(11), 0, 0, 1)],
        },
    );
    sched.step();

    let mut follow_ids = Vec::new();
    let mut slot = 1u32;
    for (id, req) in drain_requests(&mut pool) {
        match req {
            Request::Attach { .. } => {
                push_completion(&mut pool, id, Completion::Attached { slot });
                slot += 1;
            }
            Request::Import { follow: true, .. } => follow_ids.push(id),
            _ => {}
        }
    }
    for (idx, &fid) in follow_ids.iter().enumerate() {
        push_completion(
            &mut pool,
            fid,
            Completion::Followed {
                blocks: vec![(0, 0)],
                pages: vec![Page {
                    arena: 0,
                    offset: (idx as u64) * PAGE,
                    bytes: PAGE,
                }],
                done: false,
            },
        );
    }
    sched.step();
    rx.try_recv().expect("precopy caught up");
    assert!(
        answer_confirming_listing(
            &mut pool,
            &[(1, OwnerId(10), 0, 0, 1), (1, OwnerId(11), 0, 0, 1)]
        )
        .is_empty()
    );
    sched.step();

    // Enqueue 2 active-follow continuations + 1 fresh non-continuation request while `free == 1`:
    // only the 1 fresh request acquires a free slot, so `contended()` must be `false` (1 <= 1).
    let make_req = |req_id: u64, prompt: Vec<u32>, lend| proto::request::GenerationRequest {
        request_id: proto::request::RequestId(req_id),
        trace: 0,
        prompt_token_ids: prompt,
        multimodal_inputs: proto::request::MultimodalInputs::default(),
        sampling: proto::request::SamplingParams::default(),
        max_und_tokens: 4,
        priority: 0,
        cache: proto::request::CachePolicy::default(),
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend,
        extras: Default::default(),
    };
    for (req_id, lender_owner) in [(10, 10u64), (11, 11u64)] {
        let req = make_req(
            req_id,
            vec![5; 18],
            Some(proto::request::Lend {
                endpoint: None,
                session: 1,
                owner: lender_owner,
                tokens: 18,
                root: Some(root),
            }),
        );
        sched.apply(Message::AddRequest(
            proto::request::Request::Generation(Box::new(req)),
            std::num::NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
    }
    let fresh = make_req(99, vec![7; 4], None);
    sched.apply(Message::AddRequest(
        proto::request::Request::Generation(Box::new(fresh)),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));

    // Finish both follows -> both continuations adopt their holders immediately even if `fresh`
    // takes the 3rd slot (bringing `held` to `3 == mapped_slots`).
    for &fid in &follow_ids {
        push_completion(
            &mut pool,
            fid,
            Completion::Followed {
                blocks: Vec::new(),
                pages: Vec::new(),
                done: true,
            },
        );
    }
    for _ in 0..20 {
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                Request::Attach { .. } => {
                    push_completion(&mut pool, id, Completion::Attached { slot });
                    slot += 1;
                }
                Request::Take { .. } => {
                    push_completion(&mut pool, id, Completion::Taken { blocks: Vec::new() });
                }
                Request::Import { follow: false, .. } => {
                    push_completion(&mut pool, id, Completion::Imported { pages: Vec::new() });
                }
                _ => {}
            }
        }
        if sched.requests.waiting.is_empty() && !sched.serving.has_pending_imports() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert!(sched.requests.waiting.is_empty());
    assert_eq!(sched.serving.held().len(), 3);
    assert_eq!(sched.groups[0].held, 3);
}

/// When `kv_cache_config.lease` is unset (`None`), `Scheduler::resume()` must still arm
/// `holders_until` with `DEFAULT_FOLLOWER_TTL` so an orphaned pre-copy holder (whose lender
/// completed before drain and will never send a continuation) releases its slot and unblocks
/// waiting requests instead of leaking forever.
#[test]
fn orphaned_precopy_holder_releases_after_default_ttl_when_lease_unset() {
    let (mut sched, mut pool, _, stamped) = make_dual_scheduler_stamped(16, 16);
    let clock = crate::scheduler::Clock::driven();
    sched.set_clock(clock.clone());
    sched
        .handoff
        .transports
        .push(storage::runtime::TransportCode(1));
    sched.groups[0].capacity.slots = 1;
    sched.groups[0].mapped_slots = 1;
    sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
    sched.policy.config.max_running_requests = 1;
    sched.policy.config.lease = None;
    sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
    finish_initial_listing(&mut sched, &mut pool, Vec::new());
    let _ = drain_requests(&mut pool);

    // Attach 1 pre-copy holder occupying the single mapped slot.
    let (tx, rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Precopy(tx));
    sched.step();
    let owners_id = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| matches!(req, Request::Owners).then_some(id))
        .expect("Owners");
    push_completion(
        &mut pool,
        owners_id,
        Completion::Owners {
            runs: vec![(1, OwnerId(77), 0, 0, 1)],
        },
    );
    sched.step();
    let mut follow_id = None;
    for (id, req) in drain_requests(&mut pool) {
        match req {
            Request::Attach { .. } => {
                push_completion(&mut pool, id, Completion::Attached { slot: 1 });
            }
            Request::Import { follow: true, .. } => follow_id = Some(id),
            _ => {}
        }
    }
    push_completion(
        &mut pool,
        follow_id.expect("follow"),
        Completion::Followed {
            blocks: vec![(0, 0)],
            pages: vec![Page {
                arena: 0,
                offset: 0,
                bytes: PAGE,
            }],
            done: true,
        },
    );
    sched.step();
    rx.try_recv().expect("precopy ready");
    assert!(answer_confirming_listing(&mut pool, &[(1, OwnerId(77), 0, 0, 1)]).is_empty());
    sched.step();

    // Promote (`Resume`) with `lease == None` and enqueue a fresh request while no continuation
    // ever arrives for orphaned owner 77.
    sched.apply(Message::Resume);
    assert!(
        sched.handoff.holders_until.is_some(),
        "resume() must arm holders_until even when kv_cache_config.lease is None"
    );
    let fresh = proto::request::GenerationRequest {
        request_id: proto::request::RequestId(500),
        trace: 0,
        prompt_token_ids: vec![1, 2, 3],
        multimodal_inputs: proto::request::MultimodalInputs::default(),
        sampling: proto::request::SamplingParams::default(),
        max_und_tokens: 4,
        priority: 0,
        cache: proto::request::CachePolicy::default(),
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: None,
        extras: Default::default(),
    };
    sched.apply(Message::AddRequest(
        proto::request::Request::Generation(Box::new(fresh)),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    sched.step();
    assert_eq!(sched.requests.waiting.len(), 1);

    // Advance past `DEFAULT_FOLLOWER_TTL`: orphaned pre-copy holder detaches and fresh enters.
    clock.advance(
        crate::scheduler::serving::DEFAULT_FOLLOWER_TTL + std::time::Duration::from_secs(1),
    );
    for _ in 0..10 {
        sched.step();
        flush_stamped(&mut sched, &stamped);
        for (id, req) in drain_requests(&mut pool) {
            match req {
                Request::Detach { .. } => {
                    push_completion(&mut pool, id, Completion::Done);
                }
                Request::Attach { .. } => {
                    push_completion(&mut pool, id, Completion::Attached { slot: 1 });
                }
                _ => {}
            }
        }
        if sched.requests.waiting.is_empty() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert!(
        !sched.handoff.has_holders(),
        "orphaned pre-copy holder must be released after DEFAULT_FOLLOWER_TTL"
    );
    assert!(
        sched.requests.waiting.is_empty(),
        "fresh request must be admitted once orphaned pre-copy holder releases its slot"
    );
}

/// A pre-copy holder of an epoch update's target: the follow that fills it, its owner, the
/// predecessor's owner it copies, and the slot row the pool gave it.
struct Holder {
    follow: RequestId,
    owner: OwnerId,
    lent: u64,
    row: u32,
}

/// Attaches one pre-copy holder for each of the predecessor's owners `lent`, on the slot rows
/// `1..=lent.len()` in that order, and lets each follow catch up on two blocks.
fn attach_precopy_holders(
    sched: &mut Scheduler,
    pool: &mut QueuePair,
    lent: &[u64],
) -> Vec<Holder> {
    sched
        .handoff
        .transports
        .push(storage::runtime::TransportCode(1));
    let (ready, readied) = crossbeam_channel::bounded(1);
    sched.apply(Message::Precopy(ready));
    sched.step();
    let owners = drain_requests(pool)
        .into_iter()
        .find_map(|(id, req)| matches!(req, Request::Owners).then_some(id))
        .expect("a pre-copy asks for the predecessor's owners");
    let runs: Vec<(u32, OwnerId, u8, u32, u32)> = lent
        .iter()
        .map(|&owner| (1, OwnerId(owner), 0, 0, 2))
        .collect();
    push_completion(pool, owners, Completion::Owners { runs: runs.clone() });
    sched.step();

    let mut rows: Vec<(OwnerId, u32)> = Vec::new();
    let mut follows: Vec<(RequestId, OwnerId, u64)> = Vec::new();
    for (id, req) in drain_requests(pool) {
        match req {
            Request::Attach { owner, .. } => {
                let row = rows.len() as u32 + 1;
                rows.push((owner, row));
                push_completion(pool, id, Completion::Attached { slot: row });
            }
            Request::Import {
                owner,
                lender,
                follow: true,
                ..
            } => follows.push((id, owner, lender.owner.0)),
            // The confirming listing once every follow started: the owners still hold what
            // they listed.
            Request::Owners => push_completion(pool, id, Completion::Owners { runs: runs.clone() }),
            other => panic!("unexpected pre-copy request: {other:?}"),
        }
    }
    assert_eq!(follows.len(), lent.len());

    for (index, &(follow, _, _)) in follows.iter().enumerate() {
        let base = (index as u64) * 2 * PAGE;
        let pages = vec![
            Page {
                arena: 0,
                offset: base,
                bytes: PAGE,
            },
            Page {
                arena: 0,
                offset: base + PAGE,
                bytes: PAGE,
            },
        ];
        push_completion(
            pool,
            follow,
            Completion::Followed {
                blocks: vec![(0, 0), (0, 1)],
                pages,
                done: false,
            },
        );
    }
    sched.step();
    readied.try_recv().expect("the pre-copy caught up");
    assert!(answer_confirming_listing(pool, &runs).is_empty());
    sched.step();

    follows
        .into_iter()
        .map(|(follow, owner, lent)| {
            let row = rows
                .iter()
                .find_map(|&(attached, row)| (attached == owner).then_some(row))
                .expect("every holder was attached");
            Holder {
                follow,
                owner,
                lent,
                row,
            }
        })
        .collect()
}

/// States the group's `slots` region (region 1 of [`make_slot_region_scheduler`]) to `asked`
/// rows, as the engine does for the request slots its ranks mapped step pages for, and answers
/// as a pool whose region reached `reached` rows, the executor returning what it stamped.
/// Returns the rows the scheduler replied.
fn state_slot_rows(
    sched: &mut Scheduler,
    pool: &mut QueuePair,
    stamped: &Arc<Mutex<Vec<Request>>>,
    asked: u32,
    reached: u32,
) -> u32 {
    let (reply, replied) = crossbeam_channel::bounded(1);
    sched.apply(Message::Resize(1, asked, reply));
    sched.step();
    flush_stamped(sched, stamped);
    let requests = drain_requests(pool);
    let resize = requests
        .iter()
        .find_map(|(id, req)| {
            matches!(req, Request::SetTarget { arena: 1, bytes } if *bytes == u64::from(asked) * 256)
                .then_some(*id)
        })
        .unwrap_or_else(|| panic!("the resize asks the pool for the stated rows: {requests:?}"));
    push_completion(
        pool,
        resize,
        Completion::Resized {
            bytes: u64::from(reached) * 256,
        },
    );
    sched.step();
    replied.try_recv().expect("the resize is answered")
}

/// A generation request of `prompt` tokens, a continuation of the predecessor's owner `lent`
/// when given.
fn slot_test_request(
    id: u64,
    prompt: Vec<u32>,
    lend: Option<proto::request::Lend>,
) -> proto::request::Request {
    proto::request::Request::Generation(Box::new(proto::request::GenerationRequest {
        request_id: proto::request::RequestId(id),
        trace: 0,
        prompt_token_ids: prompt,
        multimodal_inputs: proto::request::MultimodalInputs::default(),
        sampling: proto::request::SamplingParams::default(),
        max_und_tokens: 8,
        priority: 0,
        cache: proto::request::CachePolicy::default(),
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend,
        extras: Default::default(),
    }))
}

/// What the pool saw of the admissions while [`pump_admissions`] answered it: the owners whose
/// final imports started (the continuations that took their holders) and the owners attached.
#[derive(Default)]
struct Admissions {
    imported: Vec<OwnerId>,
    attached: Vec<OwnerId>,
}

/// Steps the scheduler `turns` times, the executor returning what it stamped, answering as the
/// pool every in-place take, final import and attach it asks for, and records the admissions
/// those requests show.
fn pump_admissions(
    sched: &mut Scheduler,
    pool: &mut QueuePair,
    stamped: &Arc<Mutex<Vec<Request>>>,
    seen: &mut Admissions,
    turns: usize,
) {
    for _ in 0..turns {
        sched.step();
        flush_stamped(sched, stamped);
        for (id, req) in drain_requests(pool) {
            match req {
                Request::Take { .. } => {
                    push_completion(pool, id, Completion::Taken { blocks: Vec::new() });
                }
                Request::Import {
                    owner,
                    follow: false,
                    ..
                } => {
                    seen.imported.push(owner);
                    push_completion(pool, id, Completion::Imported { pages: Vec::new() });
                }
                Request::Attach { owner, .. } => {
                    seen.attached.push(owner);
                    push_completion(pool, id, Completion::Attached { slot: 5 });
                }
                _ => {}
            }
        }
        // The prompts' chains are hashed on a thread beside the scheduler's.
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// The request slots an engine states at an epoch update's promotion are those its ranks mapped
/// step pages for, and the pre-copy holders attached before the promotion may hold rows past
/// them. A continuation whose holder's row is backed takes its holder at once; one whose
/// holder's row is not waits with its holder, and no new owner is attached while the region
/// holds a row past the backed ones. Once the engine mapped the remaining step pages and states
/// them, the waiting continuations and the new request are admitted.
#[test]
fn continuations_past_the_step_page_backed_slots_wait_until_the_engine_maps_them() {
    let (mut sched, mut pool, _outputs, stamped) = make_slot_region_scheduler(8);
    let root = sched.lend_root(0);
    let holders = attach_precopy_holders(&mut sched, &mut pool, &[44, 45, 46, 47]);

    // The promotion: the ranks mapped step pages for two request slots, and the holders of
    // rows 3 and 4 keep the region at four rows.
    assert_eq!(state_slot_rows(&mut sched, &mut pool, &stamped, 2, 4), 4);

    // A new request arrives first, then every continuation, and the predecessor's lends close
    // the follows.
    sched.apply(Message::AddRequest(
        slot_test_request(900, vec![7; 16], None),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    for (index, holder) in holders.iter().enumerate() {
        let lend = proto::request::Lend {
            endpoint: None,
            session: 1,
            owner: holder.lent,
            tokens: 34,
            root: Some(root),
        };
        sched.apply(Message::AddRequest(
            slot_test_request(100 + index as u64, vec![index as u32 + 2; 34], Some(lend)),
            std::num::NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
    }
    sched.step();
    for holder in &holders {
        push_completion(
            &mut pool,
            holder.follow,
            Completion::Followed {
                blocks: Vec::new(),
                pages: Vec::new(),
                done: true,
            },
        );
    }

    let mut seen = Admissions::default();
    pump_admissions(&mut sched, &mut pool, &stamped, &mut seen, 20);
    let backed: Vec<OwnerId> = holders
        .iter()
        .filter(|holder| holder.row <= 2)
        .map(|holder| holder.owner)
        .collect();
    seen.imported.sort_unstable_by_key(|owner| owner.0);
    assert_eq!(
        seen.imported, backed,
        "only the continuations whose holders' rows are backed by step pages enter"
    );
    assert!(
        seen.attached.is_empty(),
        "no owner is attached while the region holds rows past the backed slots"
    );

    // The predecessor released its step pages, the engine mapped its own for every slot and
    // states them: the step that reads the pool's answer admits what waited.
    assert_eq!(state_slot_rows(&mut sched, &mut pool, &stamped, 8, 8), 8);
    pump_admissions(&mut sched, &mut pool, &stamped, &mut seen, 20);
    let mut every: Vec<OwnerId> = holders.iter().map(|holder| holder.owner).collect();
    every.sort_unstable_by_key(|owner| owner.0);
    seen.imported.sort_unstable_by_key(|owner| owner.0);
    assert_eq!(
        seen.imported, every,
        "every continuation takes its holder once its row is backed"
    );
    assert_eq!(
        seen.attached.len(),
        1,
        "the new request is attached once every row of the region is backed"
    );
}

/// The step-page chunks asked for in `outputs` (`Output::MapStepChunks`), in order.
fn asked_step_chunks(outputs: &Receiver<Output>) -> Vec<(GroupId, Vec<u32>)> {
    outputs
        .try_iter()
        .filter_map(|output| match output {
            Output::MapStepChunks { group, chunks } => Some((group, chunks)),
            _ => None,
        })
        .collect()
}

/// A continuation whose holder's row lies in a step-page chunk the ranks do not map waits with
/// its holder, and the engine is asked once to map exactly that chunk, however many steps pass
/// and however many holders' rows lie in it. Once the engine states the chunk mapped, the
/// continuations of those rows are admitted, though the rows lie past the leading slots the
/// `slots` region gives new owners.
#[test]
fn a_continuation_on_an_unmapped_step_chunk_asks_for_that_chunk_once_and_enters_once_it_is_mapped()
{
    let (mut sched, mut pool, outputs, stamped) = make_slot_region_scheduler(8);
    let root = sched.lend_root(0);
    let holders = attach_precopy_holders(&mut sched, &mut pool, &[44, 45, 46, 47]);
    let group = sched.groups[0].id();

    // The promotion: the ranks map the first of four chunks of two request slots each, so the
    // region gives new owners two rows, and the holders of rows 3 and 4 lie in chunk 1.
    assert_eq!(state_slot_rows(&mut sched, &mut pool, &stamped, 2, 4), 4);
    let mut chunks = StepChunks {
        slots_per_chunk: 2,
        total: 4,
        mapped: [0].into_iter().collect(),
    };
    sched.apply(Message::StepChunks(group, chunks.clone()));
    let _ = asked_step_chunks(&outputs);

    for (index, holder) in holders.iter().enumerate() {
        let lend = proto::request::Lend {
            endpoint: None,
            session: 1,
            owner: holder.lent,
            tokens: 34,
            root: Some(root),
        };
        sched.apply(Message::AddRequest(
            slot_test_request(100 + index as u64, vec![index as u32 + 2; 34], Some(lend)),
            std::num::NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
    }
    sched.step();
    for holder in &holders {
        push_completion(
            &mut pool,
            holder.follow,
            Completion::Followed {
                blocks: Vec::new(),
                pages: Vec::new(),
                done: true,
            },
        );
    }

    let mut seen = Admissions::default();
    pump_admissions(&mut sched, &mut pool, &stamped, &mut seen, 20);
    let backed: Vec<OwnerId> = holders
        .iter()
        .filter(|holder| holder.row <= 2)
        .map(|holder| holder.owner)
        .collect();
    seen.imported.sort_unstable_by_key(|owner| owner.0);
    assert_eq!(
        seen.imported, backed,
        "only the continuations whose holders' rows lie in a mapped chunk enter"
    );
    assert_eq!(
        asked_step_chunks(&outputs),
        vec![(group, vec![1])],
        "the chunk of the waiting holders' rows is asked for once"
    );

    // The engine mapped chunk 1 alone and states it; the region's bound for new owners stays at
    // two rows.
    chunks.mapped.insert(1);
    sched.apply(Message::StepChunks(group, chunks));
    pump_admissions(&mut sched, &mut pool, &stamped, &mut seen, 20);
    let mut every: Vec<OwnerId> = holders.iter().map(|holder| holder.owner).collect();
    every.sort_unstable_by_key(|owner| owner.0);
    seen.imported.sort_unstable_by_key(|owner| owner.0);
    assert_eq!(
        seen.imported, every,
        "every continuation takes its holder once the chunk of its row is mapped"
    );
    assert!(
        asked_step_chunks(&outputs).is_empty(),
        "no chunk is asked for once every holder's row is backed"
    );
}

/// Regression for E03 (`#1165` Gap A): when all currently mapped slots (`leading_slots`) are full
/// and waiting continuations (without pre-copy holders) or arrivals wait while unmapped leading
/// step-page chunks remain below `capacity.slots`, the scheduler asks for the next leading chunk
/// once, handles a transient `StepChunksFailed` without spinning or permanently poisoning
/// `asked_chunks`, retries after a resize frees room, and admits the waiting requests once the
/// new chunk is mapped and the `slots` region grows.
#[test]
fn waiting_requests_past_mapped_slots_ask_next_leading_step_chunk_and_recover_from_failure() {
    let (mut sched, mut pool, outputs, stamped) = make_slot_region_scheduler(8);
    let group = sched.groups[0].id();

    // Start with only chunk 0 (2 slots) mapped out of 4 chunks (8 slots total).
    assert_eq!(state_slot_rows(&mut sched, &mut pool, &stamped, 2, 2), 2);
    let mut chunks = StepChunks {
        slots_per_chunk: 2,
        total: 4,
        mapped: [0].into_iter().collect(),
    };
    sched.apply(Message::StepChunks(group, chunks.clone()));
    let _ = asked_step_chunks(&outputs);

    // Enqueue 3 requests (2 fill mapped_slots=2; the 3rd waits with no pre-copy holder).
    for id in [201u64, 202, 203] {
        sched.apply(Message::AddRequest(
            slot_test_request(id, vec![id as u32; 16], None),
            std::num::NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
    }
    let mut seen = Admissions::default();
    pump_admissions(&mut sched, &mut pool, &stamped, &mut seen, 10);
    assert_eq!(sched.groups[0].held, 2, "first 2 requests fill chunk 0");
    assert_eq!(
        sched.requests.waiting.len(),
        1,
        "3rd request waits past mapped_slots=2"
    );
    assert_eq!(
        asked_step_chunks(&outputs),
        vec![(group, vec![1])],
        "waiting request past mapped_slots must ask for next leading step-page chunk 1 once"
    );

    // Repeated steps while chunk 1 is in flight do not re-emit MapStepChunks.
    pump_admissions(&mut sched, &mut pool, &stamped, &mut seen, 5);
    assert!(asked_step_chunks(&outputs).is_empty());

    // A transient quota failure clears the in-flight guard and suppresses tight-loop retries.
    sched.apply(Message::StepChunksFailed(group, vec![1]));
    sched.apply(Message::StepChunks(group, chunks.clone()));
    pump_admissions(&mut sched, &mut pool, &stamped, &mut seen, 5);
    assert!(
        asked_step_chunks(&outputs).is_empty(),
        "refused chunk must not spin before room changes"
    );

    // An arena resize clears refused_chunks so the waiting request retries chunk 1 once.
    assert_eq!(state_slot_rows(&mut sched, &mut pool, &stamped, 2, 2), 2);
    pump_admissions(&mut sched, &mut pool, &stamped, &mut seen, 5);
    assert_eq!(
        asked_step_chunks(&outputs),
        vec![(group, vec![1])],
        "resize must allow previously refused leading step chunk 1 to retry"
    );

    // Once chunk 1 maps and `slots` resizes to 4, the waiting 3rd request enters immediately.
    chunks.mapped.insert(1);
    sched.apply(Message::StepChunks(group, chunks));
    assert_eq!(state_slot_rows(&mut sched, &mut pool, &stamped, 4, 4), 4);
    pump_admissions(&mut sched, &mut pool, &stamped, &mut seen, 10);
    assert_eq!(
        sched.groups[0].held, 3,
        "3rd waiting request must enter once chunk 1 maps and slots grows to 4"
    );
    assert!(sched.requests.waiting.is_empty());
}

/// When a cutover burst leaves many requests waiting past `mapped_slots`, the scheduler asks for
/// all missing leading step-page chunks needed for the waiting queue in one batched
/// `Output::MapStepChunks` instead of issuing one serial chunk roundtrip at a time.
#[test]
fn waiting_burst_past_mapped_slots_asks_all_needed_leading_chunks_in_one_batch() {
    let (mut sched, mut pool, outputs, stamped) = make_slot_region_scheduler(16);
    let group = sched.groups[0].id();

    // Only chunk 0 (2 slots) is mapped out of 8 chunks (16 slots total).
    assert_eq!(state_slot_rows(&mut sched, &mut pool, &stamped, 2, 2), 2);
    let chunks = StepChunks {
        slots_per_chunk: 2,
        total: 8,
        mapped: [0].into_iter().collect(),
    };
    sched.apply(Message::StepChunks(group, chunks));
    let _ = asked_step_chunks(&outputs);

    // Enqueue 8 requests: 2 fill chunk 0, 6 wait needing 6 more slots (chunks 1, 2, 3).
    for id in 301u64..=308 {
        sched.apply(Message::AddRequest(
            slot_test_request(id, vec![id as u32; 16], None),
            std::num::NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
    }
    let mut seen = Admissions::default();
    pump_admissions(&mut sched, &mut pool, &stamped, &mut seen, 10);
    assert_eq!(sched.groups[0].held, 2);
    assert_eq!(sched.requests.waiting.len(), 6);
    assert_eq!(
        asked_step_chunks(&outputs),
        vec![(group, vec![1, 2, 3])],
        "burst of 6 waiting requests past mapped_slots=2 must ask for chunks [1, 2, 3] in one batch"
    );

    // While [1, 2, 3] are in flight, repeated steps emit no duplicate MapStepChunks asks.
    pump_admissions(&mut sched, &mut pool, &stamped, &mut seen, 5);
    assert!(asked_step_chunks(&outputs).is_empty());
}

/// While a group's `slots` region holds rows past its step-page-backed slots, a row that comes
/// free could be the pool's next for a new owner. The scheduler has the region give the free
/// rows up as each owner past the bound leaves, and attaches a new owner only once the pool
/// answered that no row past the bound is left.
#[test]
fn a_freed_row_past_the_backed_slots_leaves_the_region_before_an_owner_is_attached() {
    let (mut sched, mut pool, _outputs, stamped) = make_slot_region_scheduler(8);
    let clock = Clock::driven();
    sched.set_clock(clock.clone());
    sched.policy.config.lease = None;
    let holders = attach_precopy_holders(&mut sched, &mut pool, &[44, 45, 46, 47]);
    for holder in &holders {
        push_completion(
            &mut pool,
            holder.follow,
            Completion::Followed {
                blocks: Vec::new(),
                pages: Vec::new(),
                done: true,
            },
        );
    }
    sched.step();

    // The promotion states two backed slots over the holders' four rows, and admission opens.
    assert_eq!(state_slot_rows(&mut sched, &mut pool, &stamped, 2, 4), 4);
    sched.apply(Message::Resume);
    sched.apply(Message::AddRequest(
        slot_test_request(900, vec![7; 16], None),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    sched.step();
    assert!(
        drain_requests(&mut pool)
            .iter()
            .all(|(_, req)| !matches!(req, Request::Attach { .. })),
        "no owner is attached while the region holds rows past the backed slots"
    );

    // No continuation takes the holders: they leave once their time passed, and their rows
    // come free at the pool.
    clock.advance(crate::scheduler::serving::DEFAULT_FOLLOWER_TTL + Duration::from_secs(1));
    let mut events: Vec<&str> = Vec::new();
    for _ in 0..10 {
        sched.step();
        flush_stamped(&mut sched, &stamped);
        for (id, req) in drain_requests(&mut pool) {
            match req {
                Request::Detach { .. } => {
                    push_completion(&mut pool, id, Completion::Done);
                }
                Request::SetTarget { arena: 1, bytes } => {
                    assert_eq!(
                        bytes,
                        2 * 256,
                        "the region is asked to end at the backed slots"
                    );
                    events.push("trimmed");
                    push_completion(&mut pool, id, Completion::Resized { bytes });
                }
                Request::Attach { .. } => {
                    events.push("attached");
                    push_completion(&mut pool, id, Completion::Attached { slot: 1 });
                }
                _ => {}
            }
        }
    }

    assert_eq!(
        events.first(),
        Some(&"trimmed"),
        "the freed rows leave the region before any owner is attached: {events:?}"
    );
    assert_eq!(
        events.iter().filter(|event| **event == "attached").count(),
        1,
        "the new request is attached once the region ends at the backed slots: {events:?}"
    );
}

/// Verifies structured `Error::Batch(BatchFailure)` handling in `Scheduler::update`:
/// 1. A cleanly group-voided non-fatal refusal (`fatal: false`, `code: InputError`) fails only the
///    offending batch's rows with `Event::Rejected { kind: InputError }`, leaves the scheduler
///    serving (`!stopped`), and dispatches queued batches on the group;
/// 2. A fatal batch failure (`fatal: true`, `code: InvariantViolation`) on either a tracked batch
///    or an empty carrier batch immediately stops serving (`Output::Failed`, `stopped == true`)
///    BEFORE dispatching any queued batch on that group.
#[test]
fn batch_failure_fatal_stops_serving_before_dispatching_queued_while_non_fatal_fails_only_batch() {
    use crate::batch::ErrorCode;
    use proto::request::Event;

    // --- Part 1: Non-fatal group-voided batch failure fails only its rows and keeps serving. ---
    let DualSchedulerFixture {
        mut sched,
        mut pool,
        outputs: out_rx,
        submitted,
        stamped,
        ..
    } = make_transfer_scheduler();
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    let req1_id = proto::request::RequestId(301);
    sched.apply(Message::AddRequest(
        gen_req(req1_id.0, 16, false),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    let _ = pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 8);
    let batch1 = submitted
        .lock()
        .unwrap()
        .pop()
        .expect("batch 1 submitted for req 301");

    // Enqueue a follow-up batch behind `batch1` on group 0 to observe queued dispatch behavior.
    let queued_batch = ScheduleOutput {
        id: crate::batch::BatchId(9001),
        group: batch1.group,
        function: batch1.function.clone(),
        kernels: batch1.kernels,
        schedule: batch1.schedule,
        revision: batch1.revision,
        copy_budget: batch1.copy_budget,
        shape: batch1.shape.clone(),
        requests: Vec::new(),
        columns: crate::batch::Columns::default(),
        media: Vec::new(),
        new_slots: Vec::new(),
    };
    sched.groups[0].queued.push_back(queued_batch);
    while out_rx.try_recv().is_ok() {}

    sched.apply(Message::Output(
        batch1,
        Err(Error::Batch(BatchFailure {
            source: FailureSource::Rank(1),
            code: ErrorCode::InputError,
            fatal: false,
            message: "invalid prompt shape".to_owned(),
        })),
    ));
    assert!(
        !sched.control.is_stopped(),
        "cleanly group-voided non-fatal refusal must not stop scheduler"
    );
    assert_eq!(
        submitted
            .lock()
            .unwrap()
            .iter()
            .filter(|b| b.id == crate::batch::BatchId(9001))
            .count(),
        1,
        "queued batch must be dispatched after non-fatal batch refusal"
    );
    let mut rejected_kind = None;
    while let Ok(out) = out_rx.try_recv() {
        match out {
            Output::Events(events) => {
                for (id, ev) in events {
                    if id == req1_id
                        && let Event::Rejected { kind, .. } = ev
                    {
                        rejected_kind = Some(kind);
                    }
                }
            }
            Output::Failed(err) => panic!("non-fatal batch refusal must not fail scheduler: {err}"),
            _ => {}
        }
    }
    assert_eq!(rejected_kind, Some(proto::request::RejectionKind::Invalid));

    // --- Part 2: Fatal failure on a tracked batch stops serving BEFORE dispatching queued. ---
    let DualSchedulerFixture {
        mut sched,
        mut pool,
        outputs: out_rx,
        submitted,
        stamped,
        ..
    } = make_transfer_scheduler();
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    let req2_id = proto::request::RequestId(302);
    sched.apply(Message::AddRequest(
        gen_req(req2_id.0, 16, false),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    let _ = pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 8);
    let batch2 = submitted
        .lock()
        .unwrap()
        .pop()
        .expect("batch 2 submitted for req 302");
    let queued_after_fatal = ScheduleOutput {
        id: crate::batch::BatchId(9002),
        group: batch2.group,
        function: batch2.function.clone(),
        kernels: batch2.kernels,
        schedule: batch2.schedule,
        revision: batch2.revision,
        copy_budget: batch2.copy_budget,
        shape: batch2.shape.clone(),
        requests: Vec::new(),
        columns: crate::batch::Columns::default(),
        media: Vec::new(),
        new_slots: Vec::new(),
    };
    sched.groups[0].queued.push_back(queued_after_fatal);
    while out_rx.try_recv().is_ok() {}

    sched.apply(Message::Output(
        batch2,
        Err(Error::Batch(BatchFailure {
            source: FailureSource::Rank(1),
            code: ErrorCode::InvariantViolation,
            fatal: true,
            message: "partial group execution".to_owned(),
        })),
    ));
    assert!(
        sched.control.is_stopped(),
        "fatal tracked batch failure must stop scheduler"
    );
    assert!(
        submitted.lock().unwrap().is_empty(),
        "fatal batch failure must stop serving BEFORE dispatching queued batches"
    );
    let mut saw_fatal = false;
    while let Ok(out) = out_rx.try_recv() {
        if let Output::Failed(Error::Batch(failure)) = out {
            assert_eq!(failure.source, FailureSource::Rank(1));
            assert_eq!(failure.code, ErrorCode::InvariantViolation);
            assert!(failure.fatal);
            saw_fatal = true;
        }
    }
    assert!(
        saw_fatal,
        "fatal tracked batch failure must emit Output::Failed(Error::Batch)"
    );

    // --- Part 3: Fatal failure on an empty carrier batch also stops serving immediately. ---
    let DualSchedulerFixture {
        mut sched,
        mut pool,
        outputs: out_rx,
        submitted,
        ..
    } = make_transfer_scheduler();
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    let carrier = ScheduleOutput {
        id: crate::batch::BatchId(9003),
        group: GroupId(0),
        function: Cow::Borrowed("decode"),
        kernels: 1,
        schedule: 1,
        revision: 0,
        copy_budget: 0,
        shape: Shape {
            function: Cow::Borrowed("decode"),
            mode: StepMode::DECODE_GREEDY,
            rows: 0,
            tokens: 0,
            extent: BatchExtent::None,
        },
        requests: Vec::new(),
        columns: crate::batch::Columns::default(),
        media: Vec::new(),
        new_slots: Vec::new(),
    };
    sched.groups[0].in_flight = 1;
    sched.groups[0].queued.push_back(ScheduleOutput {
        id: crate::batch::BatchId(9004),
        ..carrier.clone()
    });
    while out_rx.try_recv().is_ok() {}

    sched.apply(Message::Output(
        carrier,
        Err(Error::Batch(BatchFailure {
            source: FailureSource::GroupJoin,
            code: ErrorCode::FatalWorkerFailure,
            fatal: true,
            message: "carrier execution failed".to_owned(),
        })),
    ));
    assert!(
        sched.control.is_stopped(),
        "fatal carrier batch failure must stop scheduler"
    );
    assert!(
        submitted.lock().unwrap().is_empty(),
        "fatal carrier failure must not dispatch queued batches"
    );
    let mut saw_carrier_fatal = false;
    while let Ok(out) = out_rx.try_recv() {
        if let Output::Failed(Error::Batch(failure)) = out {
            assert_eq!(failure.source, FailureSource::GroupJoin);
            assert!(failure.fatal);
            saw_carrier_fatal = true;
        }
    }
    assert!(
        saw_carrier_fatal,
        "fatal carrier batch failure must emit Output::Failed(Error::Batch)"
    );
}

/// The migratable terminals `outputs` carries for request `id`, each with whether it names a lend.
fn migratable_terminals(
    outputs: &Receiver<Output>,
    id: proto::request::RequestId,
) -> Vec<(MigrationCause, bool)> {
    let mut found = Vec::new();
    while let Ok(output) = outputs.try_recv() {
        if let Output::Events(events) = output {
            for (event_id, event) in events {
                if let proto::request::Event::Migratable { cause, lend, .. } = event
                    && event_id == id
                {
                    found.push((cause, lend.is_some()));
                }
            }
        }
    }
    found
}

/// A request handed over during an update stops at its step boundary: it lends once its step in
/// flight landed, the head is told the host units its swap-out takes, the pool swaps its lent
/// owner out, and the hand over is done. Its migratable terminal, a drain's naming the lend, is
/// held until the update ends for this epoch, so its continuation goes to the engine that serves
/// then.
#[test]
fn a_handed_request_lends_at_its_step_boundary_swaps_out_and_leaves_when_the_update_ends() {
    let DualSchedulerFixture {
        mut sched,
        mut pool,
        outputs,
        submitted,
        stamped,
        ..
    } = make_transfer_scheduler();
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    let id = proto::request::RequestId(201);
    sched.apply(Message::AddRequest(
        gen_req(id.0, 16, false),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    let _ = pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 8);
    let prefill = submitted.lock().unwrap().pop().expect("prefill batch");
    sched.apply(complete_batch_with_token(prefill, 16, 42));
    let _ = pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 8);
    let decode = submitted
        .lock()
        .unwrap()
        .pop()
        .expect("decode batch in flight");
    let key = sched
        .request_key(id)
        .expect("every admitted request has a key");

    let (reply, replies) = crossbeam_channel::bounded(2);
    sched.apply(Message::Hand(key, reply));
    assert!(
        pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 4).is_empty(),
        "the request does not lend while its step is in flight"
    );

    sched.apply(complete_batch_with_token(decode, 1, 43));
    let lent = pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 6);
    assert_eq!(lent.len(), 1, "the request lends at its step boundary");
    assert!(
        submitted.lock().unwrap().is_empty(),
        "no step of the handed request launches after the hand over began"
    );
    match replies.try_recv() {
        Ok(Handed::Lent { units, .. }) => {
            assert!(
                units.iter().sum::<u32>() > 0,
                "its swap-out takes host units"
            )
        }
        other => panic!("expected the lend's report, got {other:?}"),
    }
    assert!(
        migratable_terminals(&outputs, id).is_empty(),
        "the terminal waits for the end of the update"
    );

    sched.apply(Message::SwapOut(
        key,
        Ok(Reservations::new(vec![(0, 77, 1)])),
    ));
    sched.step();
    let swap = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(number, request)| {
            matches!(
                request,
                Request::SwapOut { owner, ref reservations }
                    if owner == lent[0] && reservations == &[(0, 77)]
            )
            .then_some(number)
        })
        .expect("the lent owner is swapped out under its host reservation");
    push_completion(&mut pool, swap, Completion::Done);
    sched.step();
    assert_eq!(replies.try_recv(), Ok(Handed::Done));

    // Lifting fences between allocation waves keeps the handed request's terminal held while the
    // update is still in progress; ending the switch releases it.
    sched.apply(Message::Unfence);
    assert!(
        migratable_terminals(&outputs, id).is_empty(),
        "Message::Unfence must not release handed terminals mid-update"
    );

    sched.apply(Message::ReleaseHanded);
    assert_eq!(
        migratable_terminals(&outputs, id),
        vec![(MigrationCause::Drain, true)],
        "the request leaves as a drain's, naming its lend"
    );
}

/// Concurrent `Message::Hand` commands for the same request (for instance from two GPUs of a
/// tensor-parallel group) coalesce onto one lend and one swap-out, answering all callers `Done`
/// once the swap-out lands; a further `Message::Hand` after the swap-out completed answers `Done`
/// at once without submitting a second `SwapOut`.
#[test]
fn concurrent_and_repeated_hand_commands_coalesce_without_error() {
    let DualSchedulerFixture {
        mut sched,
        mut pool,
        submitted,
        stamped,
        ..
    } = make_transfer_scheduler();
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    let id = proto::request::RequestId(202);
    sched.apply(Message::AddRequest(
        gen_req(id.0, 16, false),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    let _ = pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 8);
    let prefill = submitted.lock().unwrap().pop().expect("prefill batch");
    sched.apply(complete_batch_with_token(prefill, 16, 42));
    let _ = pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 8);
    let decode = submitted
        .lock()
        .unwrap()
        .pop()
        .expect("decode batch in flight");
    let key = sched
        .request_key(id)
        .expect("every admitted request has a key");

    let (reply1, replies1) = crossbeam_channel::bounded(2);
    let (reply2, replies2) = crossbeam_channel::bounded(2);
    sched.apply(Message::Hand(key, reply1));
    sched.apply(Message::Hand(key, reply2));
    assert!(
        replies2.try_recv().is_err(),
        "a coalesced Hand command must wait rather than failing immediately"
    );

    sched.apply(complete_batch_with_token(decode, 1, 43));
    let lent = pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 6);
    assert_eq!(lent.len(), 1);
    assert!(matches!(replies1.try_recv(), Ok(Handed::Lent { .. })));
    assert!(
        replies2.try_recv().is_err(),
        "only the driving command receives Handed::Lent"
    );

    sched.apply(Message::SwapOut(key, Ok(Reservations::default())));
    sched.step();
    let swaps: Vec<_> = drain_requests(&mut pool)
        .into_iter()
        .filter_map(|(number, request)| {
            matches!(request, Request::SwapOut { owner, .. } if owner == lent[0]).then_some(number)
        })
        .collect();
    assert_eq!(swaps.len(), 1, "exactly one SwapOut is submitted");
    push_completion(&mut pool, swaps[0], Completion::Done);
    sched.step();
    assert_eq!(replies1.try_recv(), Ok(Handed::Done));
    assert_eq!(replies2.try_recv(), Ok(Handed::Done));

    // A later Hand for the already-swapped lent request completes immediately with no second swap.
    let (reply3, replies3) = crossbeam_channel::bounded(2);
    sched.apply(Message::Hand(key, reply3));
    assert_eq!(replies3.try_recv(), Ok(Handed::Done));
    assert!(
        drain_requests(&mut pool)
            .into_iter()
            .all(|(_, request)| !matches!(request, Request::SwapOut { .. })),
        "no second SwapOut is submitted for an already-swapped lend"
    );
}

/// If a lent owner returns (`Completion::Returned`) while its hand over waits for host
/// reservation, the hand over finishes `Done`, a late `Message::SwapOut` submits no pool request,
/// and the allocator forgets the returned owner's page attributions so no later release plan
/// sees it as a foreign owner.
#[test]
fn returned_lend_completes_waiting_hand_and_forgets_owner_pages() {
    let DualSchedulerFixture {
        mut sched,
        mut pool,
        submitted,
        stamped,
        ..
    } = make_transfer_scheduler();
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    let id = proto::request::RequestId(203);
    sched.apply(Message::AddRequest(
        gen_req(id.0, 16, false),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    let _ = pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 8);
    let owner = sched
        .requests
        .get(&id)
        .and_then(|entry| entry.owner)
        .map(|(owner, _)| owner)
        .expect("a running request has an owner");
    let arena = sched.arena(sched.groups[0].regions(0)[0]);
    push_completion(
        &mut pool,
        RequestId(0),
        Completion::Upcall {
            question: 1,
            migrate: false,
            arena: Some(arena),
            demands: vec![storage::runtime::Demand {
                owner,
                context: 0,
                position: 16,
                arena,
                bytes: PAGE,
                align: PAGE,
                optional: false,
                copy_of: None,
            }],
            held: None,
        },
    );
    sched.step();
    let owned = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(_, request)| match request {
            Request::Reply {
                question: 1,
                offsets,
                ..
            } => offsets.first().copied().flatten(),
            _ => None,
        })
        .expect("the allocator places the request's page");

    let prefill = submitted.lock().unwrap().pop().expect("prefill batch");
    sched.apply(complete_batch_with_token(prefill, 16, 42));
    let _ = pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 8);
    let decode = submitted
        .lock()
        .unwrap()
        .pop()
        .expect("decode batch in flight");
    let key = sched
        .request_key(id)
        .expect("every admitted request has a key");

    let (reply, replies) = crossbeam_channel::bounded(2);
    sched.apply(Message::Hand(key, reply));
    sched.apply(complete_batch_with_token(decode, 1, 43));
    let lent = pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 6);
    assert_eq!(lent, vec![owner]);
    assert!(matches!(replies.try_recv(), Ok(Handed::Lent { .. })));

    // The lend ends by return before `Message::SwapOut` arrives.
    push_completion(&mut pool, RequestId(0), Completion::Returned { owner });
    sched.step();
    assert_eq!(replies.try_recv(), Ok(Handed::Done));

    // A late SwapOut is a no-op and submits no `Request::SwapOut` to the pool.
    sched.apply(Message::SwapOut(key, Ok(Reservations::default())));
    sched.step();
    assert!(
        drain_requests(&mut pool)
            .into_iter()
            .all(|(_, request)| !matches!(request, Request::SwapOut { .. }))
    );

    // The returned owner holds no page attribution in the allocator.
    let (h_tx, h_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Holders(
        u8::try_from(arena).unwrap(),
        vec![owned],
        Arc::from([]),
        h_tx,
    ));
    let holders = h_rx.try_recv().expect("answered at once");
    assert!(holders[0].holders.is_empty());
    assert!(
        !holders[0].foreign,
        "a returned lend owner must not linger as a foreign page owner"
    );
}

/// If host reservation fails after `Handed::Lent`, `Message::SwapOut(_, Err(reason))` fails both
/// the driving command and any coalesced waiter cleanly with `reason`.
#[test]
fn failed_host_reservation_wakes_driver_and_coalesced_hand_waiter() {
    let DualSchedulerFixture {
        mut sched,
        mut pool,
        submitted,
        stamped,
        ..
    } = make_transfer_scheduler();
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    let id = proto::request::RequestId(204);
    sched.apply(Message::AddRequest(
        gen_req(id.0, 16, false),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    let _ = pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 8);
    let prefill = submitted.lock().unwrap().pop().expect("prefill batch");
    sched.apply(complete_batch_with_token(prefill, 16, 42));
    let _ = pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 8);
    let decode = submitted
        .lock()
        .unwrap()
        .pop()
        .expect("decode batch in flight");
    let key = sched
        .request_key(id)
        .expect("every admitted request has a key");

    let (reply1, replies1) = crossbeam_channel::bounded(2);
    let (reply2, replies2) = crossbeam_channel::bounded(2);
    sched.apply(Message::Hand(key, reply1));
    sched.apply(Message::Hand(key, reply2));
    sched.apply(complete_batch_with_token(decode, 1, 43));
    let _ = pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 6);
    assert!(matches!(replies1.try_recv(), Ok(Handed::Lent { .. })));

    sched.apply(Message::SwapOut(key, Err("host short".to_owned())));
    assert_eq!(
        replies1.try_recv(),
        Ok(Handed::Failed("host short".to_owned()))
    );
    assert_eq!(
        replies2.try_recv(),
        Ok(Handed::Failed("host short".to_owned()))
    );
}

/// A segment of a region is held by the running request that owns a page of it; a segment past
/// every page has no holder, and neither has the segment once the request ended and detached.
#[test]
fn segment_holders_name_the_owner_of_each_segment() {
    let DualSchedulerFixture {
        mut sched,
        mut pool,
        submitted,
        stamped,
        ..
    } = make_transfer_scheduler();
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    let id = proto::request::RequestId(301);
    sched.apply(Message::AddRequest(
        gen_req(id.0, 16, false),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    let _ = pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 8);
    let key = sched
        .request_key(id)
        .expect("every admitted request has a key");
    let owner = sched
        .requests
        .get(&id)
        .and_then(|entry| entry.owner)
        .map(|(owner, _)| owner)
        .expect("a running request has an owner");
    // The arena of the request's context.
    let arena = sched.arena(sched.groups[0].regions(0)[0]);

    // The pool asks the allocator to place one page of the request's context, as it does for a
    // step that grows it (`Completion::Upcall`); the allocator answers where it placed it.
    push_completion(
        &mut pool,
        RequestId(0),
        Completion::Upcall {
            question: 1,
            migrate: false,
            arena: Some(arena),
            demands: vec![storage::runtime::Demand {
                owner,
                context: 0,
                position: 16,
                arena,
                bytes: PAGE,
                align: PAGE,
                optional: false,
                copy_of: None,
            }],
            held: None,
        },
    );
    sched.step();
    let owned = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(_, request)| match request {
            Request::Reply {
                question: 1,
                offsets,
                ..
            } => offsets.first().copied().flatten(),
            _ => None,
        })
        .expect("the allocator places the request's page");

    // The segment that starts at the page is held by the request, and the one past it by nobody.
    let (reply, replies) = crossbeam_channel::bounded(1);
    sched.apply(Message::Holders(
        u8::try_from(arena).unwrap(),
        vec![owned, owned + PAGE],
        Arc::from([]),
        reply,
    ));
    let holders = replies.try_recv().expect("answered at once");
    assert_eq!(holders[0].holders, vec![(key, false)]);
    assert!(!holders[0].foreign);
    assert!(
        holders[1].holders.is_empty(),
        "no page lies past the request's page"
    );

    // Once the request ended and its owner detached, the page the pool keeps is a cached
    // block's: the segment has no holder, and no foreign owner holds it either.
    sched.apply(Message::Cancel(id, proto::request::FinishReason::Cancelled));
    let batches: Vec<_> = submitted.lock().unwrap().drain(..).collect();
    for batch in batches {
        sched.apply(complete_batch_with_token(batch, 16, 42));
    }
    let _ = pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 8);
    let (reply, replies) = crossbeam_channel::bounded(1);
    sched.apply(Message::Holders(
        u8::try_from(arena).unwrap(),
        vec![owned],
        Arc::from([]),
        reply,
    ));
    let holders = replies.try_recv().expect("answered at once");
    assert!(holders[0].holders.is_empty());
    assert!(
        !holders[0].foreign,
        "a detached owner holds no page of the segment"
    );
}

/// The holders of each mapped step-page chunk of a group, as `Message::SlotHolders` answers.
fn slot_holders(sched: &mut Scheduler, group: GroupId) -> Vec<crate::scheduler::ChunkHolders> {
    let (reply, replies) = crossbeam_channel::bounded(1);
    sched.apply(Message::SlotHolders(group, reply));
    replies.try_recv().expect("answered at once")
}

/// A draining scheduler lists each mapped step-page chunk with the requests whose owners are
/// attached on a row of the chunk's slots; every other mapped chunk is listed without holders, an
/// unmapped chunk is not listed, and a scheduler that still admits lists no chunk. It reports a
/// mapped chunk no request holds once (`Output::VacantStepChunks`).
#[test]
fn slot_holders_name_the_requests_on_each_mapped_chunk() {
    let (mut sched, mut pool, outputs, stamped) = make_slot_region_scheduler(8);
    let root = sched.lend_root(0);
    let holders = attach_precopy_holders(&mut sched, &mut pool, &[44, 45, 46, 47]);
    let group = sched.groups[0].id();

    // Chunks of two request slots each; the first three of four are mapped, so every holder's
    // row (1 to 4) is backed and its continuation takes it.
    assert_eq!(state_slot_rows(&mut sched, &mut pool, &stamped, 8, 8), 8);
    sched.apply(Message::StepChunks(
        group,
        StepChunks {
            slots_per_chunk: 2,
            total: 4,
            mapped: std::collections::BTreeSet::from([0, 1, 2]),
        },
    ));
    let mut keys = Vec::new();
    for (index, holder) in holders.iter().enumerate() {
        let lend = proto::request::Lend {
            endpoint: None,
            session: 1,
            owner: holder.lent,
            tokens: 34,
            root: Some(root),
        };
        let key = storage::protocol::RequestKey {
            origin: 7,
            request: 500 + index as u64,
        };
        keys.push((holder.row, key));
        let mut request =
            slot_test_request(100 + index as u64, vec![index as u32 + 2; 34], Some(lend));
        if let proto::request::Request::Generation(generation) = &mut request {
            generation.cache.resume = Some(proto::request::CacheResume {
                epoch: key.origin,
                request_id: key.request,
                num_computed_tokens: 0,
            });
        }
        sched.apply(Message::AddRequest(
            request,
            std::num::NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
    }
    sched.step();
    for holder in &holders {
        push_completion(
            &mut pool,
            holder.follow,
            Completion::Followed {
                blocks: Vec::new(),
                pages: Vec::new(),
                done: true,
            },
        );
    }
    let mut seen = Admissions::default();
    pump_admissions(&mut sched, &mut pool, &stamped, &mut seen, 20);
    assert_eq!(
        seen.imported.len(),
        holders.len(),
        "every continuation took its holder"
    );

    // A scheduler that admits answers no chunk: a new request may still take a row of any.
    assert!(slot_holders(&mut sched, group).is_empty());

    let (drain_tx, _drain_rx) = crossbeam_channel::bounded(1);
    sched.lifecycle.drain = Some(lifecycle::DrainHandles {
        reply: drain_tx,
        cause: MigrationCause::Drain,
        deadline: Some(sched.clock.now()),
        fallback: None,
    });
    sched
        .control
        .take(hlse_core::serving::ControlInput::BeginDrain {
            shrink: true,
            lend: true,
        });
    while sched.control.next().is_some() {}
    let held = slot_holders(&mut sched, group);
    let on_rows = |rows: std::ops::RangeInclusive<u32>| {
        let mut found: Vec<storage::protocol::RequestKey> = keys
            .iter()
            .filter(|(row, _)| rows.contains(row))
            .map(|&(_, key)| key)
            .collect();
        found.sort_unstable();
        found
    };
    assert_eq!(
        held.iter().map(|chunk| chunk.chunk).collect::<Vec<_>>(),
        vec![0, 1, 2],
        "every mapped chunk is listed and the unmapped one is not"
    );
    assert_eq!(held[0].holders, on_rows(1..=2));
    assert_eq!(held[1].holders, on_rows(3..=4));
    assert!(
        held[2].holders.is_empty(),
        "no owner is attached on rows 5 and 6"
    );
    assert!(held.iter().all(|chunk| !chunk.foreign));

    // The draining scheduler reports the chunk no request holds, once, so the engine releases
    // it at once; the held chunks stay until their requests leave.
    let _ = outputs.try_iter().count();
    sched.report_vacant_chunks();
    sched.report_vacant_chunks();
    let vacant: Vec<(GroupId, Vec<u32>)> = outputs
        .try_iter()
        .filter_map(|output| match output {
            Output::VacantStepChunks { group, chunks } => Some((group, chunks)),
            _ => None,
        })
        .collect();
    assert_eq!(vacant, vec![(group, vec![2])]);
}

/// The writable half of a dual arena returns the handles it borrows of its read-only half via
/// page relocation, so the release plan fences only the borrowed slot ranges (hole fence) and
/// names each request holding a page in a borrowed hole (or a non-relocatable page in a mover
/// slot). Owned slots above a borrowed hole remain usable for new pages while the hole fence
/// stands.
#[test]
fn a_writable_floor_names_its_holders_and_keeps_new_pages_below() {
    let DualSchedulerFixture {
        mut sched,
        mut pool,
        submitted,
        stamped,
        ..
    } = transfer_scheduler(true);
    finish_initial_listing(&mut sched, &mut pool, Vec::new());
    let writable = (0..=u32::from(u8::MAX))
        .find(|&arena| sched.dual_pair(arena).is_some_and(|(rw, _)| rw == arena))
        .expect("the fixture has a dual arena");
    let region = u8::try_from(writable).unwrap();
    let length = std::num::NonZeroU32::new(16).unwrap();

    let owner_of = |sched: &Scheduler, id: proto::request::RequestId| {
        sched
            .requests
            .get(&id)
            .and_then(|entry| entry.owner)
            .map(|(owner, _)| owner)
            .expect("a running request has an owner")
    };
    // The pool asks the allocator to place one writable page of request `id`'s context, as it
    // does for a step that grows it (`Completion::Upcall`); returns where the allocator placed it.
    let mut question = 0_u64;
    let mut place = |sched: &mut Scheduler, pool: &mut QueuePair, id| -> Option<u64> {
        question += 1;
        let demand = storage::runtime::Demand {
            owner: owner_of(sched, id),
            context: 0,
            position: 16,
            arena: writable,
            bytes: PAGE,
            align: PAGE,
            optional: false,
            copy_of: None,
        };
        push_completion(
            pool,
            RequestId(0),
            Completion::Upcall {
                question,
                migrate: false,
                arena: Some(writable),
                demands: vec![demand],
                held: None,
            },
        );
        sched.step();
        drain_requests(pool)
            .into_iter()
            .find_map(|(_, request)| match request {
                Request::Reply {
                    question: answered,
                    offsets,
                    ..
                } if answered == question => Some(offsets.first().copied().flatten()),
                _ => None,
            })
            .expect("the allocator answers the pool's question")
    };
    // The writable pages of request `id`, as `(offset, bytes)`.
    let pages_of = |sched: &Scheduler, id: proto::request::RequestId| -> Vec<(u64, u64)> {
        let owner = Some(owner_of(sched, id));
        sched
            .allocator
            .held_past(writable, 0)
            .into_iter()
            .filter(|&(_, _, holder)| holder == owner)
            .map(|(offset, bytes, _)| (offset, bytes))
            .collect()
    };
    // The pool frees the writable pages `pages` of an owner that ended or was swapped out.
    let free = |sched: &mut Scheduler, pool: &mut QueuePair, pages: &[(u64, u64)]| {
        let pages = pages
            .iter()
            .map(|&(offset, bytes)| Page {
                arena: writable,
                offset,
                bytes,
            })
            .collect();
        push_completion(pool, RequestId(0), Completion::Freed { pages });
        sched.step();
    };
    // Completes every batch in flight with no further step formed.
    let settle = |sched: &mut Scheduler, pool: &mut QueuePair| {
        sched.control.take(hlse_core::serving::ControlInput::Pause);
        let batches: Vec<ScheduleOutput> = std::mem::take(&mut *submitted.lock().unwrap());
        for batch in batches {
            sched.apply(complete_batch_with_token(batch, 16, 42));
        }
        let _ = pump_pool_for_transfer(sched, pool, &stamped, 8);
    };

    // Admits request `id`: the pool attaches its owner to a slot of its own, and its prefill
    // completes with no further step formed.
    let mut slot = 0_u32;
    let mut admit = |sched: &mut Scheduler, pool: &mut QueuePair, id: proto::request::RequestId| {
        sched.resume();
        sched.apply(Message::AddRequest(
            gen_req(id.0, 16, false),
            length,
            Vec::new(),
        ));
        sched.step();
        flush_stamped(sched, &stamped);
        for (number, request) in drain_requests(pool) {
            match request {
                Request::Attach { .. } => {
                    push_completion(pool, number, Completion::Attached { slot });
                    slot += 1;
                }
                Request::Take { .. } => {
                    push_completion(pool, number, Completion::Taken { blocks: Vec::new() });
                }
                _ => {}
            }
        }
        let _ = pump_pool_for_transfer(sched, pool, &stamped, 8);
        settle(sched, pool);
    };

    // Two running requests with their prompts placed and no step in flight.
    let first = [
        proto::request::RequestId(501),
        proto::request::RequestId(502),
    ];
    for id in first {
        admit(&mut sched, &mut pool, id);
    }
    let offsets = first.map(|id| {
        place(&mut sched, &mut pool, id).expect("the empty writable half places the page")
    });
    let (below, holder, floor) = if offsets[0] < offsets[1] {
        (first[0], first[1], offsets[1])
    } else {
        (first[1], first[0], offsets[0])
    };
    // The floor stands where the higher request's page starts, as if the slot that holds it
    // mapped a borrowed handle.
    assert!(
        pages_of(&sched, below)
            .iter()
            .all(|&(offset, bytes)| offset + bytes <= floor),
        "the two requests' pages lie apart"
    );
    let key = sched
        .request_key(holder)
        .expect("every admitted request has a key");

    // The request whose page lies in the borrowed hole `[floor, floor + PAGE)` blocks relocation;
    // the request below does not.
    let borrowed = vec![(floor, floor + PAGE)];
    let (reply, replies) = crossbeam_channel::bounded(1);
    sched.apply(Message::RelocateHolders {
        region,
        borrowed: borrowed.clone(),
        movers: Vec::new(),
        blocks: Arc::from([]),
        reply,
    });
    let found = replies.try_recv().expect("answered at once");
    assert_eq!(found.holders, vec![(key, false)]);
    assert!(!found.foreign);

    // Fenced by the borrowed hole `[floor, floor + PAGE)`, the writable half places no page of a
    // later request inside the hole while owned slots above the hole remain open to new pages.
    sched.apply(Message::Fence(region, borrowed));
    let later = proto::request::RequestId(503);
    admit(&mut sched, &mut pool, later);
    let placed_above = place(&mut sched, &mut pool, later)
        .expect("owned space above the borrowed hole remains usable under a hole fence");
    assert!(
        placed_above + PAGE <= floor || placed_above >= floor + PAGE,
        "no page lands inside the borrowed hole [{floor}, {}): got {placed_above}",
        floor + PAGE
    );
    assert!(
        placed_above >= floor + PAGE,
        "with space below the hole full, the later page lands in an owned slot above the hole: \
         {placed_above} (hole [{floor}, {}))",
        floor + PAGE
    );
    let ended = pages_of(&sched, below);
    sched.apply(Message::Cancel(
        below,
        proto::request::FinishReason::Cancelled,
    ));
    let _ = pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 8);
    free(&mut sched, &mut pool, &ended);
    let placed_below =
        place(&mut sched, &mut pool, later).expect("the room below the hole takes a new page too");
    assert!(
        placed_below + PAGE <= floor || placed_below >= floor + PAGE,
        "no page lands inside the borrowed hole [{floor}, {}): got {placed_below}",
        floor + PAGE
    );
}

/// A page the pool keeps after its owner detached is a cached block's: the allocator attributes
/// it to no owner, so no bound or reclaim counts it as a running request's.
#[test]
fn a_detached_owner_holds_no_page_the_pool_keeps() {
    let DualSchedulerFixture {
        mut sched,
        mut pool,
        stamped,
        submitted,
        ..
    } = make_transfer_scheduler();
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    let id = proto::request::RequestId(301);
    sched.apply(Message::AddRequest(
        gen_req(id.0, 16, false),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    let _ = pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 8);
    let owner = sched
        .requests
        .get(&id)
        .and_then(|entry| entry.owner)
        .map(|(owner, _)| owner)
        .expect("a running request has an owner");
    // The arena of the request's context.
    let arena = sched.arena(sched.groups[0].regions(0)[0]);

    // The pool asks the allocator to place one page of the request's context, as it does for a
    // step that grows it (`Completion::Upcall`).
    push_completion(
        &mut pool,
        RequestId(0),
        Completion::Upcall {
            question: 1,
            migrate: false,
            arena: Some(arena),
            demands: vec![storage::runtime::Demand {
                owner,
                context: 0,
                position: 16,
                arena,
                bytes: PAGE,
                align: PAGE,
                optional: false,
                copy_of: None,
            }],
            held: None,
        },
    );
    sched.step();
    assert!(
        drain_requests(&mut pool).into_iter().any(|(_, request)| matches!(
            request,
            Request::Reply { question: 1, ref offsets, .. } if offsets.first().copied().flatten().is_some()
        )),
        "the allocator places the request's page"
    );
    assert_eq!(sched.allocator.owners_past(arena, 0, &[owner]), vec![owner]);
    assert_eq!(sched.allocator.past_unowned_in(arena, 0, &[owner]), 0);

    // The request ends: its batch in flight returns and its owner detaches; the pool keeps the
    // page as a cached block's.
    sched.apply(Message::Cancel(id, proto::request::FinishReason::Cancelled));
    let batches: Vec<_> = submitted.lock().unwrap().drain(..).collect();
    for batch in batches {
        sched.apply(complete_batch_with_token(batch, 16, 42));
    }
    let _ = pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 8);
    assert!(sched.allocator.owners_past(arena, 0, &[owner]).is_empty());
    assert_eq!(sched.allocator.past_unowned_in(arena, 0, &[owner]), 1);
}

/// End-to-end scheduler test for the `[o0, o1, B2, o3, B4, o5]` dual-arena relocation layout:
/// - Hole fence excludes `B2` and `B4` while owned slots above floor (`o3`, `o5`) accept new
///   pages.
/// - `Message::RelocateHolders` names only holders in `B2`/`B4` (excluding movable pages in `o3`
///   and `o5`).
/// - After `B2`/`B4` clear, `Message::Relocate` atomically lifts the hole fence, caps allocations
///   at `L' = 4` slots, adopts `o5`'s pages into hole `B2`, proposes all alias moves in a single
///   `migrate` upcall, dispatches `Completion::Move` with zero copy budget and urgent carrier,
///   and signals `drained` once `o5`'s source pages receive `Completion::Freed` (with `o3`
///   untouched).
#[test]
fn page_relocation_moves_only_movers_above_new_end_with_zero_copy_budget() {
    let DualSchedulerFixture {
        mut sched,
        mut pool,
        submitted,
        stamped,
        ..
    } = transfer_scheduler(true);
    finish_initial_listing(&mut sched, &mut pool, Vec::new());
    let writable = (0..=u32::from(u8::MAX))
        .find(|&arena| sched.dual_pair(arena).is_some_and(|(rw, _)| rw == arena))
        .expect("the fixture has a dual arena");
    let region = u8::try_from(writable).unwrap();
    let length = std::num::NonZeroU32::new(16).unwrap();

    // Ensure the writable arena holds 6 single-page slots `[o0, o1, B2, o3, B4, o5]`.
    let seg = PAGE;
    let total_bytes = 6 * seg;
    let part = sched.arenas.part_bytes[&writable];
    assert!(
        total_bytes.is_multiple_of(part),
        "test page size must be a multiple of part bytes"
    );
    let seg_units = u32::try_from(seg / part).unwrap();
    let six_units = 6 * seg_units;
    let (rtx, _rrx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Resize(region, six_units, rtx));
    for (number, request) in drain_requests(&mut pool) {
        if let Request::SetTarget { arena, bytes } = request {
            push_completion(&mut pool, number, Completion::Resized { bytes });
            let _ = arena;
        }
    }
    sched.step();

    let owner_of = |sched: &Scheduler, id: proto::request::RequestId| {
        sched
            .requests
            .get(&id)
            .and_then(|entry| entry.owner)
            .map(|(owner, _)| owner)
            .expect("a running request has an owner")
    };
    let mut question = 0_u64;
    let mut place = |sched: &mut Scheduler, pool: &mut QueuePair, id| -> Option<u64> {
        question += 1;
        let demand = storage::runtime::Demand {
            owner: owner_of(sched, id),
            context: 0,
            position: 16,
            arena: writable,
            bytes: PAGE,
            align: PAGE,
            optional: false,
            copy_of: None,
        };
        push_completion(
            pool,
            RequestId(0),
            Completion::Upcall {
                question,
                migrate: false,
                arena: Some(writable),
                demands: vec![demand],
                held: None,
            },
        );
        sched.step();
        drain_requests(pool)
            .into_iter()
            .find_map(|(_, request)| match request {
                Request::Reply {
                    question: answered,
                    offsets,
                    ..
                } if answered == question => Some(offsets.first().copied().flatten()),
                _ => None,
            })
            .expect("allocator answers")
    };
    let pages_of = |sched: &Scheduler, id: proto::request::RequestId| -> Vec<(u64, u64)> {
        let owner = Some(owner_of(sched, id));
        sched
            .allocator
            .held_past(writable, 0)
            .into_iter()
            .filter(|&(_, _, holder)| holder == owner)
            .map(|(offset, bytes, _)| (offset, bytes))
            .collect()
    };
    let free = |sched: &mut Scheduler, pool: &mut QueuePair, pages: &[(u64, u64)]| {
        let pages = pages
            .iter()
            .map(|&(offset, bytes)| Page {
                arena: writable,
                offset,
                bytes,
            })
            .collect();
        push_completion(pool, RequestId(0), Completion::Freed { pages });
        sched.step();
    };
    let mut slot = 0_u32;
    let mut admit = |sched: &mut Scheduler, pool: &mut QueuePair, id: proto::request::RequestId| {
        sched.resume();
        sched.apply(Message::AddRequest(
            gen_req(id.0, 16, false),
            length,
            Vec::new(),
        ));
        sched.step();
        flush_stamped(sched, &stamped);
        for (number, request) in drain_requests(pool) {
            match request {
                Request::Attach { .. } => {
                    push_completion(pool, number, Completion::Attached { slot });
                    slot += 1;
                }
                Request::Take { .. } => {
                    push_completion(pool, number, Completion::Taken { blocks: Vec::new() });
                }
                _ => {}
            }
        }
        let _ = pump_pool_for_transfer(sched, pool, &stamped, 8);
        sched.control.take(hlse_core::serving::ControlInput::Pause);
        let batches: Vec<ScheduleOutput> = std::mem::take(&mut *submitted.lock().unwrap());
        for batch in batches {
            sched.apply(complete_batch_with_token(batch, 16, 42));
        }
        let _ = pump_pool_for_transfer(sched, pool, &stamped, 8);
    };

    // Place 5 requests across slots 0..5: o0=r0, o1=r1, B2=r2, o3=r3, B4=r4 (leaving o5 free).
    let reqs = [601, 602, 603, 604, 605, 606].map(proto::request::RequestId);
    for &id in &reqs {
        admit(&mut sched, &mut pool, id);
    }
    let mut placed_by_slot: Vec<(u64, proto::request::RequestId)> = Vec::new();
    for &id in &reqs[..5] {
        let off = place(&mut sched, &mut pool, id).expect("slot available");
        placed_by_slot.push((off, id));
    }
    placed_by_slot.sort_by_key(|&(off, _)| off);
    let r_b2 = placed_by_slot[2].1;
    let r_o3 = placed_by_slot[3].1;
    let r_b4 = placed_by_slot[4].1;
    let r_o5 = reqs[5];

    let borrowed = vec![(2 * seg, 3 * seg), (4 * seg, 5 * seg)];
    let movers = vec![(5 * seg, 6 * seg, 3 * seg)];
    let mut fence_ranges = borrowed.clone();
    fence_ranges.push((6 * seg, u64::MAX));

    // Apply hole fence `[B2, B4, 6*seg..MAX]`: a new page for `r_o5` MUST land in `o5` (`5*seg`),
    // NOT inside `B2` or `B4`!
    sched.apply(Message::Fence(region, fence_ranges));
    let o5_off = place(&mut sched, &mut pool, r_o5)
        .expect("owned slot o5 above the borrowed holes stays open under hole fence");
    assert_eq!(o5_off, 5 * seg);

    // `RelocateHolders` names ONLY `r_b2` and `r_b4`; `r_o3` and movable `r_o5` are excluded!
    let (htx, hrx) = crossbeam_channel::bounded(1);
    sched.apply(Message::RelocateHolders {
        region,
        borrowed: borrowed.clone(),
        movers: movers.clone(),
        blocks: Arc::from([]),
        reply: htx,
    });
    let holders = hrx.try_recv().expect("answered immediately");
    let mut expected_keys = vec![
        (sched.request_key(r_b2).unwrap(), false),
        (sched.request_key(r_b4).unwrap(), false),
    ];
    expected_keys.sort_unstable();
    assert_eq!(holders.holders, expected_keys);
    assert!(!holders.foreign);

    // Hand over / free `r_b2` and `r_b4`, then confirm `RelocatePages` is empty.
    for id in [r_b2, r_b4] {
        let pages = pages_of(&sched, id);
        sched.apply(Message::Cancel(id, proto::request::FinishReason::Cancelled));
        let _ = pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 8);
        free(&mut sched, &mut pool, &pages);
    }
    let (ptx, prx) = crossbeam_channel::bounded(1);
    sched.apply(Message::RelocatePages {
        region,
        borrowed: borrowed.clone(),
        movers: movers.clone(),
        reply: ptx,
    });
    assert!(prx.try_recv().unwrap().offsets.is_empty());

    // Phase 2: `Message::Relocate` with `new_units = 4 * seg_units` and mover `o5 -> B2`.
    let (dtx, drx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Relocate {
        region,
        new_units: 4 * seg_units,
        windows: movers,
        drained: dtx,
    });
    assert!(drx.try_recv().is_err(), "o5 source page not yet freed");

    // Pool asks `migrate(&[])`: scheduler proposes `(5*seg -> 2*seg)` in one upcall.
    question += 1;
    push_completion(
        &mut pool,
        RequestId(0),
        Completion::Upcall {
            question,
            migrate: true,
            arena: Some(writable),
            demands: Vec::new(),
            held: None,
        },
    );
    sched.step();
    let proposed: Vec<(Page, storage::runtime::Location)> = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(_, request)| match request {
            Request::Reply {
                question: answered,
                moves,
                ..
            } if answered == question => Some(moves),
            _ => None,
        })
        .expect("migrate answered");
    assert_eq!(
        proposed,
        vec![(
            Page {
                arena: writable,
                offset: 5 * seg,
                bytes: PAGE,
            },
            storage::runtime::Location::Page(Page {
                arena: writable,
                offset: 2 * seg,
                bytes: PAGE,
            })
        )],
        "only o5 moves into B2; o3 stays untouched"
    );

    // Pool emits `Completion::Move` for the alias move: scheduler tracks zero copy budget and
    // marks the worker group as urgent carrier.
    push_completion(
        &mut pool,
        RequestId(0),
        Completion::Move {
            id: 77,
            page: Page {
                arena: writable,
                offset: 5 * seg,
                bytes: PAGE,
            },
            to: storage::runtime::Location::Page(Page {
                arena: writable,
                offset: 2 * seg,
                bytes: PAGE,
            }),
            after: Vec::new(),
        },
    );
    sched.step();
    assert_eq!(
        sched
            .control
            .pending_carrier(u32::from(sched.groups[0].id().0)),
        Some(true),
        "alias move must mark worker group as urgent carrier"
    );

    // Pool finishes repointing and frees the source page in `o5`: `drained` fires immediately,
    // `r_o5` now holds `2 * seg`, and `r_o3` still holds `3 * seg`!
    free(&mut sched, &mut pool, &[(5 * seg, PAGE)]);
    assert_eq!(drx.try_recv(), Ok(()));
    assert_eq!(pages_of(&sched, r_o5), vec![(2 * seg, PAGE)]);
    assert_eq!(pages_of(&sched, r_o3), vec![(3 * seg, PAGE)]);
}

/// Regression for zero-progress busy-spin on expired `passed_over` deadlines: `starvation_due()`
/// must return `None` while the scheduler is paused or waiting on an open `Serving` decision
/// (`deciding() == true`), and must never return a deadline `<= now` (which would turn
/// `next_deadline()` into `Duration::ZERO` and busy-spin at 100% CPU).
#[test]
fn starvation_due_never_spins_when_paused_deciding_or_expired() {
    let (mut sched, _pool, _out_rx) = make_dual_scheduler(16, 16);
    sched.policy.config.report_period = Some(Duration::from_secs(60));
    let timeout = Duration::from_millis(50);
    sched.policy.config.starvation_timeout = Some(timeout);

    // Future deadline is reported while active and not deciding.
    let start = sched.clock.now();
    sched
        .requests
        .passed_over
        .insert(proto::request::RequestId(1), start);
    assert!(sched.starvation_due().is_some());

    // Pausing suppresses `starvation_due()` immediately because `dispatch()` cannot run.
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    assert_eq!(sched.starvation_due(), None);
    sched.control.take(hlse_core::serving::ControlInput::Resume);
    assert!(sched.starvation_due().is_some());

    // Once `starvation_timeout` has elapsed (`due <= now`), `starvation_due()` must return `None`
    // rather than re-arming a zero-duration wake-up spin.
    sched
        .requests
        .passed_over
        .insert(proto::request::RequestId(1), start - Duration::from_secs(1));
    assert_eq!(sched.starvation_due(), None);
}

/// Regression for zero-progress idle-move spin while halted: `has_idle_moves()` must return
/// `false` while `control.is_halted()` is true because carrier batches cannot launch until
/// `Resume`.
#[test]
fn has_idle_moves_is_false_while_halted() {
    let (mut sched, mut pool, _out_rx) = make_dual_scheduler(16, 16);
    let _ = drain_requests(&mut pool);

    let page = storage::runtime::Page {
        arena: 1,
        offset: 0,
        bytes: PAGE,
    };
    let dest = storage::runtime::Page {
        arena: 1,
        offset: 4 * PAGE,
        bytes: PAGE,
    };
    push_completion(
        &mut pool,
        RequestId(0),
        Completion::Upcall {
            question: 1,
            migrate: false,
            arena: Some(1),
            demands: Vec::new(),
            held: Some(vec![page]),
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);

    // Transition cleanly to `Halt::Granted` before queueing the move so no carrier launches.
    sched.control.take(hlse_core::serving::ControlInput::Halt);
    sched.step();
    assert!(
        sched.control.is_halted(),
        "scheduler must reach Halt::Granted"
    );

    push_completion(
        &mut pool,
        RequestId(0),
        Completion::Move {
            id: 1,
            page,
            to: storage::runtime::Location::Page(dest),
            after: Vec::new(),
        },
    );

    // Hold `pending_carrier` during `step()` so `start_moves` keeps the move queued in
    // `pair.moves`; because `is_halted()` is true, `carry_groups` does not launch a batch.
    // Clearing `pending_carrier` while still halted must still keep `has_idle_moves()` false
    // until `Resume`.
    sched
        .control
        .take(hlse_core::serving::ControlInput::MarkCarrier {
            group: 0,
            urgent: false,
        });
    sched.step();
    assert!(!sched.control.is_stopped(), "move must apply without fault");
    assert_eq!(sched.groups[0].in_flight, 0);
    sched
        .control
        .take(hlse_core::serving::ControlInput::ClearCarrier { group: 0 });
    assert!(
        !sched.has_idle_moves(),
        "halted scheduler must not report idle moves as ready"
    );
    sched.control.take(hlse_core::serving::ControlInput::Resume);
    assert!(
        sched.has_idle_moves(),
        "resumed scheduler with queued moves on an idle group must wake to carry them"
    );
}

/// Regression for `#440` (`test_a_change_of_model_files_loads_the_targets_weights[rollback]`):
/// - Under a complete non-shrinking, non-lending drain (`deadline == None, shrink == false,
///   lend == false`) with shared `kv_ro` (`ro_sessions == 2`) and `rw_mapped + ro_mapped ==
///   pool_ceiling_units`, `Scheduler` must still allow epoch-private `kv_rw` expansion up to
///   `kv_rw`'s per-region ceiling (`pool_ceiling_units`), emit `Output::ExpandArena`, and report
///   `below_reach == true` so in-flight decoding requests finish instead of failing with
///   `cache_capacity`.
/// - Under a shrinking or lending drain (`shrink == true` or `lend == true` or `deadline.is_some()`),
///   `NoExpandDuringDrain` remains strictly enforced and refuses expansion.
#[test]
fn complete_drain_under_shared_ro_expands_private_rw_while_lending_drain_refuses() {
    // `make_dual_scheduler` opens with `limit = 8192`: `3072 + 5120 == 8192` (`free_units == 0`).
    let (mut sched, mut pool, out_rx) = make_dual_scheduler(3072, 5120);
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    sched.apply(Message::RegionSessions(0, 1, 1));
    sched.apply(Message::RegionSessions(1, 2, 1));
    assert_eq!(sched.arenas.expand.free_units(0), Some(0));

    // Start a complete non-shrinking, non-lending drain (`deadline = None, shrink = false, lend = false`).
    let (drain_tx, _drain_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Drain(
        MigrationCause::Drain,
        None,
        false,
        false,
        drain_tx,
    ));
    assert!(
        sched.serving.allows_arena_expansion(),
        "complete non-lending drain without deadline must permit private kv_rw expansion"
    );
    assert!(
        sched.can_grow_mutable_under_shared_ro(0).unwrap(),
        "shared kv_ro with rw_mapped (3072) < pool_ceiling_units (8192) must allow private kv_rw growth"
    );
    assert!(
        sched.can_grow_dual_mutable(0, 1, false).unwrap(),
        "unified can_grow_dual_mutable must allow private kv_rw growth during complete drain"
    );
    while out_rx.try_recv().is_ok() {}
    assert!(
        sched.expand_arena(0, PAGE),
        "complete drain under shared kv_ro must emit ExpandArena for epoch-private kv_rw"
    );
    let flight_id = match out_rx.try_recv() {
        Ok(Output::ExpandArena {
            target: 0,
            donor: 1,
            units,
            flight_id,
        }) if units > 0 => flight_id,
        other => panic!("expected Output::ExpandArena(0, 1), got {other:?}"),
    };
    assert!(
        sched.below_reach(0),
        "below_reach must be true while private kv_rw expansion is in flight during complete drain"
    );
    // Cancel in-flight and resume so we can verify lending/shrinking drain still forbids expansion.
    sched.apply(Message::CancelExpand {
        target: 0,
        flight_id,
        free_units: Some((0, 1)),
        donor_pinned: false,
    });
    sched.apply(Message::Resume);
    // Clear exhaustion via session/capacity update, then start a lending/shrinking drain.
    sched.apply(Message::RegionSessions(1, 2, 2));
    let (lend_tx, _lend_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Drain(
        MigrationCause::Drain,
        None,
        true,
        true,
        lend_tx,
    ));
    assert!(
        !sched.serving.allows_arena_expansion(),
        "lending/shrinking drain must enforce NoExpandDuringDrain"
    );
    assert!(!sched.can_grow_mutable_under_shared_ro(0).unwrap());
    assert!(!sched.can_grow_dual_mutable(0, 1, true).unwrap());
    assert!(
        !sched.expand_arena(0, PAGE),
        "lending/shrinking drain must refuse ExpandArena"
    );
}

/// Regression test: fencing either half of a dual arena for an active handover release plan must
/// suppress `Output::ExpandArena` on both halves (so segments cannot be appended past the planned
/// tail), and `Message::Unfence` must lift the fence and clear any `donor_pinned` state cleanly.
#[test]
fn fenced_dual_arena_suppresses_expand_arena_until_unfence() {
    let (mut sched, mut pool, out_rx) = make_dual_scheduler(665, 6170);
    finish_initial_listing(&mut sched, &mut pool, Vec::new());
    while out_rx.try_recv().is_ok() {}

    // Fencing `kv_ro` (arena 1) suppresses expansion on both `kv_rw` (0) and `kv_ro` (1).
    sched.apply(Message::Fence(1, vec![(PAGE, u64::MAX)]));
    assert!(
        !sched.expand_arena(0, PAGE),
        "kv_rw must not emit ExpandArena while paired kv_ro is fenced"
    );
    assert!(
        !sched.expand_arena(1, PAGE),
        "kv_ro must not emit ExpandArena while fenced"
    );
    assert!(out_rx.try_recv().is_err());

    // Lifting the fence via `Message::Unfence` re-enables expansion cleanly.
    sched.apply(Message::Unfence);
    assert!(
        sched.expand_arena(0, PAGE),
        "Unfence must restore dual-arena expansion"
    );
    assert!(matches!(
        out_rx.try_recv(),
        Ok(Output::ExpandArena { target: 0, .. })
    ));
}

/// Regression for S7 front (`07:24:18`/`07:24:22` 7 boundary preempts + `1,217ms` ITL):
/// 1. When only `kv_ro` (arena 1) is fenced for handover and `free_units > 0`, unfenced `kv_rw`
///    (arena 0) may expand strictly up to `free_units` from the shared free pool without touching
///    fenced `kv_ro`, whereas fencing `kv_rw` itself still blocks expansion.
/// 2. Before `handover::describe_release` fences `kv_ro`, `Message::ProvisionDualWritable(1)`
///    allocates a `DualExpandPolicy` flight covering `kv_rw`'s active `writable_next_block_places`
///    slot deficit; once `kv_ro` is fenced, `ProvisionDualWritable(1)` returns `None`.
#[test]
fn fenced_kv_ro_allows_kv_rw_free_pool_expansion_and_provision_dual_writable_sizes_before_fence() {
    let (mut sched, mut pool, out_rx, stamped) = make_dual_scheduler_stamped(2, 6);
    sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
    sched.policy.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
    sched.policy.config.max_running_requests = 8;
    finish_initial_listing(&mut sched, &mut pool, Vec::new());
    while out_rx.try_recv().is_ok() {}

    // 1. Report 1 parked free-pool unit via `Message::PoolFree` and fence ONLY `kv_ro` (arena 1):
    //    `kv_rw` (arena 0) must emit a free-pool expansion clamped to 1 unit without touching `ro`,
    //    while `kv_ro` itself remains blocked.
    sched.apply(Message::PoolFree(0, 1, 1));
    sched.apply(Message::Fence(1, vec![(PAGE, u64::MAX)]));
    assert!(
        !sched.expand_arena(1, PAGE),
        "fenced kv_ro must still refuse expansion"
    );
    assert!(
        sched.expand_arena(0, 4 * PAGE),
        "unfenced kv_rw must expand from parked free_pool even while kv_ro is fenced"
    );
    match out_rx.try_recv() {
        Ok(Output::ExpandArena {
            target: 0,
            donor: 1,
            units: 1,
            flight_id,
        }) => {
            // Cancel the flight cleanly to reset `in_flight` and clear `free_units` to 0.
            sched.apply(Message::CancelExpand {
                target: 0,
                flight_id,
                free_units: Some((0, 2)),
                donor_pinned: false,
            });
        }
        other => panic!("expected ExpandArena clamped to 1 free unit, got {other:?}"),
    }

    // With `free_units == 0` and `kv_ro` still fenced, `kv_rw` must NOT touch fenced `kv_ro`.
    assert!(
        !sched.expand_arena(0, PAGE),
        "kv_rw must not migrate from fenced kv_ro once free_pool is 0"
    );

    // Fencing `kv_rw` itself blocks even free-pool expansion.
    sched.apply(Message::PoolFree(0, 1, 3));
    sched.apply(Message::Fence(0, vec![(PAGE, u64::MAX)]));
    assert!(
        !sched.expand_arena(0, PAGE),
        "fenced kv_rw must refuse expansion even when free_pool > 0"
    );
    sched.apply(Message::Unfence);
    sched.apply(Message::PoolFree(0, 0, 4));
    while out_rx.try_recv().is_ok() {}

    // 2. Admit two active requests into `kv_rw` (`2 * PAGE`) while `kv_ro` is fenced so both
    //    pages of `kv_rw` are held by running requests and no automatic expansion has started yet.
    //    While `kv_ro` is fenced, `Message::ProvisionDualWritable(1)` must return `None`.
    sched.apply(Message::Fence(1, vec![(PAGE, u64::MAX)]));
    for req_id in [77u64, 78u64] {
        sched.apply(Message::AddRequest(
            slot_test_request(req_id, vec![req_id as u32; 16], None),
            std::num::NonZeroU32::new(64).unwrap(),
            Vec::new(),
        ));
    }
    let mut seen = Admissions::default();
    pump_admissions(&mut sched, &mut pool, &stamped, &mut seen, 20);
    assert_eq!(
        seen.attached.len(),
        2,
        "both requests must be attached and running on kv_rw"
    );
    let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::ProvisionDualWritable(1, reply_tx));
    assert_eq!(
        reply_rx.try_recv(),
        Ok(None),
        "ProvisionDualWritable must return None while kv_ro is already fenced"
    );

    // Lifting `kv_ro`'s fence via empty `Message::Fence(1, vec![])` must restore expansion;
    // `ProvisionDualWritable(1)` must now return a `DualExpandPolicy` flight covering `kv_rw`'s
    // active `writable_next_block_places` slot deficit BEFORE the next handover fences `kv_ro`.
    sched.apply(Message::Fence(1, Vec::new()));
    let (prov_tx, prov_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::ProvisionDualWritable(1, prov_tx));
    let flight = prov_rx
        .try_recv()
        .expect("ProvisionDualWritable must reply synchronously");
    assert!(
        matches!(flight, Some((0, 1, units, _)) if units >= 1),
        "ProvisionDualWritable must return an expansion flight for kv_rw deficit before fence, got {flight:?}"
    );
}

/// Regression for S7 transient surge preemption during `handover::describe_release`'s multi-second
/// `demote_unheld` fence (`request=644` when `running 30 -> 35`):
/// 1. When `kv_rw` is completely idle (`rw_held == 0`, no active requests), `ProvisionDualWritable`
///    returns `None` so cold switches do not borrow from `kv_ro`.
/// 2. When `kv_rw` has active held pages (`rw_held > 0`) but zero free headroom (even with no
///    per-request next-block deficit yet), `ProvisionDualWritable` returns a `DualExpandPolicy`
///    flight covering the verified `dual_steady_rw_headroom_bytes` cushion before `kv_ro` is
///    fenced.
/// 3. Once that headroom is mapped into `kv_rw`, `ProvisionDualWritable` returns `None` (no
///    redundant expansion) and `RwToRo` (`grow_immutable`) does not immediately take it back.
#[test]
fn provision_dual_writable_covers_steady_headroom_when_active_and_skips_when_idle_or_satisfied() {
    let (mut sched, mut pool, _out_rx) = make_dual_scheduler(2, 10);
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    // 1. Completely idle `kv_rw` (`rw_held == 0`, no running/waiting requests): must return None.
    let (idle_tx, idle_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::ProvisionDualWritable(1, idle_tx));
    assert_eq!(
        idle_rx.try_recv(),
        Ok(None),
        "idle kv_rw must not trigger pre-fence provisioning"
    );

    // 2. Occupy both `PAGE` slots of `kv_rw` (`rw_held == 2 * PAGE == rw_cap`, `rw_effective_free == 0`)
    //    without any waiting requests or `writable_next_block_places` deficit (simulating steady
    //    running requests that already hold their recurrent-state pages right before handover).
    let held_pages = vec![
        storage::runtime::Page {
            arena: 0,
            offset: 0,
            bytes: PAGE,
        },
        storage::runtime::Page {
            arena: 0,
            offset: PAGE,
            bytes: PAGE,
        },
    ];
    push_completion(
        &mut pool,
        storage::runtime::RequestId(0),
        Completion::Upcall {
            question: 1,
            migrate: false,
            arena: Some(0),
            demands: Vec::new(),
            held: Some(held_pages),
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);

    let (prov_tx, prov_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::ProvisionDualWritable(1, prov_tx));
    let (target, donor, units, _flight_id) = match prov_rx.try_recv() {
        Ok(Some(flight)) => flight,
        other => panic!(
            "active kv_rw with zero free headroom must provision before fence, got {other:?}"
        ),
    };
    assert_eq!((target, donor), (0, 1));
    assert!(
        units >= 1,
        "headroom provision must request at least 1 unit"
    );

    // 3. Complete the expansion (`kv_rw` grows from 2 -> 2 + units, `kv_ro` shrinks symmetrically):
    //    now `kv_rw` holds its verified steady headroom, so a second `ProvisionDualWritable(1)`
    //    must return `None`, and `grow_immutable` must not bounce those segments back (`RwToRo`
    //    hysteresis floor sits strictly above `rw_held + steady_headroom`).
    let new_rw_units = 2 + units;
    let new_ro_units = 10 - units;
    let (ro_tx, _ro_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Resize(1, new_ro_units, ro_tx));
    let (rw_tx, _rw_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Resize(0, new_rw_units, rw_tx));
    sched.apply(Message::PoolFree(0, 0, 1));

    let (again_tx, again_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::ProvisionDualWritable(1, again_tx));
    assert_eq!(
        again_rx.try_recv(),
        Ok(None),
        "satisfied kv_rw headroom must not trigger redundant pre-fence provisioning"
    );
    assert_eq!(
        sched.grow_immutable(1, PAGE, sched.dual_rw_reserve_bytes(0)),
        arenas::ImmutableGrowth::Evict,
        "provisioned steady headroom must remain strictly below RwToRo rw_high"
    );
}

/// Regression for P0 #2 (`handover::describe_release` Tier 1 tail compaction): while a release
/// plan's `Message::Fence` stands on `kv_ro` at `[floor_bytes, u64::MAX)`, issuing
/// `Message::Bound(1, kept, None, BoundMode::Compact)` must evacuate held pages past `floor_bytes`
/// into unfenced slots strictly below `floor_bytes` via `migrate(&[])`, answer `Bounded::Reached`,
/// and keep the active fence intact until `Message::Unfence`.
#[test]
fn fenced_kv_ro_bound_compact_evacuates_tail_pages_below_floor_and_keeps_fence() {
    // Two 2 MiB slab cells on `kv_ro` (arena 1): 1 free cell below `floor = SEG` and 1 live page
    // sitting in the tail past `floor`.
    const SEG: u64 = 2 << 20;
    let slab_units = u32::try_from(SEG / PAGE).unwrap().max(1);
    let floor_bytes = u64::from(slab_units) * PAGE;
    let (mut sched, mut pool, _out_rx) = make_dual_scheduler(slab_units, 2 * slab_units);
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    // Place a held page past `floor_bytes` in `kv_ro` (arena 1).
    let tail_page = storage::runtime::Page {
        arena: 1,
        offset: floor_bytes,
        bytes: PAGE,
    };
    push_completion(
        &mut pool,
        storage::runtime::RequestId(0),
        Completion::Upcall {
            question: 1,
            migrate: false,
            arena: Some(1),
            demands: Vec::new(),
            held: Some(vec![tail_page]),
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);

    // Arm the handover fence at `[floor_bytes, u64::MAX)` and run `BoundMode::Compact` to
    // `kept = slab_units` (exactly as `describe_release` does before reporting holders).
    sched.apply(Message::Fence(1, vec![(floor_bytes, u64::MAX)]));
    let (bound_tx, bound_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::Bound(
        1,
        slab_units,
        None,
        BoundMode::Compact,
        bound_tx,
    ));
    sched.step();

    // Initial `SetTarget` reports `2 * floor_bytes` because `tail_page` still sits past `floor`.
    let set_target_1 = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| matches!(req, Request::SetTarget { arena: 1, .. }).then_some(id))
        .expect("BoundMode::Compact must issue initial SetTarget on fenced kv_ro");
    push_completion(
        &mut pool,
        set_target_1,
        Completion::Resized {
            bytes: 2 * floor_bytes,
        },
    );
    sched.step();
    for (id, req) in drain_requests(&mut pool) {
        if matches!(req, Request::List) {
            push_completion(&mut pool, id, Completion::Listing { keys: Vec::new() });
        }
    }
    sched.step();
    let _ = drain_requests(&mut pool);

    // Deliver the pool's `migrate(&[])` upcall: `Slabs::evacuate_tail` must move `tail_page`
    // strictly below `floor_bytes` (outside the fenced tail).
    push_completion(
        &mut pool,
        storage::runtime::RequestId(0),
        Completion::Upcall {
            question: 2,
            migrate: true,
            arena: Some(1),
            demands: Vec::new(),
            held: None,
        },
    );
    sched.step();
    let moves = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(_, req)| match req {
            Request::Reply {
                question: 2, moves, ..
            } => Some(moves),
            _ => None,
        })
        .expect("migrate upcall must reply with evacuation moves");
    assert_eq!(
        moves.len(),
        1,
        "expected tail_page to be evacuated below floor"
    );
    let (src, dst) = match moves[0] {
        (src, storage::runtime::Location::Page(dst)) => (src, dst),
        ref other => panic!("expected intra-arena page move, got {other:?}"),
    };
    assert_eq!(src, tail_page);
    assert_eq!(dst.arena, 1);
    assert!(
        dst.offset.saturating_add(dst.bytes) <= floor_bytes,
        "evacuated destination {dst:?} must land strictly below fenced floor {floor_bytes}"
    );

    // Complete the move (`Freed` releases `tail_page` past the floor) and answer the follow-up
    // `SetTarget` at `floor_bytes`.
    push_completion(
        &mut pool,
        storage::runtime::RequestId(0),
        Completion::Freed {
            pages: vec![tail_page],
        },
    );
    sched.step();
    let set_target_2 = drain_requests(&mut pool)
        .into_iter()
        .find_map(|(id, req)| {
            matches!(req, Request::SetTarget { arena: 1, bytes } if bytes == floor_bytes)
                .then_some(id)
        })
        .expect("evacuating tail_page below floor must trigger follow-up SetTarget(floor_bytes)");
    push_completion(
        &mut pool,
        set_target_2,
        Completion::Resized { bytes: floor_bytes },
    );
    sched.step();

    assert_eq!(
        bound_rx.try_recv(),
        Ok(Bounded::Reached(slab_units)),
        "BoundMode::Compact on fenced kv_ro must settle Bounded::Reached once tail clears"
    );
    assert!(
        sched.arenas.fences.contains_key(&1),
        "completing BoundMode::Compact must leave the handover fence standing until Message::Unfence"
    );
}

#[test]
fn active_requests_reports_running_plus_waiting_requests() {
    let (mut sched, mut pool, _outputs, stamped) = make_slot_region_scheduler(8);
    let group = sched.groups[0].id();
    assert_eq!(state_slot_rows(&mut sched, &mut pool, &stamped, 2, 2), 2);
    sched.apply(Message::StepChunks(
        group,
        StepChunks {
            slots_per_chunk: 2,
            total: 4,
            mapped: [0].into_iter().collect(),
        },
    ));

    let query_active = |sched: &mut Scheduler| {
        let (tx, rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::ActiveRequests(tx));
        rx.try_recv().expect("ActiveRequests replies immediately")
    };
    assert_eq!(query_active(&mut sched), 0);

    // Queue 4 requests when only 2 slots are backed: 2 admit into `serving` and 2 stay in
    // `requests.waiting`, so `ActiveRequests` must report all 4.
    for id in 0..4_u64 {
        sched.apply(Message::AddRequest(
            slot_test_request(200 + id, vec![id as u32 + 1; 16], None),
            std::num::NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
    }
    let mut seen = Admissions::default();
    pump_admissions(&mut sched, &mut pool, &stamped, &mut seen, 10);
    assert_eq!(seen.attached.len(), 2);
    assert_eq!(query_active(&mut sched), 4);
}

/// Regression for `#1305` Problem A(i): in a hybrid model with `K` distinct writable page sizes
/// mapped onto `kv_rw` (`128 KiB`, `1.25 MiB`, `64 MiB` in `256 MiB` slab cells),
/// `dual_rw_reserve_bytes` must round each distinct writable size class up to whole `part(rw)`
/// slab cells rather than summing raw bytes (`65.8 MiB -> 1 cell`), so `RwToRo` never strips
/// `kv_rw` below its multi-size-class slab floor and oscillates `3 <-> 4`.
#[test]
fn dual_rw_reserve_bytes_rounds_each_writable_size_class_to_whole_slab_cells() {
    const SEG: u64 = 256 * 1024 * 1024;
    const SMALL_PAGE: u64 = 128 * 1024;
    const KV_PAGE: u64 = 1_310_720;
    const STATE_PAGE: u64 = 64_389_120;

    let mut pool = QueuePair::create(1 << 20, 1).unwrap();
    let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
    let mut scratch = Vec::new();
    while pool.next_request(&mut scratch).unwrap() {}
    let group_id = GroupId(0);
    let layout = Open {
        oldest: runtime::VERSIONS.oldest(),
        newest: Some(runtime::VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: vec![
            Region {
                name: "kv-rw".to_owned(),
                tier: Medium::Device,
                space: "kv".to_owned(),
                unit_bytes: SEG,
                part_bytes: SEG,
                reserved: 0,
                units: 4,
                limit: 250,
                segments: Vec::new(),
                memory: String::new(),
            },
            Region {
                name: "kv-ro".to_owned(),
                tier: Medium::Device,
                space: "kv".to_owned(),
                unit_bytes: SEG,
                part_bytes: SEG,
                reserved: 0,
                units: 246,
                limit: 250,
                segments: Vec::new(),
                memory: String::new(),
            },
            Region {
                name: "slots 1".to_owned(),
                tier: Medium::Device,
                space: "slots 1".to_owned(),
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
                context: Some(Context::Appended { positions: 64 }),
                pages: vec![(SMALL_PAGE, 64), (KV_PAGE, 64)],
            },
            Class {
                units: 1,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: Some(Context::Overwritten),
                pages: vec![(STATE_PAGE, 64)],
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
        regions: vec![(0, 4), (1, 246), (2, 4)],
        segments: vec![
            Segments::default(),
            Segments::default(),
            Segments::default(),
        ],
        limits: vec![250, 250, 4],
        registers: vec![Registers { completed: vec![0] }],
        session: 1,
        version: Some(runtime::VERSIONS.newest()),
        transports: Vec::new(),
    };
    let mut cap = capacity();
    cap.functions.insert("prefill".to_owned(), 16);
    cap.buckets = CapturedShapes::from(vec![Shape {
        function: Cow::Borrowed("prefill"),
        mode: StepMode::default(),
        rows: 16,
        tokens: 64,
        extent: BatchExtent::None,
    }]);
    let group_cfg = WorkerGroupConfig::data_parallel(
        &["localhost".to_owned()],
        DeviceKind::Cpu,
        1,
        1,
        2,
        BTreeMap::new(),
    )
    .remove(0);
    let (out_tx, _out_rx) = crossbeam_channel::unbounded();
    let sched = Scheduler::new(
        SchedulerConfig::default(),
        GenerationLimits::default(),
        &layout,
        &opened,
        0,
        engine,
        vec![(group_cfg, cap)],
        built_in(),
        Box::new(RecordingExecutor::default()),
        out_tx,
        Arc::new(Generations::new(1, 1)),
        tuned(),
    )
    .expect("hybrid dual-arena scheduler builds on CPU");

    // Raw bytes of 1 page per size class sum to ~65.8 MiB (< 1 segment), but the 3 distinct slab
    // size classes physically occupy 3 whole 256 MiB slab cells (`rw_reserve_units = 3`,
    // `rw_high >= 5`), refusing `RwToRo` shrinkage from 4 -> 3.
    assert_eq!(sched.dual_rw_reserve_bytes(0), 3 * SEG);

    // Single-size-class dual-arena scheduler remains at exactly 1 slab cell.
    let (single_sched, _single_pool, _single_out) = make_dual_scheduler(4, 16);
    assert_eq!(single_sched.dual_rw_reserve_bytes(0), PAGE);
}

/// Regression for `#1305` Problem B (`S6` `L34479..L34480` `req=371` false self-preemption):
/// when `kv_rw` is actively expanding (`RoToRw` in flight) and a normal PD handoff import is
/// already submitted and copying cleanly (`submitted_at.is_some() && !shortage_wait`), a local
/// non-continuation decode request hitting a `kv_rw` shortage must defer for the in-flight
/// expansion rather than tripping `yield_fresh_for_imports` and self-preempting.
#[test]
fn in_flight_submitted_handoff_import_does_not_preempt_local_decode_while_dual_expanding() {
    let DualSchedulerFixture {
        mut sched,
        mut pool,
        outputs: out_rx,
        stamped,
        submitted,
        ..
    } = transfer_scheduler(true);
    finish_initial_listing(&mut sched, &mut pool, Vec::new());

    // Admit local non-continuation request 1 (`16` prompt tokens -> 1 full page) and complete its
    // prefill batch so it advances into decode (`computed == 16`, holding writable pages in
    // `kv_rw` and preemptible) and submits its decode `Request::Grow` for page 2.
    let req1 = proto::request::RequestId(1);
    let req2 = proto::request::RequestId(2);
    sched.apply(Message::AddRequest(
        gen_req(1, 16, false),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 8);
    let prefill_batch = submitted
        .lock()
        .unwrap()
        .pop()
        .expect("req1 prefill batch must be submitted");
    let req1_owner = sched.requests.get(&req1).unwrap().owner.unwrap().0;

    // Pause before finishing prefill so `Commit` settles cleanly, then resume to capture req1's
    // decode `Request::Grow` id for page 2 before completing it.
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    sched.apply(complete_batch_with_token(prefill_batch, 16, 42));
    pump_pool_for_transfer(&mut sched, &mut pool, &stamped, 4);
    assert_eq!(sched.serving.view(req1).unwrap().generated, 1);

    sched.control.take(hlse_core::serving::ControlInput::Resume);
    let mut decode_grow_id = None;
    for _ in 0..4 {
        sched.step();
        flush_stamped(&mut sched, &stamped);
        for (id, req) in drain_requests(&mut pool) {
            if let Request::Grow { items, .. } = req
                && items.iter().any(|(owner, _)| *owner == req1_owner)
            {
                decode_grow_id = Some(id);
            }
        }
        if decode_grow_id.is_some() {
            break;
        }
    }
    let decode_grow_id = decode_grow_id.expect("req1 decode step must submit Request::Grow");

    // Arrive continuation request 2 whose handoff `Request::Import` is submitted and copying
    // cleanly (`submitted_at.is_some()`, `shortage_wait == false`).
    sched.apply(Message::AddRequest(
        proto::request::Request::Generation(Box::new(proto::request::GenerationRequest {
            request_id: req2,
            trace: 0,
            prompt_token_ids: vec![9; 32],
            multimodal_inputs: proto::request::MultimodalInputs::default(),
            sampling: proto::request::SamplingParams::default(),
            max_und_tokens: 16,
            priority: 0,
            cache: proto::request::CachePolicy::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: Some(proto::request::Lend {
                endpoint: None,
                session: 3,
                owner: 99,
                tokens: 16,
                root: None,
            }),
            extras: Default::default(),
        })),
        std::num::NonZeroU32::new(16).unwrap(),
        Vec::new(),
    ));
    let mut saw_submitted_import = false;
    for _ in 0..4 {
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                Request::Attach { .. } => {
                    push_completion(&mut pool, id, Completion::Attached { slot: 1 });
                }
                Request::Take { .. } => {
                    push_completion(&mut pool, id, Completion::Taken { blocks: Vec::new() });
                }
                Request::Import { follow: false, .. } => {
                    saw_submitted_import = true;
                }
                _ => {}
            }
        }
        if saw_submitted_import {
            break;
        }
    }
    assert!(
        saw_submitted_import,
        "handoff import must be submitted in flight"
    );
    assert!(sched.serving.has_pending_imports());
    assert!(
        sched.handoff.imports.values().any(|p| p
            .transfer()
            .is_some_and(|t| t.submitted_at.is_some() && !t.shortage_wait)),
        "expected an actively copying (non-shortage-waiting) handoff import"
    );

    // Start an in-flight `RoToRw` expansion on `kv_rw` (`arena 0`) so `below_reach(0) == true`.
    assert!(sched.expand_arena(0, PAGE));
    assert!(
        out_rx.try_iter().any(|out| matches!(
            out,
            Output::ExpandArena {
                target: 0,
                donor: 1,
                ..
            }
        )),
        "expected ExpandArena(0 <- 1) in flight"
    );

    // Fill `kv_rw` (`arena 0`, 64 pages) via `Completion::Upcall` reconciliation so `room`
    // genuinely has zero free pages and `relieve` executes `plan_shortage_relief` (`L728..L779`).
    push_completion(
        &mut pool,
        RequestId(0),
        Completion::Upcall {
            question: 1,
            migrate: false,
            arena: Some(0),
            demands: Vec::new(),
            held: Some(
                (0..64_u64)
                    .map(|i| Page {
                        arena: 0,
                        offset: i * PAGE,
                        bytes: PAGE,
                    })
                    .collect(),
            ),
        },
    );
    sched.step();
    let _ = drain_requests(&mut pool);
    assert_eq!(sched.allocator.usage(0), (64 * PAGE, 64 * PAGE));
    assert!(sched.below_reach(0));

    // Deliver a `kv_rw` shortage on local non-continuation `req1`'s decode `Grow`: with `kv_rw`
    // actively expanding and `req2` merely copying in flight (not blocked on room), `req1` must
    // defer in shortage wait rather than self-preempting via `yield_fresh_for_imports`.
    push_completion(
        &mut pool,
        decode_grow_id,
        Completion::Shortage {
            owner: Some(req1_owner),
            rollback_pages: Vec::new(),
        },
    );
    sched.step();
    assert!(
        sched.serving.preempted().is_empty(),
        "in-flight submitted LocalCopy must not falsely preempt local decode while kv_rw expands: {:?}",
        sched.serving.preempted()
    );
    assert!(
        sched.serving.is_shortage_waiting(req1),
        "local decode req1 must defer for the in-flight dual-arena expansion"
    );
}

struct HybridDualFixture {
    sched: Scheduler,
    pool: QueuePair,
    out_rx: crossbeam_channel::Receiver<Output>,
    stamped: Arc<Mutex<Vec<Request>>>,
    seg: u64,
    small_page: u64,
    kv_page: u64,
    state_page: u64,
}

/// Builds a hybrid Qwen3.6-like dual-arena scheduler (`kv_rw` arena 0, `kv_ro` arena 1) with three
/// distinct writable page sizes (`128 KiB`, `1.25 MiB`, and `64.39 MiB` overwritten state) in
/// `256 MiB` segments (`4` `64.39 MiB` slab cells per segment).
fn make_hybrid_dual_scheduler(rw_segs: u32, ro_segs: u32) -> HybridDualFixture {
    const SEG: u64 = 256 * 1024 * 1024;
    const SMALL_PAGE: u64 = 128 * 1024;
    const KV_PAGE: u64 = 1_310_720;
    const STATE_PAGE: u64 = 64_389_120;

    let total_segs = rw_segs + ro_segs;
    let mut pool = QueuePair::create(1 << 20, 1).unwrap();
    let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
    let mut scratch = Vec::new();
    while pool.next_request(&mut scratch).unwrap() {}
    let group_id = GroupId(0);
    let layout = Open {
        oldest: runtime::VERSIONS.oldest(),
        newest: Some(runtime::VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: vec![
            Region {
                name: "kv-rw".to_owned(),
                tier: Medium::Device,
                space: "kv".to_owned(),
                unit_bytes: SEG,
                part_bytes: SEG,
                reserved: 0,
                units: rw_segs,
                limit: total_segs,
                segments: Vec::new(),
                memory: String::new(),
            },
            Region {
                name: "kv-ro".to_owned(),
                tier: Medium::Device,
                space: "kv".to_owned(),
                unit_bytes: SEG,
                part_bytes: SEG,
                reserved: 0,
                units: ro_segs,
                limit: total_segs,
                segments: Vec::new(),
                memory: String::new(),
            },
            Region {
                name: "slots 1".to_owned(),
                tier: Medium::Device,
                space: "slots 1".to_owned(),
                unit_bytes: 256,
                part_bytes: 256,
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
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: Some(Context::Appended { positions: 64 }),
                pages: vec![(SMALL_PAGE, 64), (KV_PAGE, 64)],
            },
            Class {
                units: 1,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: Some(Context::Overwritten),
                pages: vec![(STATE_PAGE, 64)],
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
            slots: 32,
            regions: vec![vec![0, 1], vec![0, 1], Vec::new()],
            receives: Vec::new(),
            parts: Vec::new(),
        }],
        schedulers: vec![vec![group_id]],
    };
    let opened = Opened {
        regions: vec![(0, rw_segs), (1, ro_segs), (2, 32)],
        segments: vec![
            Segments::default(),
            Segments::default(),
            Segments::default(),
        ],
        limits: vec![total_segs, total_segs, 32],
        registers: vec![Registers { completed: vec![0] }],
        session: 1,
        version: Some(runtime::VERSIONS.newest()),
        transports: vec![storage::runtime::TransportCode(1)],
    };
    let mut cap = capacity();
    cap.call_window = 1;
    cap.kv_cache = Some(proto::config::KvCacheConfig {
        block_size: std::num::NonZeroU32::new(64),
        host_tier: false,
        ..proto::config::KvCacheConfig::default()
    });
    cap.cache_groups = vec![
        (hlse_core::contexts::ContextDecl::append(), 64),
        (hlse_core::contexts::ContextDecl::overwrite(), 1),
    ];
    cap.functions.insert("prefill".to_owned(), 32);
    cap.functions.insert("decode".to_owned(), 32);
    cap.buckets = CapturedShapes::from(vec![
        Shape::prefill(32, 256, StepMode::PREFILL_GREEDY),
        Shape::prefill(32, 256, StepMode::PREFILL_WRITE),
        Shape::prefill(32, 256, StepMode::PREFILL_OUTPUT),
        Shape::decode(32, true),
        Shape::decode(32, false),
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
    let executor = RecordingExecutor::default();
    let stamped = Arc::clone(&executor.stamped);
    let mut sched = Scheduler::new(
        SchedulerConfig::default(),
        GenerationLimits {
            features: proto::request::GenerationFeatures::UNDERSTANDING,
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
    .expect("hybrid dual-arena scheduler builds on CPU");
    finish_initial_listing(&mut sched, &mut pool, Vec::new());
    HybridDualFixture {
        sched,
        pool,
        out_rx,
        stamped,
        seg: SEG,
        small_page: SMALL_PAGE,
        kv_page: KV_PAGE,
        state_page: STATE_PAGE,
    }
}

/// Helper: populates hybrid `kv_rw` (`arena 0`, `rw_segs` segments of `256 MiB`, `4 * rw_segs`
/// `64.39 MiB` slab cells) with 1 carved `SMALL_PAGE` cell (1 page held), 1 carved `KV_PAGE` cell
/// (1 page held), and `state_cells` carved `STATE_PAGE` cells (each 100% full).
fn populate_hybrid_rw_cells(
    sched: &mut Scheduler,
    pool: &mut QueuePair,
    question: u64,
    small_page: u64,
    kv_page: u64,
    state_page: u64,
    state_cells: u64,
) {
    let mut held = Vec::with_capacity(state_cells as usize + 2);
    // Cell 0: 1 small page held -> ~64 MiB vacant inside the 128 KiB run.
    held.push(Page {
        arena: 0,
        offset: 0,
        bytes: small_page,
    });
    // Cell 1: 1 KV page held -> ~63 MiB vacant inside the 1.25 MiB run.
    held.push(Page {
        arena: 0,
        offset: state_page,
        bytes: kv_page,
    });
    // Cells 2..2+state_cells: each holds 1 full 64.39 MiB recurrent-state page (0 vacant slots).
    for i in 0..state_cells {
        held.push(Page {
            arena: 0,
            offset: (2 + i) * state_page,
            bytes: state_page,
        });
    }
    push_completion(
        pool,
        RequestId(0),
        Completion::Upcall {
            question,
            migrate: false,
            arena: Some(0),
            demands: Vec::new(),
            held: Some(held),
        },
    );
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    sched.step();
    sched.control.take(hlse_core::serving::ControlInput::Resume);
    let _ = drain_requests(pool);
}

/// Helper: builds a P/D handoff continuation request (`lend: Some(...)`) carrying `lent_tokens`
/// lent prompt positions on a prompt of `lent_tokens + 64` tokens.
fn handoff_continuation_req(
    id: u64,
    lent_tokens: usize,
    lender_owner: u64,
) -> proto::request::Request {
    proto::request::Request::Generation(Box::new(proto::request::GenerationRequest {
        request_id: proto::request::RequestId(id),
        trace: 0,
        prompt_token_ids: vec![(id as u32) + 1; lent_tokens + 64],
        multimodal_inputs: proto::request::MultimodalInputs::default(),
        sampling: proto::request::SamplingParams::default(),
        max_und_tokens: 16,
        priority: 0,
        cache: proto::request::CachePolicy::default(),
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: Some(proto::request::Lend {
            endpoint: Some("tcp://remote-prefill:9000".to_owned()),
            session: 9,
            owner: lender_owner,
            tokens: lent_tokens as u32,
            root: None,
        }),
        extras: Default::default(),
    }))
}

/// Fix 3A regression (`#1349` Spike #2A #3 / `#1357` `S6` hybrid slab-class blindspot):
/// when `kv_rw` has `0` free `64.39 MiB` recurrent-state slab slots/cells while carved `128 KiB`
/// and `1.25 MiB` slab runs still hold `> 128 MiB` of logical free bytes, `submit_roomed_imports`
/// must NOT submit a doomed `Request::Import` (no `Shortage` round-trip) and must immediately
/// emit `Output::ExpandArena(kv_rw <- kv_ro)` based on per-size-class slab capacity.
#[test]
fn hybrid_import_detects_zero_large_class_slots_despite_small_class_free_bytes() {
    let HybridDualFixture {
        mut sched,
        mut pool,
        out_rx,
        small_page,
        kv_page,
        state_page,
        ..
    } = make_hybrid_dual_scheduler(4, 246);

    // Fill all 16 `64.39 MiB` slab cells of the 4-segment `kv_rw` (1 small + 1 KV + 14 state):
    // 0 free state slots and 0 uncarved cells, yet > 128 MiB of logical free bytes inside the two
    // small-class runs.
    populate_hybrid_rw_cells(
        &mut sched, &mut pool, 1, small_page, kv_page, state_page, 14,
    );
    let (held_bytes, cap_bytes) = sched.allocator.usage(0);
    assert!(
        cap_bytes.saturating_sub(held_bytes) > 2 * state_page,
        "precondition: logical free bytes ({}) must exceed single import bytes",
        cap_bytes.saturating_sub(held_bytes)
    );
    let _ = out_rx.try_iter().count();

    // Arrive one P/D handoff continuation needing 1 state page + 1 appended block (~65.8 MiB).
    sched.apply(Message::AddRequest(
        handoff_continuation_req(101, 64, 501),
        std::num::NonZeroU32::new(64).unwrap(),
        Vec::new(),
    ));
    let mut saw_import_rpc = false;
    for _ in 0..4 {
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                Request::Attach { .. } => {
                    push_completion(&mut pool, id, Completion::Attached { slot: 0 });
                }
                Request::Take { .. } => {
                    push_completion(&mut pool, id, Completion::Taken { blocks: Vec::new() });
                }
                Request::Import { follow: false, .. } => {
                    saw_import_rpc = true;
                }
                _ => {}
            }
        }
    }

    assert!(
        !saw_import_rpc,
        "import requiring 64.39 MiB state page must NOT be submitted when state class has 0 free slots"
    );
    assert!(
        sched
            .handoff
            .imports
            .values()
            .any(|p| p.transfer().is_some_and(|t| t.submitted_at.is_none())),
        "import must remain cleanly queued until RoToRw expands kv_rw"
    );
    assert!(
        out_rx.try_iter().any(|out| matches!(
            out,
            Output::ExpandArena {
                target: 0,
                donor: 1,
                units: 1,
                ..
            }
        )),
        "expected proactive RoToRw ExpandArena(0 <- 1) despite >128 MiB logical free bytes in small runs"
    );
}

/// Fix 3B-1 regression (`#1357` `S6` 14x sequential 1-segment `RoToRw` drips):
/// when 9 concurrent P/D handoff continuations are queued on a hybrid `kv_rw` with 0 free
/// `64.39 MiB` state slots, expansion deficit sizing must coalesce all 9 per-size-class state
/// cells (`9 * 64.39 MiB = 579.5 MiB -> 3 segments`) into ONE multi-segment `Output::ExpandArena`
/// flight rather than dripping 1 segment at a time.
#[test]
fn hybrid_coalesced_ro_to_rw_expands_full_multi_segment_working_set_in_one_flight() {
    let HybridDualFixture {
        mut sched,
        mut pool,
        out_rx,
        small_page,
        kv_page,
        state_page,
        ..
    } = make_hybrid_dual_scheduler(4, 246);

    // Fill all 16 slab cells of the 4-segment `kv_rw` (0 free state slots, 0 free cells).
    populate_hybrid_rw_cells(
        &mut sched, &mut pool, 1, small_page, kv_page, state_page, 14,
    );
    let _ = out_rx.try_iter().count();

    // Pause scheduling while arriving 9 continuations and settling their `Attach` + `Take` so all
    // 9 enter `ImportPhase::Handoff` (unsubmitted) together before expansion is requested,
    // mimicking a post-promote / P/D arrival wave.
    sched.apply(Message::RegionSessions(1, 2, 1));
    for i in 0..9u64 {
        sched.apply(Message::AddRequest(
            handoff_continuation_req(200 + i, 64, 600 + i),
            std::num::NonZeroU32::new(64).unwrap(),
            Vec::new(),
        ));
    }
    let mut next_slot = 0u32;
    for _ in 0..8 {
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                Request::Attach { .. } => {
                    let slot = next_slot;
                    next_slot += 1;
                    push_completion(&mut pool, id, Completion::Attached { slot });
                }
                Request::Take { .. } => {
                    push_completion(&mut pool, id, Completion::Taken { blocks: Vec::new() });
                }
                Request::Import { follow: false, .. } => {
                    panic!("no import should be submitted while state class has 0 free slots");
                }
                _ => {}
            }
        }
    }
    // Confirm all 9 handoffs are parked in `ImportPhase::Handoff` (unsubmitted). Lift
    // `SharedSession` (`ro_sessions: 2 -> 1`) first so settling the in-flight private-quota
    // expansion immediately coalesces all 9 queued handoffs into ONE single-session `RoToRw`
    // flight for 3 segments (`ceil(9 * 64.39 MiB / 256 MiB) == 3`), NOT 1-segment drips.
    let queued_handoffs = sched
        .handoff
        .imports
        .values()
        .filter(|p| {
            matches!(
                p.phase,
                crate::scheduler::handoff::ImportPhase::Handoff { .. }
            ) && p.transfer().is_some_and(|t| t.submitted_at.is_none())
        })
        .count();
    assert_eq!(queued_handoffs, 9, "all 9 handoffs must be queued on kv_rw");
    let inflight_flights: Vec<(u8, crate::scheduler::ExpandFlightId)> = out_rx
        .try_iter()
        .filter_map(|out| match out {
            Output::ExpandArena {
                target, flight_id, ..
            } => Some((target, flight_id)),
            _ => None,
        })
        .collect();
    sched.apply(Message::RegionSessions(1, 1, 2));
    for (target, flight_id) in inflight_flights {
        sched.apply(Message::CancelExpand {
            target,
            flight_id,
            free_units: None,
            donor_pinned: false,
        });
    }
    sched.refill();
    let expands: Vec<u32> = out_rx
        .try_iter()
        .filter_map(|out| match out {
            Output::ExpandArena {
                target: 0,
                donor: 1,
                units,
                ..
            } => Some(units),
            _ => None,
        })
        .collect();
    assert_eq!(
        expands,
        vec![3],
        "9 queued hybrid 64.39 MiB state handoffs must coalesce into ONE 3-segment RoToRw flight"
    );
}

/// Fix 3B-2 regression (`#1357` `W2_3p1d` `RwToRo` churn & immediate `RwToRo <-> RoToRw` bounce):
/// `dual_rw_reserve_bytes` and `writable_unmet` must retain per-size-class slab cells for active
/// pending handoff imports and waiting continuations on `kv_rw`, preventing `grow_immutable` from
/// stripping `kv_rw` below its live import working set.
#[test]
fn dual_rw_reserve_and_writable_unmet_retain_pending_imports_and_waiting_continuations() {
    let HybridDualFixture {
        mut sched,
        mut pool,
        seg,
        small_page,
        kv_page,
        state_page,
        ..
    } = make_hybrid_dual_scheduler(6, 244);

    // Idle baseline: 3 distinct writable classes -> 3 whole 256 MiB segments, `writable_unmet`
    // false so idle surplus yields freely to `kv_ro`.
    assert_eq!(sched.dual_rw_reserve_bytes(0), 3 * seg);
    assert!(!sched.writable_unmet(0, seg, 1));

    // Occupy 1 small cell + 1 KV cell + 14 state cells in the 6-segment `kv_rw` (`24` total
    // cells -> `8` free state cells remain, enough for 8 imports before shrinking).
    populate_hybrid_rw_cells(
        &mut sched, &mut pool, 1, small_page, kv_page, state_page, 14,
    );

    // Queue 8 unsubmitted handoff imports (`8 * 64.39 MiB` state pages) and 2 waiting
    // continuations in `requests.waiting` (`2 * 64.39 MiB` state pages) -> 10 state pages total:
    // `ceil(10 / 4) = 3` state segments + 1 small segment + 1 KV segment = `5 * seg`.
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    for i in 0..8u64 {
        sched.apply(Message::AddRequest(
            handoff_continuation_req(300 + i, 64, 700 + i),
            std::num::NonZeroU32::new(64).unwrap(),
            Vec::new(),
        ));
    }
    // Admit the first 8 into `ImportPhase::Handoff` (unsubmitted while paused after `Take`).
    sched.control.take(hlse_core::serving::ControlInput::Resume);
    // Use `RegionSessions(1, 2)` briefly so `submit_roomed_imports` doesn't race with mock pool.
    let mut next_slot = 0u32;
    for _ in 0..6 {
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                Request::Attach { .. } => {
                    let slot = next_slot;
                    next_slot += 1;
                    push_completion(&mut pool, id, Completion::Attached { slot });
                }
                Request::Take { .. } => {
                    push_completion(&mut pool, id, Completion::Taken { blocks: Vec::new() });
                }
                _ => {}
            }
        }
    }
    // Park 2 additional waiting continuations in `requests.waiting` by pausing before arrival.
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    for i in 0..2u64 {
        sched.apply(Message::AddRequest(
            handoff_continuation_req(320 + i, 64, 720 + i),
            std::num::NonZeroU32::new(64).unwrap(),
            Vec::new(),
        ));
    }
    assert_eq!(sched.requests.waiting.len(), 2);

    // Per-size-class reserve must cover all 10 state pages (`3` segments) + `1` small + `1` KV =
    // `5 * seg` (vs `3 * seg` idle), and `writable_unmet(0, seg, 1)` must refuse shrinking `kv_rw`
    // because 10 state pages exceed the 8 remaining state cells (`grow_immutable` -> `Evict`, no
    // premature `RwToRo`).
    assert_eq!(
        sched.dual_rw_reserve_bytes(0),
        5 * seg,
        "dual_rw_reserve_bytes must retain whole cells for pending imports + waiting continuations"
    );
    assert!(
        sched.writable_unmet(0, seg, 1),
        "writable_unmet must refuse RwToRo when giving 1 segment leaves pending imports short of state slots"
    );
    assert_eq!(
        sched.grow_immutable(1, seg, sched.dual_rw_reserve_bytes(0)),
        super::arenas::ImmutableGrowth::Evict,
        "grow_immutable must not strip kv_rw via RwToRo while pending imports need those state cells"
    );
}

/// Regression for `#1373` strict non-overlapping `RoToRw` / `RwToRo` hysteresis:
/// with 8 active writing hybrid decode requests holding live `64.39 MiB` recurrent-state pages
/// (so `upcoming_overwritten_checkpoint_places` demands 8 future state cells = 2 segments) while
/// `kv_rw` holds 4 free state cells (1 segment) and zero unplaced `Grow`/import demand:
/// - proactive `refill()` must emit ZERO `RoToRw` expansions (`D_expand` excludes hypothetical
///   simultaneous future checkpoints so `RoToRw` never inflates `kv_rw` into `RwToRo`'s threshold),
/// - `dual_rw_reserve_bytes` and `writable_unmet` must still retain full checkpoint headroom and
///   refuse `RwToRo` (`D_expand ⊂ D_retain`), proving a strict zero-oscillation deadband.
#[test]
fn hybrid_ro_to_rw_and_rw_to_ro_satisfy_strict_non_overlapping_hysteresis() {
    let HybridDualFixture {
        mut sched,
        mut pool,
        out_rx,
        stamped,
        seg,
        small_page,
        kv_page,
        state_page,
    } = make_hybrid_dual_scheduler(6, 244);
    sched.policy.budget.prefix_caching = true;

    // Admit 8 writing decode requests (16 prompt tokens each -> all 8 fit in one 256-token prefill
    // batch and within 6 segments' 24 state cells during `write = true` admission), settle their
    // `Attach` + initial `Grow` so every request holds its live overwritten stray `(class=1,
    // pos=0)` with zero in-flight `Grow`s.
    let mut next_slot = 0u32;
    for i in 0..8u64 {
        let mut req = gen_req(400 + i, 16, false);
        if let proto::request::Request::Generation(ref mut body) = req {
            body.cache.write = true;
        }
        sched.apply(Message::AddRequest(
            req,
            std::num::NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
    }
    let count_live_writers = |sched: &Scheduler| {
        (0..8u64)
            .filter(|&i| {
                sched
                    .requests
                    .get(&proto::request::RequestId(400 + i))
                    .is_some_and(|e| e.binding.writes && e.binding.strays.contains(&(1, 0)))
            })
            .count()
    };
    for _ in 0..100 {
        sched.step();
        flush_stamped(&mut sched, &stamped);
        let reqs = drain_requests(&mut pool);
        let empty = reqs.is_empty();
        for (id, req) in reqs {
            match req {
                Request::Attach { .. } => {
                    let slot = next_slot;
                    next_slot += 1;
                    push_completion(&mut pool, id, Completion::Attached { slot });
                }
                Request::Grow { items, .. } => {
                    for (owner, reaches) in items {
                        let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                        let mut blocks = Vec::new();
                        for &(class, reach) in &reaches {
                            if class == 1 {
                                for pos in 0..=reach {
                                    blocks.push((
                                        1,
                                        pos,
                                        vec![Page {
                                            arena: 0,
                                            offset: 0,
                                            bytes: state_page,
                                        }],
                                    ));
                                }
                            } else {
                                for pos in 0..reach {
                                    blocks.push((
                                        0,
                                        pos,
                                        vec![
                                            Page {
                                                arena: 0,
                                                offset: 0,
                                                bytes: small_page,
                                            },
                                            Page {
                                                arena: 0,
                                                offset: state_page,
                                                bytes: kv_page,
                                            },
                                        ],
                                    ));
                                }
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
        if count_live_writers(&sched) == 8 && sched.control.growing_is_empty() {
            break;
        }
        if empty {
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    assert_eq!(
        count_live_writers(&sched),
        8,
        "all 8 hybrid decode requests must hold their live overwritten state page"
    );
    // Populate `kv_rw` (6 segments = 24 cells) with 1 small + 1 KV + 18 state cells (20 occupied,
    // 4 free state cells = 1 segment free, strictly below the 8 upcoming checkpoints = 2 segments).
    populate_hybrid_rw_cells(
        &mut sched, &mut pool, 1, small_page, kv_page, state_page, 18,
    );
    let _ = out_rx.try_iter().count();

    assert_eq!(
        sched
            .upcoming_overwritten_checkpoint_places(0)
            .get(&(0, state_page, 64)),
        8,
        "8 active writing decode requests must report 8 upcoming overwritten checkpoints"
    );
    assert!(
        sched.dual_rw_active_demand(0).is_empty(),
        "with zero unplaced Grow/import demand, dual_rw_active_demand must stay empty"
    );

    // 1. Proactive `refill()` must NOT emit `RoToRw` despite 4 free cells < 8 upcoming checkpoints.
    sched.refill();
    assert!(
        out_rx.try_iter().all(|out| !matches!(
            out,
            Output::ExpandArena {
                target: 0,
                donor: 1,
                ..
            }
        )),
        "proactive refill must not fire RoToRw for hypothetical simultaneous future checkpoints"
    );

    // 2. Simultaneously, `RwToRo` retention (`dual_rw_reserve_bytes` + `writable_unmet`) MUST still
    //    protect all 8 upcoming checkpoints (`ceil(8 / 4) = 2` state segments + 1 small + 1 KV =
    //    `4 * seg`) and refuse shrinking `kv_rw` into `kv_ro`.
    assert_eq!(
        sched.dual_rw_reserve_bytes(0),
        4 * seg,
        "dual_rw_reserve_bytes must keep full 8-checkpoint retention across RwToRo"
    );
    assert!(
        sched.writable_unmet(0, seg, 1),
        "writable_unmet must refuse RwToRo while 8 upcoming checkpoints exceed post-shrink cells"
    );
    assert_eq!(
        sched.grow_immutable(1, seg, sched.dual_rw_reserve_bytes(0)),
        super::arenas::ImmutableGrowth::Evict,
        "grow_immutable must refuse RwToRo inside the non-overlapping hysteresis deadband"
    );
}

/// Regression for `#1412` (`S6` coalesced `RoToRw` sizing without hysteresis violation):
/// with 8 active writing hybrid decode requests (8 upcoming `64.39 MiB` checkpoints = 2 segments)
/// and `kv_rw` full (0 free state cells):
/// - with zero unplaced demand, proactive `refill()` still emits ZERO `RoToRw` (deadband intact),
/// - once a concrete 1-page shortage fires (`expand_dual_mutable_for_shortage`), `RoToRw` coalesces
///   the triggered flight to the full retained working-set deficit (`2` segments instead of serial
///   `1`-segment trickles), and
/// - after `kv_rw` grows `6 -> 8` segments, `grow_immutable` still refuses `RwToRo` (strictly
///   below `rw_keep < rw_high`, zero oscillation).
#[test]
fn hybrid_triggered_ro_to_rw_coalesces_retained_working_set_without_crossing_rw_to_ro() {
    let HybridDualFixture {
        mut sched,
        mut pool,
        out_rx,
        stamped,
        seg,
        small_page,
        kv_page,
        state_page,
    } = make_hybrid_dual_scheduler(6, 244);
    sched.policy.budget.prefix_caching = true;

    let mut next_slot = 0u32;
    for i in 0..8u64 {
        let mut req = gen_req(500 + i, 16, false);
        if let proto::request::Request::Generation(ref mut body) = req {
            body.cache.write = true;
        }
        sched.apply(Message::AddRequest(
            req,
            std::num::NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
    }
    let count_live_writers = |sched: &Scheduler| {
        (0..8u64)
            .filter(|&i| {
                sched
                    .requests
                    .get(&proto::request::RequestId(500 + i))
                    .is_some_and(|e| e.binding.writes && e.binding.strays.contains(&(1, 0)))
            })
            .count()
    };
    for _ in 0..100 {
        sched.step();
        flush_stamped(&mut sched, &stamped);
        let reqs = drain_requests(&mut pool);
        let empty = reqs.is_empty();
        for (id, req) in reqs {
            match req {
                Request::Attach { .. } => {
                    let slot = next_slot;
                    next_slot += 1;
                    push_completion(&mut pool, id, Completion::Attached { slot });
                }
                Request::Grow { items, .. } => {
                    for (owner, reaches) in items {
                        let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                        let mut blocks = Vec::new();
                        for &(class, reach) in &reaches {
                            if class == 1 {
                                for pos in 0..=reach {
                                    blocks.push((
                                        1,
                                        pos,
                                        vec![Page {
                                            arena: 0,
                                            offset: 0,
                                            bytes: state_page,
                                        }],
                                    ));
                                }
                            } else {
                                for pos in 0..reach {
                                    blocks.push((
                                        0,
                                        pos,
                                        vec![
                                            Page {
                                                arena: 0,
                                                offset: 0,
                                                bytes: small_page,
                                            },
                                            Page {
                                                arena: 0,
                                                offset: state_page,
                                                bytes: kv_page,
                                            },
                                        ],
                                    ));
                                }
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
        if count_live_writers(&sched) == 8 && sched.control.growing_is_empty() {
            break;
        }
        if empty {
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    assert_eq!(count_live_writers(&sched), 8);

    // Fill all 24 cells of `kv_rw` (6 segments = 1 small + 1 KV + 22 state cells -> 0 free state
    // slots).
    populate_hybrid_rw_cells(
        &mut sched, &mut pool, 1, small_page, kv_page, state_page, 22,
    );
    let _ = out_rx.try_iter().count();

    // 1. With zero unplaced demand, proactive `refill()` still emits ZERO `RoToRw`.
    assert!(sched.dual_rw_active_demand(0).is_empty());
    sched.refill();
    assert!(
        out_rx.try_iter().all(|out| !matches!(
            out,
            Output::ExpandArena {
                target: 0,
                donor: 1,
                ..
            }
        )),
        "proactive refill must remain silent when dual_rw_active_demand is empty"
    );

    // 2. Once a concrete 1-page shortage fires on `kv_rw`, `expand_dual_mutable_for_shortage` must
    //    coalesce the flight to the full retained working-set deficit (`2` segments for all 8
    //    upcoming checkpoints, rather than a `1`-segment trickle).
    let mut one_state_page = super::serving::Places::default();
    one_state_page.add((0, state_page, 64), 1);
    sched
        .expand_dual_mutable_for_shortage(0, &one_state_page)
        .unwrap();
    let expand_units = out_rx
        .try_iter()
        .find_map(|out| match out {
            Output::ExpandArena {
                target: 0,
                donor: 1,
                units,
                ..
            } => Some(units),
            _ => None,
        })
        .expect("concrete 1-page shortage on full kv_rw must emit RoToRw ExpandArena");
    assert_eq!(
        expand_units, 2,
        "triggered RoToRw must coalesce the full 8-checkpoint working-set deficit (2 segments)"
    );

    // 3. Apply the 2-segment shift (`ro: 244 -> 242`, `rw: 6 -> 8`) and verify `RwToRo` still
    //    refuses to reclaim `kv_rw` (strictly below `rw_keep < rw_high`).
    let (tx_ro, rx_ro) = crossbeam_channel::bounded(1);
    sched.apply(Message::Resize(1, 242, tx_ro));
    let (tx_rw, rx_rw) = crossbeam_channel::bounded(1);
    sched.apply(Message::Resize(0, 8, tx_rw));
    sched.step();
    for (id, req) in drain_requests(&mut pool) {
        match req {
            Request::SetTarget { arena, bytes } => {
                push_completion(&mut pool, id, Completion::Resized { bytes });
                let _ = arena;
            }
            Request::Lease { .. } => push_completion(&mut pool, id, Completion::Done),
            _ => {}
        }
    }
    sched.step();
    assert_eq!(rx_ro.try_recv().ok(), Some(242));
    assert_eq!(rx_rw.try_recv().ok(), Some(8));
    assert_eq!(
        sched.grow_immutable(1, seg, sched.dual_rw_reserve_bytes(0)),
        super::arenas::ImmutableGrowth::Evict,
        "coalesced RoToRw must stay strictly below RwToRo threshold with zero bounce"
    );
}

/// Regression for the 45 Hz `ExpandArena(ro, rw) -> dual_layout -> CancelExpand(donor_pinned)`
/// steady-state spin under `write_protection = "always"`:
/// - Case 1 (multi-segment `kv_rw` with occupied tail): freeing a below-tail page in `kv_rw` MUST
///   NOT clear `donor_pinned(rw)`, while freeing the last page in `kv_rw`'s tail segment
///   (`reach(rw) <= rw_bytes - rw_seg_bytes`) MUST deterministically clear `donor_pinned(rw)` and
///   re-allow `ExpandArena(ro, rw)`.
/// - Case 2 (`T0..T2` race): if `Message::InspectTail` (`T0`) observes tail occupancy past the
///   bound on `kv_rw`, and `handle_freed` (`T1`) frees the tail segment before `CancelExpand {
///   donor_pinned: true }` (`T2`) arrives, `cancel_expand` MUST clear the stale cancellation.
/// - Case 3 (`1`-segment floor `rw_bytes == rw_seg_bytes`): freeing pages inside segment 0 MUST
///   NOT clear `donor_pinned(rw)`.
#[test]
fn rw_donor_pinned_ignores_below_tail_and_floor_frees_then_wakes_on_tail_clear_and_t0_t2_race() {
    let HybridDualFixture {
        mut sched,
        mut pool,
        out_rx,
        seg,
        kv_page,
        ..
    } = make_hybrid_dual_scheduler(6, 244);

    let place_rw_pages =
        |sched: &mut Scheduler, pool: &mut QueuePair, question: u64, pages: Vec<Page>| {
            push_completion(
                pool,
                RequestId(0),
                Completion::Upcall {
                    question,
                    migrate: false,
                    arena: Some(0),
                    demands: Vec::new(),
                    held: Some(pages),
                },
            );
            sched.control.take(hlse_core::serving::ControlInput::Pause);
            sched.step();
            sched.control.take(hlse_core::serving::ControlInput::Resume);
            let _ = drain_requests(pool);
        };

    // Case 1: place one page in segment 0 (`offset = 0`) and one page in tail segment 5
    // (`offset = 5 * seg`) so `kv_rw` (`arena = 0`) spans 6 segments with an occupied tail.
    let low_page = Page {
        arena: 0,
        offset: 0,
        bytes: kv_page,
    };
    let tail_page = Page {
        arena: 0,
        offset: 5 * seg,
        bytes: kv_page,
    };
    place_rw_pages(&mut sched, &mut pool, 1, vec![low_page, tail_page]);
    assert_eq!(sched.allocator.bytes(0), 6 * seg);
    assert!(sched.allocator.reach(0).0 > 5 * seg);

    pin_writable_donor(&mut sched, &out_rx);
    assert!(
        sched.arenas.expand.donor_pinned(0),
        "CancelExpand(donor_pinned=true) must latch donor_pinned(rw)"
    );

    // Freeing the low-offset page leaves `reach(0) > 5 * seg` (tail still occupied): must NOT
    // clear `donor_pinned(0)` or emit another `ExpandArena(1, 0)`.
    while out_rx.try_recv().is_ok() {}
    sched.handle_freed(&[low_page]);
    assert!(
        sched.arenas.expand.donor_pinned(0),
        "below-tail free in kv_rw must not clear donor_pinned while tail segment stays occupied"
    );
    assert!(
        !out_rx
            .try_iter()
            .any(|out| matches!(out, Output::ExpandArena { target: 1, .. })),
        "below-tail free must not emit a spurious RwToRo ExpandArena"
    );

    // Freeing the tail page drops `reach(0)` to `0 <= 5 * seg`: must deterministically clear
    // `donor_pinned(0)` and re-enable `ExpandArena(1, 0)`.
    sched.handle_freed(&[tail_page]);
    assert!(
        !sched.arenas.expand.donor_pinned(0),
        "clearing the tail physical segment of kv_rw must clear donor_pinned(rw)"
    );

    // Case 2: `T0..T2` race between `Message::InspectTail` and `CancelExpand(donor_pinned=true)`.
    place_rw_pages(&mut sched, &mut pool, 2, vec![tail_page]);
    while out_rx.try_recv().is_ok() {}
    assert!(sched.expand_arena(1, seg));
    let flight_t0 = out_rx
        .try_iter()
        .find_map(|out| match out {
            Output::ExpandArena {
                target: 1,
                donor: 0,
                flight_id,
                ..
            } => Some(flight_id),
            _ => None,
        })
        .expect("RwToRo ExpandArena flight emitted");

    // T0: `InspectTail` observes `reach > 5` and latches `compact_held[0]`.
    let (inspect_tx, inspect_rx) = crossbeam_channel::bounded(1);
    sched.apply(Message::InspectTail(0, 5, inspect_tx));
    sched.step();
    let tail_state = inspect_rx.try_recv().expect("InspectTail replied");
    assert!(tail_state.reach > 5);

    // T1: tail page is freed before `CancelExpand` arrives from the operations thread.
    sched.handle_freed(&[tail_page]);

    // T2: stale `CancelExpand(donor_pinned=true)` arrives -> must NOT latch `donor_pinned(0)`.
    sched.apply(Message::CancelExpand {
        target: 1,
        flight_id: flight_t0,
        free_units: None,
        donor_pinned: true,
    });
    sched.step();
    assert!(
        !sched.arenas.expand.donor_pinned(0),
        "tail-clearing free between InspectTail (T0) and CancelExpand (T2) must not latch donor_pinned"
    );

    // Case 3: `1`-segment floor (`rw_bytes == rw_seg_bytes`) must never clear `donor_pinned(0)`
    // on `handle_freed`.
    let HybridDualFixture {
        mut sched,
        mut pool,
        out_rx,
        seg,
        kv_page,
        ..
    } = make_hybrid_dual_scheduler(6, 244);
    pin_writable_donor(&mut sched, &out_rx);
    assert!(sched.arenas.expand.donor_pinned(0));
    sched
        .allocator
        .resized(0, seg)
        .expect("resize kv_rw allocator to 1-segment floor");
    assert_eq!(sched.allocator.bytes(0), seg);
    let floor_page = Page {
        arena: 0,
        offset: 0,
        bytes: kv_page,
    };
    place_rw_pages(&mut sched, &mut pool, 3, vec![floor_page]);
    sched.handle_freed(&[floor_page]);
    assert!(
        sched.arenas.expand.donor_pinned(0),
        "freeing a page at the 1-segment kv_rw floor must not clear donor_pinned(rw)"
    );

    // Case 4: multi-segment `kv_rw` whose tail segment is ALREADY empty when
    // `CancelExpand(donor_pinned=true)` latches (e.g. `ro + rw + free < max_dual`, donor fence,
    // or quota refusal). Freeing a low-offset page in segment 0 MUST NOT clear `donor_pinned(0)`
    // or emit a spurious `ExpandArena(1, 0)` (edge-triggered, never level-triggered).
    let HybridDualFixture {
        mut sched,
        mut pool,
        out_rx,
        seg,
        kv_page,
        ..
    } = make_hybrid_dual_scheduler(6, 244);
    let low_only = Page {
        arena: 0,
        offset: 0,
        bytes: kv_page,
    };
    place_rw_pages(&mut sched, &mut pool, 4, vec![low_only]);
    assert!(
        sched.allocator.reach(0).0 <= 5 * seg,
        "tail segment 5 is already empty before pinning donor"
    );
    pin_writable_donor(&mut sched, &out_rx);
    assert!(sched.arenas.expand.donor_pinned(0));
    while out_rx.try_recv().is_ok() {}
    sched.handle_freed(&[low_only]);
    assert!(
        sched.arenas.expand.donor_pinned(0),
        "low-offset free in kv_rw when tail segment was already empty must not clear donor_pinned(rw)"
    );
    assert!(
        !out_rx
            .try_iter()
            .any(|out| matches!(out, Output::ExpandArena { target: 1, .. })),
        "low-offset free on empty-tail pinned kv_rw must not emit a spurious RwToRo ExpandArena"
    );
}

/// Regression for `#2442` (`node0` dual-arena `kv_rw` parked-publish stranding):
/// 1. Overlapping failed publish `Completion::Upcall`s (`kv_rw -> kv_ro`) while an earlier
///    `kv_ro` eviction is still returning (`blocks.reserve.returning`) must accumulate their
///    exact deduplicated union in `parked_publishes` and emit evictions for the second batch
///    instead of cancelling via `wanted.beyond(&returning)`.
/// 2. Repeated retry `Upcall`s for the same source page must be idempotent (zero double-counting
///    and zero duplicate eviction).
/// 3. A cancelled `RwToRo` expansion (`CancelExpand { target: ro, donor_pinned: true }`) that
///    had deferred eviction while `grow_immutable` returned `Expanding` must immediately drain
///    `parked_publishes` via `kv_ro` LRU eviction.
/// 4. Freeing or placing a parked source page clears it from `parked_publishes`.
#[test]
fn parked_dual_publishes_accumulate_across_overlapping_upcalls_deduplicate_retries_and_drain_after_cancel_expand()
 {
    // Part 1 & 2: 2-segment dual pool (`rw = 1` unit, `ro = 1` unit, `free = 0`), `kv_ro` full of
    // unheld published blocks so `RwToRo` is refused (`InsufficientRwHeadroom`) and
    // `relieve_immutable_publish` recycles cold `kv_ro` blocks directly.
    let (mut sched, mut pool, _outputs) = make_dual_scheduler(1, 1);
    let cold_1 = Key([0xa1; 32]);
    let cold_2 = Key([0xa2; 32]);
    let cold_3 = Key([0xa3; 32]);
    finish_initial_listing(
        &mut sched,
        &mut pool,
        vec![
            (cold_1, 0, 16, 1, 1, 0),
            (cold_2, 0, 16, 1, 1, 0),
            (cold_3, 0, 16, 1, 1, 0),
        ],
    );
    let _ = drain_requests(&mut pool);

    // Fill `kv_ro` (`arena = 1`, 1 unit = `PAGE`) completely so publish `Allocate(1)` fails.
    push_completion(
        &mut pool,
        RequestId(0),
        Completion::Upcall {
            question: 1,
            migrate: false,
            arena: Some(1),
            demands: Vec::new(),
            held: Some(vec![Page {
                arena: 1,
                offset: 0,
                bytes: PAGE,
            }]),
        },
    );
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    sched.step();
    sched.control.take(hlse_core::serving::ControlInput::Resume);
    let _ = drain_requests(&mut pool);

    let make_publish_demand = |src_offset: u64| runtime::Demand {
        owner: OwnerId(90),
        context: 0,
        position: 0,
        arena: 1,
        bytes: PAGE,
        align: 64,
        optional: false,
        copy_of: Some(runtime::Location::Page(Page {
            arena: 0,
            offset: src_offset,
            bytes: PAGE,
        })),
    };
    let count_evicts = |reqs: &[(RequestId, Request)]| -> usize {
        reqs.iter()
            .filter_map(|(_, req)| match req {
                Request::Evict { keys } => Some(keys.len()),
                _ => None,
            })
            .sum()
    };

    // Batch 1 fails `Allocate(ro)` for source page `(0, 0)` -> emits 1 `Request::Evict` (now in
    // `blocks.reserve.returning == 1`).
    push_completion(
        &mut pool,
        RequestId(0),
        Completion::Upcall {
            question: 2,
            migrate: false,
            arena: Some(1),
            demands: vec![make_publish_demand(0)],
            held: None,
        },
    );
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    sched.step();
    sched.control.take(hlse_core::serving::ControlInput::Resume);
    let reqs1 = drain_requests(&mut pool);
    assert_eq!(
        count_evicts(&reqs1),
        1,
        "first failed publish upcall must evict 1 cold block from kv_ro: {reqs1:?}"
    );
    assert_eq!(
        sched.arenas.parked_publishes.places_for_ro(1).total_pages(),
        1
    );

    // Overlapping Batch 2 fails `Allocate(ro)` for DISTINCT source page `(0, PAGE)` while Batch 1's
    // eviction is STILL returning (`returning == 1`): cumulative parked backlog is now 2, so
    // `2.beyond(1) == 1` must emit a second `Request::Evict` immediately rather than stranding
    // Batch 2 in `kv_rw`.
    push_completion(
        &mut pool,
        RequestId(0),
        Completion::Upcall {
            question: 3,
            migrate: false,
            arena: Some(1),
            demands: vec![make_publish_demand(PAGE)],
            held: None,
        },
    );
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    sched.step();
    sched.control.take(hlse_core::serving::ControlInput::Resume);
    let reqs2 = drain_requests(&mut pool);
    assert_eq!(
        count_evicts(&reqs2),
        1,
        "overlapping second publish upcall must emit its own eviction while batch 1 is returning: {reqs2:?}"
    );
    assert_eq!(
        sched.arenas.parked_publishes.places_for_ro(1).total_pages(),
        2
    );

    // Retrying the SAME source page `(0, 0)` must be idempotent (still 2 parked, 0 extra evicts).
    push_completion(
        &mut pool,
        RequestId(0),
        Completion::Upcall {
            question: 4,
            migrate: false,
            arena: Some(1),
            demands: vec![make_publish_demand(0)],
            held: None,
        },
    );
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    sched.step();
    sched.control.take(hlse_core::serving::ControlInput::Resume);
    let reqs3 = drain_requests(&mut pool);
    assert_eq!(
        count_evicts(&reqs3),
        0,
        "duplicate retry upcall for the same parked source page must not double-evict: {reqs3:?}"
    );

    // Freeing source page `(0, 0)` clears it from `parked_publishes` (`2 -> 1`).
    sched.handle_freed(&[Page {
        arena: 0,
        offset: 0,
        bytes: PAGE,
    }]);
    assert_eq!(
        sched.arenas.parked_publishes.places_for_ro(1).total_pages(),
        1
    );

    // Part 3: When `rw` has surplus (`rw = 6, ro = 1`), the first failed publish upcall launches
    // `ExpandArena(target: 1, donor: 0)` (`ImmutableGrowth::Expanding`, 0 evictions). When that
    // `RwToRo` flight cancels (`CancelExpand { target: 1, donor_pinned: true }`), `cancel_expand`
    // must immediately drain `parked_publishes(1)` via `Request::Evict` on `kv_ro`.
    let (mut sched2, mut pool2, outputs2) = make_dual_scheduler(6, 1);
    finish_initial_listing(
        &mut sched2,
        &mut pool2,
        vec![(Key([0xb1; 32]), 0, 16, 1, 1, 0)],
    );
    let _ = drain_requests(&mut pool2);
    while outputs2.try_recv().is_ok() {}

    push_completion(
        &mut pool2,
        RequestId(0),
        Completion::Upcall {
            question: 10,
            migrate: false,
            arena: Some(1),
            demands: Vec::new(),
            held: Some(vec![Page {
                arena: 1,
                offset: 0,
                bytes: PAGE,
            }]),
        },
    );
    sched2.control.take(hlse_core::serving::ControlInput::Pause);
    sched2.step();
    sched2
        .control
        .take(hlse_core::serving::ControlInput::Resume);
    let _ = drain_requests(&mut pool2);

    push_completion(
        &mut pool2,
        RequestId(0),
        Completion::Upcall {
            question: 11,
            migrate: false,
            arena: Some(1),
            demands: vec![make_publish_demand(0)],
            held: None,
        },
    );
    sched2.control.take(hlse_core::serving::ControlInput::Pause);
    sched2.step();
    sched2
        .control
        .take(hlse_core::serving::ControlInput::Resume);
    let reqs_pre = drain_requests(&mut pool2);
    assert_eq!(
        count_evicts(&reqs_pre),
        0,
        "in-flight RwToRo expansion defers kv_ro eviction while expanding"
    );
    let flight_id = outputs2
        .try_iter()
        .find_map(|out| match out {
            Output::ExpandArena {
                target: 1,
                donor: 0,
                flight_id,
                ..
            } => Some(flight_id),
            _ => None,
        })
        .expect("surplus kv_rw must launch RwToRo ExpandArena");

    sched2.apply(Message::CancelExpand {
        target: 1,
        flight_id,
        free_units: None,
        donor_pinned: true,
    });
    sched2.control.take(hlse_core::serving::ControlInput::Pause);
    sched2.step();
    sched2
        .control
        .take(hlse_core::serving::ControlInput::Resume);
    let reqs_post = drain_requests(&mut pool2);
    assert_eq!(
        count_evicts(&reqs_post),
        1,
        "cancelling RwToRo with parked publishes must immediately evict cold kv_ro block: {reqs_post:?}"
    );
}

/// Regression for `#2442`: in a multi-size-class dual-arena pair where `ro_size % cell_size`
/// leaves an unusable tail remainder `>= min_block_bytes` (so `ro_size - ro_held >= min_block_bytes`
/// even when `kv_ro` has 0 placeable slots for a block class), `dual_mutable_holds_unheld_cache`
/// must detect slot-level fullness via `room_readonly_places` instead of returning `false`.
#[test]
fn dual_mutable_holds_unheld_cache_detects_slot_full_ro_with_slab_remainder() {
    let HybridDualFixture {
        mut sched,
        mut pool,
        kv_page,
        state_page,
        ..
    } = make_hybrid_dual_scheduler(1, 1);

    // Seed one unheld named block on class 0 (`kv_page`) in `kv_ro` (`arena = 1`).
    finish_initial_listing(
        &mut sched,
        &mut pool,
        vec![(Key([0xc1; 32]), 0, 16, 1, 1, 0)],
    );
    let _ = drain_requests(&mut pool);

    // Fill every usable cell of the 1-segment (`256 MiB`) `kv_ro` arena with 4 `state_page`
    // (`64,389,120 B`) pages: `4 * 64,389,120 = 257,556,480 B`, leaving `10,878,976 B` (~10.4 MiB)
    // of unusable byte remainder (`>> kv_page = 1,310,720 B`), while `room_readonly_places`
    // reports 0 placeable slots for `kv_page`.
    let held_ro: Vec<Page> = (0..4u64)
        .map(|i| Page {
            arena: 1,
            offset: i * state_page,
            bytes: state_page,
        })
        .collect();
    push_completion(
        &mut pool,
        RequestId(0),
        Completion::Upcall {
            question: 1,
            migrate: false,
            arena: Some(1),
            demands: Vec::new(),
            held: Some(held_ro),
        },
    );
    sched.control.take(hlse_core::serving::ControlInput::Pause);
    sched.step();
    sched.control.take(hlse_core::serving::ControlInput::Resume);
    let _ = drain_requests(&mut pool);

    let (ro_held, ro_size) = sched.allocator.usage(1);
    assert!(
        ro_size.saturating_sub(ro_held) >= kv_page,
        "precondition: unusable slab remainder ({}) must exceed kv_page ({kv_page})",
        ro_size.saturating_sub(ro_held)
    );
    assert!(
        sched
            .dual_mutable_holds_unheld_cache(0, 0, 1)
            .expect("dual_mutable_holds_unheld_cache query"),
        "slot-full kv_ro with unusable slab remainder must report true when ro sits at 1-segment floor"
    );
}

/// Regression for `#2512`/`#2519`: repeated shrinking `SetTarget` completions while one
/// `Request::List` is already in flight on `Lane::Cold` must coalesce into at most one held
/// trailing `Listing::Shrunk` in `held(OrderLane::Cold)` instead of queuing an unbounded backlog
/// of full-catalogue scans, while never coalescing into a non-`Shrunk` trailing `Listing::Catalogue`.
#[test]
fn relist_shrunk_coalesces_unposted_cold_lists_while_one_is_in_flight() {
    use storage::queue::Lane;

    let drain_requests_on = |pool: &mut QueuePair, lane: Lane| -> Vec<(RequestId, Request)> {
        let mut out = Vec::new();
        let mut record = Vec::new();
        while pool.next_request_on(lane, &mut record).unwrap() {
            out.push(Request::decode(&record).unwrap());
        }
        out
    };
    let push_completion_on = |pool: &mut QueuePair, lane: Lane, id: RequestId, comp: Completion| {
        let mut record = Vec::new();
        comp.encode(id, &mut record);
        assert!(pool.complete_on(lane, &record).unwrap());
    };

    let HybridDualFixture {
        mut sched,
        mut pool,
        ..
    } = make_hybrid_dual_scheduler(1, 2);

    // Seed one published cached block so `has_cached_evictables()` is true and a shrinking listing
    // has observable reconciliation work to perform.
    let key = Key([0xd1; 32]);
    finish_initial_listing(&mut sched, &mut pool, vec![(key, 0, 16, 1, 1, 0)]);
    let _ = drain_requests_on(&mut pool, Lane::Hot);
    let _ = drain_requests_on(&mut pool, Lane::Cold);
    assert!(sched.has_cached_evictables());

    // 1. First `relist_shrunk()` posts onto `Lane::Cold` and claims the entire cold ring (`owed ==
    //    ring`), leaving it in flight on `ColdSub`.
    sched.relist_shrunk();
    sched.step();
    let cold1 = drain_requests_on(&mut pool, Lane::Cold);
    assert_eq!(
        cold1.len(),
        1,
        "first relist_shrunk must post one Request::List on Lane::Cold: {cold1:?}"
    );
    let (list1_id, list1_req) = &cold1[0];
    assert!(matches!(list1_req, Request::List));
    assert!(!sched.pair.has_held_cold_list());

    // 2. Ten subsequent `relist_shrunk()` calls while `list1` is still in flight must enqueue only
    //    ONE additional held `Listing::Shrunk` (total 2 entries: 1 in-flight + 1 held).
    for _ in 0..10 {
        sched.relist_shrunk();
    }
    sched.step();
    assert!(
        drain_requests_on(&mut pool, Lane::Cold).is_empty(),
        "second Request::List must stay buffered in held(OrderLane::Cold) while first is in flight"
    );
    assert!(sched.pair.has_held_cold_list());
    assert_eq!(
        sched.tier.listing.len(),
        2,
        "coalesced relist_shrunk must bound queue to 1 in-flight + 1 held"
    );

    // 3. Completing `list1` posts the single coalesced `list2`; completing `list2` with an empty
    //    catalogue forgets `key` and leaves zero further cold listings.
    push_completion_on(
        &mut pool,
        Lane::Cold,
        *list1_id,
        Completion::Listing {
            keys: vec![(key, 0, 16, 1, 1, 0)],
        },
    );
    sched.step();
    let cold2 = drain_requests_on(&mut pool, Lane::Cold);
    assert_eq!(
        cold2.len(),
        1,
        "completing in-flight List must post exactly one coalesced List: {cold2:?}"
    );
    let (list2_id, list2_req) = &cold2[0];
    assert!(matches!(list2_req, Request::List));
    assert!(!sched.pair.has_held_cold_list());
    assert!(sched.has_cached_evictables());

    // 4. An intervening `list_catalogue(false)` (non-forgetting cold listing) must NOT swallow a
    //    subsequent `relist_shrunk()`, because `Listing::Catalogue { forget: false }` does not
    //    forget unlisted shrunk blocks.
    sched.list_catalogue(false);
    sched.relist_shrunk();
    sched.relist_shrunk();
    assert_eq!(
        sched.tier.listing.len(),
        3,
        "in-flight Shrunk + held Catalogue(forget=false) + 1 coalesced held Shrunk"
    );

    // Drain all remaining cold listings and confirm `key` is forgotten cleanly.
    push_completion_on(
        &mut pool,
        Lane::Cold,
        *list2_id,
        Completion::Listing { keys: Vec::new() },
    );
    sched.step();
    assert!(
        !sched.has_cached_evictables(),
        "coalesced Listing::Shrunk must forget unlisted shrunk blocks"
    );
    for _ in 0..2 {
        let cold_next = drain_requests_on(&mut pool, Lane::Cold);
        assert_eq!(cold_next.len(), 1);
        push_completion_on(
            &mut pool,
            Lane::Cold,
            cold_next[0].0,
            Completion::Listing { keys: Vec::new() },
        );
        sched.step();
    }
    assert!(drain_requests_on(&mut pool, Lane::Cold).is_empty());
    assert!(sched.tier.listing.is_empty());
}
