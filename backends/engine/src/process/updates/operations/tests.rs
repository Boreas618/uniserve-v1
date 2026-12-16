//! The parts of a serving engine that the jobs act on, over a Storage Server in the test's
//! process and workers that hold no device: one scheduler on its thread, over a session whose
//! region of the KV planes is made of four segments, with the engine's worker of its one worker
//! group, whose rank serves generation 1 of no kernel, and a weight binding of no rank; and the
//! same parts of an engine of a later epoch of the same layout beside it ([`Node::successor`]).
//!
//! The tests read what the jobs leave: the scheduler's replies and statistics, the generation
//! each worker serves, and the segment table the Storage Server holds.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::bail;
use crossbeam_channel::{Receiver, Sender};
use proto::config::{SchedulerConfig, WorkerGroupConfig};
use proto::report::SchedulerStats;
use proto::request::GenerationLimits;
use service::lock;
use storage::runtime::{self, Class, Medium, Open, Opened, Region, Segments};

use super::at_boundary;
use crate::executor::WorkerExecutor;
use crate::executor::tests::{GROUP, node};
use crate::process::topology::binding::{Target, WeightBinding};
use crate::scheduler::tests::capacity;
use crate::scheduler::{Message, Output, Scheduler};
use crate::storage::client::StorageClient;
use testkit::LONG;
use testkit::serving::{DEPLOYMENT, StorageServer};

/// The units of the region of the KV planes, the first of them reserved, in four segments.
pub(in crate::process) const KV_UNITS: u32 = 64;
pub(in crate::process) const SEGMENT_UNITS: u32 = 16;

/// The bytes of one unit of the KV planes on one rank.
pub(in crate::process) const UNIT_BYTES: u64 = 4096;

/// Segment `ordinal` of the KV planes, which epoch 1's ranks created, as a segment table states
/// it.
pub(in crate::process) fn segment(ordinal: u32) -> (storage::Segment, u32, u32) {
    let stated = storage::Segment { epoch: 1, ordinal };
    (stated, ordinal * SEGMENT_UNITS, SEGMENT_UNITS)
}

/// The layout of epoch `epoch`'s session: the region of the KV planes, `kv`, of one block class,
/// and the slot rows of group [`GROUP`]; the class of stored trajectories takes from no region.
/// Epoch 1's ranks created the four segments of `kv` before it opened; a later epoch of the same
/// layout states none, and maps those the Storage Server holds.
pub(in crate::process) fn layout(epoch: u64) -> Open {
    let segments = if epoch == 1 {
        (0..KV_UNITS / SEGMENT_UNITS).map(segment).collect()
    } else {
        Vec::new()
    };
    let slots = format!("slots {epoch}");
    let class = |units| Class {
        units,
        host: None,
        tensors: [0; 32],
        encoding: [0; 32],
        context: None,
        pages: Vec::new(),
    };

    Open {
        oldest: runtime::VERSIONS.oldest(),
        newest: Some(runtime::VERSIONS.newest()),
        epoch,
        trial: false,
        regions: vec![
            Region {
                name: "kv".to_owned(),
                tier: Medium::Device,
                space: "kv".to_owned(),
                unit_bytes: UNIT_BYTES,
                part_bytes: UNIT_BYTES,
                reserved: 1,
                units: KV_UNITS - 1,
                limit: KV_UNITS,
                segments,
                memory: String::new(),
            },
            Region {
                name: slots.clone(),
                tier: Medium::Device,
                space: slots,
                unit_bytes: 256,
                part_bytes: 256,
                reserved: 1,
                units: 4,
                limit: 5,
                segments: Vec::new(),
                memory: String::new(),
            },
        ],
        classes: vec![class(1), class(0)],
        trajectory: 1,
        groups: vec![runtime::Group {
            id: GROUP,
            memory: "memory".to_owned(),
            slots: 1,
            regions: vec![vec![0], Vec::new()],
            receives: Vec::new(),
            parts: Vec::new(),
        }],
        schedulers: vec![vec![GROUP]],
    }
}

/// The head of an engine of `epoch` (its launch generation too) at `server`, under the
/// deployment's claim of the epoch, which the test makes as the engine's daemon would.
pub(super) fn head(server: &StorageServer, epoch: u64) -> StorageClient {
    StorageClient::connect_head(
        &server.socket,
        DEPLOYMENT,
        epoch,
        epoch,
        server.claim(epoch),
        crate::storage::client::StorageContext::default(),
    )
    .unwrap()
}

/// The parts of a serving engine of epoch 1 on the meta device (module documentation).
pub(in crate::process) struct Node {
    /// The scheduler's inbox.
    pub(in crate::process) schedulers: Vec<Sender<Message>>,
    /// What the scheduler reports.
    pub(in crate::process) outputs: Receiver<Output>,
    /// The worker group's one rank.
    pub(in crate::process) workers: Vec<Arc<crate::worker::Worker>>,
    /// The node's route over its rank.
    pub(in crate::process) route: Arc<crate::executor::Route>,
    pub(in crate::process) binding: Arc<WeightBinding>,
    pub(in crate::process) head: StorageClient,
    /// The generation the scheduler's batches carry.
    pub(in crate::process) served: Arc<crate::batch::Generations>,
    threads: Vec<JoinHandle<()>>,
    /// The Storage Server, which the node of epoch 1 starts and a successor shares, and whose
    /// deployment the test claims for every epoch a node's head opens a session of.
    server: Arc<StorageServer>,
}

impl Node {
    pub(in crate::process) fn start(background: &platform::Background) -> Self {
        Self::open(background, Arc::new(StorageServer::start()), layout(1))
    }

    pub(in crate::process) fn start_with_layout(
        background: &platform::Background,
        layout: Open,
    ) -> Self {
        Self::open(background, Arc::new(StorageServer::start()), layout)
    }

    /// An engine of epoch `epoch` beside this one, of the same layout, whose division numbers its
    /// KV planes `units` units, the padding unit included, as one stating another
    /// `kv_cache_config.max_tokens` numbers them: its session names the region of the KV planes
    /// this one's names and, as a start's does, asks for no unit of it at `Open` and states no
    /// segment of it; its one scheduler runs over a worker of its own.
    pub(in crate::process) fn successor(
        &self,
        background: &platform::Background,
        epoch: u64,
        units: u32,
    ) -> Self {
        let mut layout = layout(epoch);
        layout.regions[0].units = 0;
        layout.regions[0].limit = units;
        Self::open(background, Arc::clone(&self.server), layout)
    }

    /// The parts of an engine of `layout`'s epoch whose session `server` responds, its scheduler
    /// running over the session as the head keeps it.
    fn open(background: &platform::Background, server: Arc<StorageServer>, layout: Open) -> Self {
        let epoch = layout.epoch;
        let head = head(&server, epoch);
        let mut pairs = head.open(layout).unwrap();
        let (layout, opened) = head.session().unwrap();

        let (route, workers) = node(background, 1);
        let (inbox, messages) = crossbeam_channel::unbounded();
        let (output, outputs) = crossbeam_channel::unbounded();
        let served = Arc::new(crate::batch::Generations::new(1, 1));

        let groups = WorkerExecutor::new(Arc::clone(&route), &[GROUP], inbox.clone()).unwrap();
        let config = WorkerGroupConfig::data_parallel(
            &["localhost".to_owned()],
            proto::config::DeviceKind::Cpu,
            1,
            1,
            2,
            BTreeMap::new(),
        )
        .remove(0);
        let scheduler = Scheduler::new(
            SchedulerConfig::default(),
            GenerationLimits::default(),
            &layout,
            &opened,
            0,
            pairs.remove(0),
            vec![(config, capacity())],
            crate::scheduler::tests::built_in(),
            Box::new(groups),
            output,
            Arc::clone(&served),
            crate::scheduler::tests::tuned(),
        )
        .unwrap();
        let thread = std::thread::spawn(move || scheduler.run(messages));

        Self {
            schedulers: vec![inbox],
            outputs,
            workers,
            route,
            binding: Arc::new(WeightBinding::new(
                Vec::new(),
                Target::of(&testkit::serving::launch().engine_config, BTreeMap::new()),
                Vec::new(),
            )),
            head,
            served,
            threads: vec![thread],
            server,
        }
    }

    /// The number the buffer pool gave the region of the KV planes.
    pub(in crate::process) fn kv(&self) -> u8 {
        self.head.session().unwrap().1.regions[0].0
    }

    /// The segment table of the KV planes' memory space as the Storage Server holds it: what a
    /// session of the same layout, of epoch `epoch`, opened now is responded to.
    pub(in crate::process) fn segments_seen(&self, epoch: u64) -> Segments {
        self.seen(epoch).segments[0].clone()
    }

    /// The units in the region of the KV planes, the most its blocks can take: what a session of
    /// the same layout, of epoch `epoch`, opened now is responded to.
    pub(in crate::process) fn units_seen(&self, epoch: u64) -> u32 {
        self.seen(epoch).regions[0].1
    }

    /// The buffer pool's response to a session of the same layout, of epoch `epoch`, opened now
    /// and closed again.
    fn seen(&self, epoch: u64) -> Opened {
        let head = head(&self.server, epoch);
        head.open(layout(epoch)).unwrap();
        let opened = head.session().unwrap().1.clone();
        head.close().unwrap();
        opened
    }

    /// The next statistics the scheduler reports.
    pub(in crate::process) fn next_stats(&self) -> SchedulerStats {
        loop {
            match self.outputs.recv_timeout(LONG).unwrap() {
                Output::Stats(stats) => return stats,
                Output::Failed(error) => panic!("the scheduler failed: {error}"),
                _ => {}
            }
        }
    }

    /// The steps the scheduler took from one of its reports to the next, both sent after this
    /// call: a paused scheduler takes none.
    pub(in crate::process) fn steps_in_a_second(&self) -> u64 {
        // A report already sent may have been counted before the scheduler's last message.
        while self.outputs.try_recv().is_ok() {}
        let first = self.next_stats();
        let second = self.next_stats();
        second.steps - first.steps
    }
}

impl Drop for Node {
    fn drop(&mut self) {
        for inbox in &self.schedulers {
            let _ = inbox.send(Message::Shutdown);
        }
        for thread in self.threads.drain(..) {
            thread.join().unwrap();
        }
        let _ = self.head.close();
    }
}

#[test]
fn a_boundary_resumes_every_scheduler_after_its_work_failed() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let node = Node::start(background);

        let failed: anyhow::Result<()> = at_boundary(&node.schedulers, || {
            // The work runs at the boundary: the scheduler takes no step meanwhile.
            assert_eq!(node.steps_in_a_second(), 0);
            bail!("the work fails")
        });
        assert_eq!(failed.unwrap_err().to_string(), "the work fails");

        // The scheduler resumed: it steps again.
        assert!(node.steps_in_a_second() > 0);
    });
}

#[test]
fn peer_modules_stage_load_cancel_and_close_cleanly() {
    // `run_load` runs the staged load with the capability of the thread that executes it.
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::sync::atomic::{AtomicBool, Ordering};

        let modules = Arc::new(super::PeerModules::default());
        let ran = Arc::new(AtomicBool::new(false));

        // Generation 2 stages work and waits until `run_load` executes it.
        let worker_modules = Arc::clone(&modules);
        let worker_ran = Arc::clone(&ran);
        let stager = std::thread::spawn(move || {
            worker_modules.stage_and_wait(
                2,
                Box::new(move |_| {
                    worker_ran.store(true, Ordering::Release);
                    Ok(())
                }),
            )
        });

        assert!(modules.await_staged(2).unwrap());
        assert!(!ran.load(Ordering::Acquire));
        modules.run_load(background, 2).unwrap();
        assert!(ran.load(Ordering::Acquire));
        stager.join().unwrap().unwrap();

        // Generation 3 finishes without needing CUDA loads.
        modules.finish_early(3, Ok(()));
        assert!(!modules.await_staged(3).unwrap());

        // Generation 4 is cancelled while waiting, waking the stager with an error carrying the reason.
        let cancel_modules = Arc::clone(&modules);
        let cancelled_stager =
            std::thread::spawn(move || cancel_modules.stage_and_wait(4, Box::new(|_| Ok(()))));
        assert!(modules.await_staged(4).unwrap());
        modules.cancel(4, "leader prepare aborted");
        let cancel_err = cancelled_stager.join().unwrap().unwrap_err();
        assert!(
            format!("{cancel_err:#}").contains("leader prepare aborted"),
            "{cancel_err:#}"
        );

        // Closing wakes a blocked `await_staged` with an error carrying the close reason.
        let close_modules = Arc::clone(&modules);
        let waiter = std::thread::spawn(move || close_modules.await_staged(5));
        modules.close("upstream link closed");
        let close_err = waiter.join().unwrap().unwrap_err();
        assert!(
            format!("{close_err:#}").contains("upstream link closed"),
            "{close_err:#}"
        );
    });
}

#[test]
fn switch_reclaim_withdraws_tail_segments_and_lifts_reclaim_cleanly() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let node = Node::start(background);
        let gpu = [0x42_u8; 16];
        let config = testkit::serving::launch().engine_config;
        let switch_host = Mutex::new(super::reclaim::ReclaimState::default());

        // Initially the KV region has 4 segments (64 units of 4096 bytes each).
        assert_eq!(node.segments_seen(2).len(), 4);

        // Reclaiming 2 segments (32 units * 4096 bytes) withdraws tail segments 2 and 3 via the
        // empty-tail fast path and reports `Reclaimed` to the live Storage Server without error.
        let reclaim_bytes = u64::from(2 * SEGMENT_UNITS) * UNIT_BYTES;
        super::reclaim::reclaim_gpu(
            background,
            &node.schedulers,
            &node.head,
            &node.binding,
            &switch_host,
            &config,
            (gpu, reclaim_bytes),
        )
        .unwrap();
        assert_eq!(node.segments_seen(2).len(), 2);

        // Lifting bounds and lifting reclaim leaves `switch_host` with zero active GPUs cleanly.
        for inbox in &node.schedulers {
            inbox.send(Message::LiftBound(None)).unwrap();
        }
        let plans = std::sync::Mutex::new(super::handover::Plans::default());
        let lift_gen = lock(&switch_host).clear_pending(gpu);
        let should_grow = super::reclaim::lift_reclaim(
            background,
            &node.schedulers,
            &node.head,
            &node.binding,
            &switch_host,
            &plans,
            (gpu, lift_gen),
        )
        .unwrap();
        assert!(
            should_grow,
            "solo lift_reclaim must hand off to the unified growth state machine"
        );

        // Verify `ReclaimWatch` starts and drops cleanly without hanging.
        let head = head(&node.server, 3);
        let (tx, _rx) = crossbeam_channel::unbounded();
        let watch = super::reclaim::ReclaimWatch::start(&head, move |_, sig| {
            let _ = tx.send(sig);
        })
        .unwrap();
        drop(watch);
    })
}

pub(super) fn two_region_dual_open(epoch: u64) -> Open {
    let make_segs = || {
        (0..KV_UNITS / SEGMENT_UNITS)
            .map(|ordinal| {
                (
                    storage::Segment { epoch, ordinal },
                    ordinal * SEGMENT_UNITS,
                    SEGMENT_UNITS,
                )
            })
            .collect()
    };
    Open {
        oldest: runtime::VERSIONS.oldest(),
        newest: Some(runtime::VERSIONS.newest()),
        epoch,
        trial: false,
        regions: vec![
            Region {
                name: "kv rw".to_owned(),
                tier: Medium::Device,
                space: "kv rw".to_owned(),
                unit_bytes: UNIT_BYTES,
                part_bytes: UNIT_BYTES,
                reserved: 1,
                units: KV_UNITS - 1,
                limit: KV_UNITS,
                segments: make_segs(),
                memory: String::new(),
            },
            Region {
                name: "kv ro".to_owned(),
                tier: Medium::Device,
                space: "kv ro".to_owned(),
                unit_bytes: UNIT_BYTES,
                part_bytes: UNIT_BYTES,
                reserved: 1,
                units: KV_UNITS - 1,
                limit: KV_UNITS,
                segments: make_segs(),
                memory: String::new(),
            },
        ],
        classes: vec![Class {
            units: 1,
            host: None,
            tensors: [0; 32],
            encoding: [0; 32],
            context: None,
            pages: Vec::new(),
        }],
        trajectory: 0,
        groups: vec![runtime::Group {
            id: GROUP,
            memory: "memory".to_owned(),
            slots: 1,
            regions: vec![vec![0, 1]],
            receives: Vec::new(),
            parts: Vec::new(),
        }],
        schedulers: vec![vec![GROUP]],
    }
}

#[test]
fn two_pass_reclaim_harvests_empty_sibling_and_bounds_each_pinned_retained_region_once() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::time::Duration;

        let server = StorageServer::start();
        let client = head(&server, 1);
        let mut open = two_region_dual_open(1);
        // Add a second retained `kv ro 2` sibling region (class 1) so Pass 1 and Pass 2 exercise both
        // sibling retained regions while verifying `kv rw` is never touched ahead of retained caches
        // (`NoReclaimRwBeforeRoReleasable`) or starved below `running_reach` (`NoStarveWriteArena`).
        let mut ro2 = open.regions[1].clone();
        ro2.name = "kv ro 2".to_owned();
        ro2.space = "kv ro 2".to_owned();
        open.regions.push(ro2);
        open.classes.push(open.classes[0].clone());
        open.groups[0].regions.push(vec![2]);

        let mut pairs = client.open(open).unwrap();
        let mut pair = pairs.remove(0);
        let (_, opened) = client.session().unwrap();
        let rw_num = opened.regions[0].0;
        let ro0_num = opened.regions[1].0;
        let ro1_num = opened.regions[2].0;
        let head = client;
        let config = testkit::serving::launch().engine_config;
        let binding =
            WeightBinding::new(Vec::new(), Target::of(&config, BTreeMap::new()), Vec::new());
        let gpu = [0x55_u8; 16];

        let tail_state = |reach, past_running| crate::scheduler::TailState {
            reach,
            running_reach: if past_running > 0 { reach } else { 0 },
            past_unowned: 0,
            past_running,
            pending_demand: 0,
        };

        // Part 1: `kv ro 0` is pinned (`past_running = 2`, `reach = 63`), sibling retained `kv ro 2`
        // has an empty tail (`past_running = 0`, `reach = 15`), and `kv rw` also has an empty tail.
        // Pass 1 must harvest 2 segments from sibling retained `kv ro 2` immediately without blocking
        // on pinned `kv ro 0` and without touching `kv rw` (`NoReclaimRwBeforeRoReleasable`).
        let (tx, rx) = crossbeam_channel::unbounded::<Message>();
        let pinned_bound_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let pinned_calls_bg = Arc::clone(&pinned_bound_calls);
        let rw_bound_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let rw_calls_bg = Arc::clone(&rw_bound_calls);
        let handler = std::thread::spawn(move || {
            let mut next_id = 1_u64;
            let mut record = Vec::new();
            while let Ok(msg) = rx.recv() {
                match msg {
                    Message::InspectTail(region, _, reply) => {
                        let state = if region == ro0_num {
                            tail_state(KV_UNITS - 1, 2)
                        } else {
                            tail_state(SEGMENT_UNITS - 1, 0)
                        };
                        let _ = reply.send(state);
                    }
                    Message::Bound(region, kept, deadline, _, reply) => {
                        assert_eq!(deadline, None, "a reclaim bound carries no deadline");
                        if region == rw_num {
                            rw_calls_bg.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        if region == ro0_num {
                            pinned_calls_bg.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            let _ = reply.send(crate::scheduler::Bounded::Held {
                                units: KV_UNITS - 1,
                                reach: KV_UNITS - 1,
                                requests: 2,
                                lends: 0,
                            });
                        } else {
                            assert_eq!(region, ro1_num);
                            record.clear();
                            runtime::Request::SetTarget {
                                arena: u32::from(region),
                                bytes: u64::from(kept) * UNIT_BYTES,
                            }
                            .encode(runtime::RequestId(next_id), &mut record);
                            next_id += 1;
                            assert!(pair.submit(&record).unwrap());
                            let reached = loop {
                                let seen = pair.signals();
                                record.clear();
                                if pair.next_completion(&mut record).unwrap() {
                                    let (_, completion) =
                                        runtime::Completion::decode(&record).unwrap();
                                    if let runtime::Completion::Resized { bytes } = completion {
                                        break u32::try_from(bytes / UNIT_BYTES).unwrap();
                                    }
                                } else {
                                    assert!(
                                        pair.wait(
                                            storage::Interest::RECORDS,
                                            seen,
                                            Some(Duration::from_secs(5)),
                                        )
                                        .unwrap()
                                    );
                                }
                            };
                            let _ = reply.send(crate::scheduler::Bounded::Reached(reached));
                        }
                    }
                    _ => {}
                }
            }
            pair
        });

        let switch_host = Mutex::new(super::reclaim::ReclaimState::default());
        super::reclaim::reclaim_gpu(
            background,
            std::slice::from_ref(&tx),
            &head,
            &binding,
            &switch_host,
            &config,
            (gpu, u64::from(2 * SEGMENT_UNITS) * UNIT_BYTES),
        )
        .unwrap();
        drop(tx);
        let _pair = handler.join().unwrap();

        assert_eq!(
            pinned_bound_calls.load(std::sync::atomic::Ordering::Relaxed),
            0,
            "pinned region must not receive a blocking Bound when Pass 1 already met requested bytes"
        );
        assert_eq!(
            rw_bound_calls.load(std::sync::atomic::Ordering::Relaxed),
            0,
            "writable kv rw must never receive a Bound while retained kv ro still holds releasable segments"
        );
        assert_eq!(
            head.session().unwrap().1.segments[0].len(),
            4,
            "writable kv rw stays untouched while retained kv ro satisfies reclaim"
        );
        assert_eq!(
            head.session().unwrap().1.segments[1].len(),
            4,
            "pinned kv ro 0 stays untouched"
        );
        assert_eq!(
            head.session().unwrap().1.segments[2].len(),
            2,
            "unpinned sibling kv ro 2 must release 2 empty tail segments"
        );

        // Part 2: Both retained `kv ro` regions and writable `kv rw` are pinned (`past_running = 2`,
        // `reach = 63`), and no release a bound issues can move them: the scheduler answers each
        // reclaim bound held at once, with the running requests as the gap. `reclaim_gpu`
        // (`Event::Reclaim`) leaves pinned running requests untouched (zero bounds on `kv ro` and
        // `kv rw`), while `reclaim_own` runs Stage 2 and bounds ONLY the two retained `kv ro`
        // regions, each once, and NEVER issues a starving `Bound` to `kv rw`
        // (`NoReclaimRwBeforeRoReleasable` + `NoStarveWriteArena`).
        let (tx2, rx2) = crossbeam_channel::unbounded::<Message>();
        let ro_bound_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let ro_bound_count_bg = Arc::clone(&ro_bound_count);
        let rw_bound_count2 = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let rw_bound_count2_bg = Arc::clone(&rw_bound_count2);
        let handler2 = std::thread::spawn(move || {
            while let Ok(msg) = rx2.recv() {
                match msg {
                    Message::InspectTail(_, _, reply) => {
                        let _ = reply.send(tail_state(KV_UNITS - 1, 2));
                    }
                    // The pinned pages past the bound are the running requests' own unpublished
                    // ones: the pool resolves no published block there.
                    Message::TailPages(region, _, reply) => {
                        let _ = reply.send(storage::protocol::TailPages {
                            arena: u32::from(region),
                            groups: Vec::new(),
                            offsets: Vec::new(),
                        });
                    }
                    Message::Bound(region, _, deadline, _, reply) => {
                        assert_eq!(deadline, None, "a reclaim bound carries no deadline");
                        if region == rw_num {
                            rw_bound_count2_bg.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        } else {
                            ro_bound_count_bg.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        let _ = reply.send(crate::scheduler::Bounded::Held {
                            units: KV_UNITS - 1,
                            reach: KV_UNITS - 1,
                            requests: 2,
                            lends: 0,
                        });
                    }
                    _ => {}
                }
            }
        });

        super::reclaim::reclaim_gpu(
            background,
            std::slice::from_ref(&tx2),
            &head,
            &binding,
            &switch_host,
            &config,
            (
                gpu,
                // The first retained region can return at most KV_UNITS minus its
                // floor. This demand requires a second region in the same pass.
                u64::from(KV_UNITS) * UNIT_BYTES,
            ),
        )
        .unwrap();
        assert_eq!(
            ro_bound_count.load(std::sync::atomic::Ordering::Relaxed),
            0,
            "Event::Reclaim leaves pinned retained kv ro regions untouched"
        );
        assert_eq!(
            rw_bound_count2.load(std::sync::atomic::Ordering::Relaxed),
            0,
            "writable kv rw must never receive a blocking Bound while pinned (`NoStarveWriteArena`)"
        );

        let own = super::reclaim::reclaim_own(
            background,
            std::slice::from_ref(&tx2),
            &head,
            &binding,
            (&switch_host, &config),
            (gpu, u64::from(KV_UNITS) * UNIT_BYTES),
        )
        .unwrap();
        assert_eq!(own, super::reclaim::Reclaimed::Exhausted);
        drop(tx2);
        handler2.join().unwrap();

        assert_eq!(
            ro_bound_count.load(std::sync::atomic::Ordering::Relaxed),
            2,
            "reclaim_own Stage 2 must bound both pinned retained kv ro regions once"
        );
        assert_eq!(
            rw_bound_count2.load(std::sync::atomic::Ordering::Relaxed),
            0,
            "writable kv rw must never receive a blocking Stage 2 Bound while pinned (`NoStarveWriteArena`)"
        );
    });
}

/// `lift_reclaim` must re-issue `epoch::grow_regions` even before checking `has_other_epoch(gpu)`
/// so a session woken by `Output::RegionCapLifted` grows immediately into already-mapped segments.
#[test]
fn lift_reclaim_reissues_region_resizes_for_mapped_shared_kv() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let server = StorageServer::start();
        let client = head(&server, 1);
        let layout = two_region_dual_open(1);
        let _pairs = client.open(layout).unwrap();
        let head = client;
        let config = testkit::serving::launch().engine_config;
        let binding =
            WeightBinding::new(Vec::new(), Target::of(&config, BTreeMap::new()), Vec::new());
        let gpu = [0x77_u8; 16];

        let (tx, rx) = crossbeam_channel::unbounded::<Message>();
        let resized = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let resized_bg = Arc::clone(&resized);
        let handler = std::thread::spawn(move || {
            while let Ok(msg) = rx.recv() {
                if let Message::Resize(_, units, reply) = msg {
                    resized_bg.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let _ = reply.send(units);
                }
            }
        });

        let switch_host = Mutex::new(super::reclaim::ReclaimState::default());
        let plans = Mutex::new(super::handover::Plans::default());
        let lift_gen = lock(&switch_host).clear_pending(gpu);
        let should_grow = super::reclaim::lift_reclaim(
            background,
            std::slice::from_ref(&tx),
            &head,
            &binding,
            &switch_host,
            &plans,
            (gpu, lift_gen),
        )
        .unwrap();
        assert!(should_grow);
        drop(tx);
        handler.join().unwrap();

        assert!(
            resized.load(std::sync::atomic::Ordering::Relaxed) >= 2,
            "lift_reclaim must re-issue Resize for already-mapped shared KV regions"
        );
    })
}

/// Multi-host Defect R regression: when a peer host's local Storage Server emits `Event::Reclaim`
/// (and later `Event::LiftReclaim`) on the peer's `open_hosts` head connection, the peer's
/// `ReclaimWatch` relays the signal over `Upstream` -> `Remote` to the scheduler node, and the
/// scheduler node routes `ReclaimGpuInfo` and `Request::Reclaimed` back to the peer host's local
/// Storage Server (not the scheduler host's head).
#[test]
fn peer_host_reclaim_watch_relays_signals_and_routes_reclaimed_to_peer_storage_server() {
    use crate::executor::messages::PeerReclaim;
    use crate::executor::peers::{Liveness, Remote, accept, register};
    use crate::executor::route::Route;
    use crate::executor::upstream::{PeerCancelHooks, Upstream};

    // Two distinct Storage Servers modeling the scheduler host (`head_server`) and a peer host
    // (`peer_server`).
    let head_server = StorageServer::start();
    let head_client = head(&head_server, 1);
    let layout = two_region_dual_open(1);
    let _pairs = head_client.open(layout.clone()).unwrap();

    let peer_server = StorageServer::start();
    let peer_hosts = head(&peer_server, 1);
    peer_hosts.open_hosts(&layout).unwrap();

    // Real peer TCP link (`Upstream` on peer <-> `Remote` on scheduler node).
    let listener =
        service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).expect("bind peer listener");
    let address = listener.endpoint().to_string();
    let launch = testkit::serving::launch();
    let config = launch.engine_config.clone();
    let peer_binding = Arc::new(WeightBinding::new(
        Vec::new(),
        Target::of(&config, BTreeMap::new()),
        Vec::new(),
    ));
    let peer_hosts_for_op = peer_hosts.clone();
    let peer_modules = Arc::new(crate::process::updates::generation::PeerModules::default());
    let peer_storage = crate::storage::client::StorageLaunch {
        socket: peer_server.socket.to_string_lossy().into_owned(),
        deployment: DEPLOYMENT.to_owned(),
        claim: peer_server.claim(1),
        tcp: None,
        peers: Vec::new(),
        epoch: 1,
        standby: false,
        standby_storage: Default::default(),
    };
    let peer_sanitizer = Arc::new(crate::process::sanitizer::SanitizerMember::new(
        launch,
        peer_storage,
        4,
    ));
    let peer_tuning = Arc::new(arc_swap::ArcSwap::from_pointee(proto::config::Tuning::of(
        &config, 0,
    )));
    let peer_operate = super::operator(
        (Arc::clone(&peer_binding), Vec::new()),
        (peer_modules, peer_sanitizer, peer_hosts_for_op),
        peer_tuning,
        (
            Arc::new(std::sync::atomic::AtomicBool::new(false)),
            Arc::new(crate::profiling::kernel_records::KernelRecords::new()),
            None,
        ),
    );

    let peer_thread = std::thread::spawn(move || {
        let channel = register(&address, 4, 1, Duration::from_secs(5)).expect("peer register");
        let route = Arc::new(Route::new(Vec::new(), Vec::new(), Vec::new()).unwrap());
        let liveness = Liveness::new(Arc::new(|| {}));
        Upstream::serve(
            channel,
            route,
            liveness,
            peer_operate,
            PeerCancelHooks::default(),
        )
        .expect("peer upstream")
    });
    let (accepted_rank, channel) = accept(&listener, 1, 1, Duration::from_secs(5))
        .expect("accept peer")
        .pop()
        .expect("one peer");
    assert_eq!(accepted_rank, 4);
    let remote = Remote::spawn(accepted_rank, channel, Liveness::new(Arc::new(|| {})))
        .expect("spawn remote");
    let upstream = peer_thread.join().expect("peer upstream joined");

    // Start `ReclaimWatch` on the peer's `hosts` connection forwarding via `upstream`.
    let notify = upstream.reclaim_notifier();
    let peer_watch = super::reclaim::ReclaimWatch::start(&peer_hosts, move |_, signal| {
        let relayed = match signal {
            super::reclaim::ReclaimSignal::Reclaim { gpu, bytes } => {
                PeerReclaim::Reclaim { gpu, bytes }
            }
            super::reclaim::ReclaimSignal::LiftReclaim { gpu } => PeerReclaim::LiftReclaim { gpu },
            // The test's server sends no hand over command.
            _ => return,
        };
        notify(relayed);
    })
    .expect("peer reclaim watch");

    // On the scheduler node, attach `remote.on_reclaim` with a `Weak` handle into a
    // `WeightBinding` holding `remote` (matching production `EpochLoop::install`), so closing
    // `remote` leaves zero reference cycle and `Arc::into_inner(binding)` succeeds cleanly.
    let binding = Arc::new(WeightBinding::new(
        Vec::new(),
        Target::of(&config, BTreeMap::new()),
        vec![(vec![GROUP], Arc::clone(&remote))],
    ));
    let (sig_tx, sig_rx) = crossbeam_channel::unbounded();
    {
        let binding = Arc::downgrade(&binding);
        remote.on_reclaim(move |signal| {
            let gpu = match signal {
                PeerReclaim::Reclaim { gpu, .. }
                | PeerReclaim::LiftReclaim { gpu }
                | PeerReclaim::DescribeRelease { gpu, .. }
                | PeerReclaim::Release { gpu, .. }
                | PeerReclaim::Hand { gpu, .. } => gpu,
            };
            if let Some(binding) = binding.upgrade() {
                binding.record_peer_gpu(accepted_rank, gpu);
            }
            let _ = sig_tx.send(signal);
        });
    }

    // Exercise a real `Event::Reclaim` on `peer_server`: epoch 1 holds a 64 MiB tracked reservation
    // on `peer_gpu`, then epoch 2 tries to reserve 64 MiB exceeding the 96 MiB GPU limit.
    let peer_gpu = [0x42_u8; 16];
    let limit = 96 << 20;
    let ep1_claim = peer_server.claim(1);
    let ep2_claim = peer_server.claim(2);
    let mut ep1_worker = storage::Client::connect(
        &peer_server.socket,
        storage::Role::Worker {
            scope: storage::Scope {
                deployment: DEPLOYMENT.to_owned(),
                group: "default".to_owned(),
                rank: 4,
            },
            generation: 1,
            claim: storage::Claim(ep1_claim),
            epoch: 1,
        },
    )
    .expect("ep1 worker");
    let mut ep2_worker = storage::Client::connect(
        &peer_server.socket,
        storage::Role::Worker {
            scope: storage::Scope {
                deployment: DEPLOYMENT.to_owned(),
                group: "default".to_owned(),
                rank: 4,
            },
            generation: 1,
            claim: storage::Claim(ep2_claim),
            epoch: 2,
        },
    )
    .expect("ep2 worker");

    ep1_worker
        .reserve(
            peer_gpu,
            limit,
            Some(limit),
            vec![(storage::StorageTag::Process, 64 << 20)],
        )
        .expect("ep1 reserve 64 MiB");

    // Spawn epoch 2's blocking reservation that exceeds `limit` and triggers `Event::Reclaim` on
    // `peer_server` for epoch 1's peer `hosts` head.
    let ep2_waiter = std::thread::spawn(move || {
        ep2_worker.reserve(
            peer_gpu,
            limit,
            Some(limit),
            vec![(storage::StorageTag::Process, 64 << 20)],
        )
    });

    // The scheduler node must receive the relayed `PeerReclaim::Reclaim` for `peer_gpu`.
    let received = sig_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("scheduler node receives relayed Event::Reclaim from peer");
    match received {
        PeerReclaim::Reclaim { gpu, bytes } => {
            assert_eq!(gpu, peer_gpu);
            assert!(bytes > 0, "expected positive shortfall, got {bytes}");
        }
        other => panic!("expected PeerReclaim::Reclaim, got {other:?}"),
    }

    // Scheduler node's `gpu_reclaim_info` must query `peer_server` (not `head_server`), and
    // `report_reclaimed(..., exhausted = true)` must route to `peer_server` so `ep2_waiter`
    // immediately unblocks with `Quota` refusal rather than stalling until the 30s deadline.
    let info = super::reclaim::gpu_reclaim_info(&head_client, &binding, peer_gpu)
        .expect("peer reclaim info");
    assert!(!info.has_other_epoch);
    super::reclaim::report_reclaimed(&head_client, &binding, peer_gpu, true)
        .expect("route Reclaimed(exhausted=true) to peer Storage Server");

    let ep2_result = ep2_waiter.join().expect("ep2 waiter joined");
    assert!(
        ep2_result.is_err(),
        "ep2 reservation must unblock promptly with Quota refusal once peer reports exhausted"
    );

    drop(peer_watch);
    remote.close();
    drop(remote);
    assert!(
        Arc::into_inner(binding).is_some(),
        "WeightBinding must drop cleanly on peer close with no Remote::on_reclaim Arc cycle"
    );
    upstream.close();
}

/// Reproduces Defect F end-to-end across `reclaim_gpu` -> `WeightBinding` -> `Remote` peer ->
/// verified `hlse_core::dual_pool::DualPool`: after `RoToRw` frontier migration moves 2
/// `Immutable`-owned segments into `MutableArena`, switch reclaim on `kv_ro` must:
/// 1. bound `kv_rw` and park its 2 borrowed handles back into `DualPool::free_slots` BEFORE any
///    `Detach(Immutable)` call (`NoBorrowedPeerDetach`),
/// 2. harvest parked owned handles from `free_slots` first with `bounded_mapped = ro_held` and
///    ZERO `Message::Bound(kv_ro)` / ZERO mapped unmap, and
/// 3. only shrink mapped `ro_slots` AFTER bounding `kv_ro` in the scheduler and passing the exact
///    `bounded_mapped` into `DualPool::detach` (`NoUnboundedDetach`).
#[test]
fn reclaim_returns_peer_borrowed_handles_before_detaching_kv_ro_and_passes_bounded_mapped() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::time::Duration;

        use hlse_core::dual_pool::{
            DualPool, DualPoolInput, DualPoolOutput, MigrateDir, RetireKind, SlotHandle, Subregion,
        };
        use hlse_core::machine::Machine;

        use crate::executor::messages::{
            DataOperation, FromPeer, MainProcessRequest, MainProcessResponse, OperatedReply, ToPeer,
        };
        use crate::executor::peers::{Liveness, Remote, accept, register};
        use crate::storage::pool::info::DualLayout;

        let server = StorageServer::start();
        let client = head(&server, 1);
        let layout = two_region_dual_open(1);
        let mut pairs = client.open(layout).unwrap();
        let mut pair = pairs.remove(0);
        let (_, opened) = client.session().unwrap();
        let rw_num = opened.regions[0].0;
        let ro_num = opened.regions[1].0;
        let head = client;
        let config = testkit::serving::launch().engine_config;
        let gpu = [0x88_u8; 16];

        // Seed a real `DualPool` on a peer rank: 4 RO handles [0..4] + 2 RW handles [100..102], then
        // migrate 2 segments `RoToRw` so `ro_held = 2`, `rw_held = 4`, `peer_borrowed(Immutable) = 2`,
        // `owned(Immutable) = 4`, matching the exact post-migration Defect F topology.
        let mut pool = DualPool::new(8);
        for id in 0..4u64 {
            pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Immutable,
                handle: SlotHandle {
                    handle_id: id,
                    owner: Subregion::Immutable,
                    column: 0,
                },
            });
            while pool.next().is_some() {}
        }
        for id in 100..102u64 {
            pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Mutable,
                handle: SlotHandle {
                    handle_id: id,
                    owner: Subregion::Mutable,
                    column: 3,
                },
            });
            while pool.next().is_some() {}
        }
        pool.take(DualPoolInput::BeginRetire {
            kind: RetireKind::Migrate(MigrateDir::RoToRw),
            count: 2,
        });
        while pool.next().is_some() {}
        pool.take(DualPoolInput::ObserveLeaseDrain);
        pool.take(DualPoolInput::ObservePublishDrain);
        pool.take(DualPoolInput::CompleteRetire);
        while pool.next().is_some() {}
        assert_eq!(pool.ro_held(), 2);
        assert_eq!(pool.rw_held(), 4);
        assert_eq!(pool.borrowed_by_peer(Subregion::Immutable), 2);

        let peer_pool = Arc::new(Mutex::new(pool));
        let peer_pool_bg = Arc::clone(&peer_pool);
        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();
        let peer_thread = std::thread::spawn(move || {
            let mut channel = register(&address, 1, 1, LONG).unwrap();
            let mut ops = Vec::new();
            loop {
                let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                    continue;
                };
                match request {
                    MainProcessRequest::Data { operation } => {
                        let reply = {
                            let mut p = peer_pool_bg.lock().unwrap();
                            match &operation {
                                DataOperation::DeviceRooms { .. } => {
                                    OperatedReply::DeviceRooms(vec![(
                                        gpu,
                                        crate::process::topology::binding::Room {
                                            quota: 1 << 30,
                                            free: 1 << 30,
                                            elsewhere: 0,
                                            quota_deficit: 0,
                                        },
                                        UNIT_BYTES,
                                    )])
                                }
                                DataOperation::SegmentTables { region, .. } => {
                                    let sub = if *region == ro_num {
                                        Subregion::Immutable
                                    } else {
                                        Subregion::Mutable
                                    };
                                    let owned = p.owned_count(sub) as u32;
                                    let mapped = match sub {
                                        Subregion::Immutable => (p.ro_held() as u32).min(owned),
                                        Subregion::Mutable => (p.rw_held() as u32).min(owned),
                                    };
                                    let segments = (0..owned)
                                        .map(|ord| crate::storage::pool::info::CacheSegment {
                                            epoch: 1,
                                            ordinal: ord,
                                            units: SEGMENT_UNITS,
                                        })
                                        .collect();
                                    OperatedReply::Tables(vec![Some(
                                        crate::storage::pool::info::CacheTable {
                                            segments,
                                            held: owned,
                                            mapped,
                                        },
                                    )])
                                }
                                DataOperation::DualPoolUnits { .. } => {
                                    OperatedReply::DualPool(Some((
                                        (p.ro_held() as u32) * SEGMENT_UNITS,
                                        (p.rw_held() as u32) * SEGMENT_UNITS,
                                        (p.free_held() as u32) * SEGMENT_UNITS,
                                        SEGMENT_UNITS,
                                    )))
                                }
                                DataOperation::DualLayout { region, .. } => {
                                    let (sub, peer_sub, peer_region, mapped, peer_mapped) =
                                        if *region == ro_num {
                                            (
                                                Subregion::Immutable,
                                                Subregion::Mutable,
                                                rw_num,
                                                p.ro_held() as u32,
                                                p.rw_held() as u32,
                                            )
                                        } else {
                                            (
                                                Subregion::Mutable,
                                                Subregion::Immutable,
                                                ro_num,
                                                p.rw_held() as u32,
                                                p.ro_held() as u32,
                                            )
                                        };
                                    let (borrowed_slots, aliases) = p.relocation_plan(peer_sub);
                                    OperatedReply::DualLayout(Some(DualLayout {
                                        peer_region,
                                        mapped,
                                        peer_mapped,
                                        peer_borrowed: p.borrowed_by_peer(sub) as u32,
                                        peer_borrowed_floor: p.peer_borrowed_floor(sub) as u32,
                                        peer_borrowed_slots: borrowed_slots
                                            .into_iter()
                                            .map(|s| s as u32)
                                            .collect(),
                                        peer_relocation_aliases: aliases
                                            .into_iter()
                                            .map(|(s, d)| (s as u32, d as u32))
                                            .collect(),
                                        parked_owned: p.parked_owned(sub) as u32,
                                        peer_parked_owned: p.parked_owned(peer_sub) as u32,
                                        borrowed_tail: p.borrowed_tail_count(sub) as u32,
                                        owned: p.owned_count(sub) as u32,
                                        seg_units: SEGMENT_UNITS,
                                    }))
                                }
                                DataOperation::ParkDualSegments { region, count, .. } => {
                                    let sub = if *region == ro_num {
                                        Subregion::Immutable
                                    } else {
                                        Subregion::Mutable
                                    };
                                    p.take(DualPoolInput::BeginRetire {
                                        kind: RetireKind::Park(sub),
                                        count: *count as usize,
                                    });
                                    while p.next().is_some() {}
                                    p.take(DualPoolInput::ObserveLeaseDrain);
                                    if sub == Subregion::Immutable {
                                        p.take(DualPoolInput::ObservePublishDrain);
                                    }
                                    p.take(DualPoolInput::CompleteRetire);
                                    while let Some(out) = p.next() {
                                        assert!(
                                            !matches!(out, DualPoolOutput::Refused { .. }),
                                            "ParkDualSegments unexpectedly refused: {out:?}"
                                        );
                                    }
                                    OperatedReply::DualPool(Some((
                                        (p.ro_held() as u32) * SEGMENT_UNITS,
                                        (p.rw_held() as u32) * SEGMENT_UNITS,
                                        (p.free_held() as u32) * SEGMENT_UNITS,
                                        SEGMENT_UNITS,
                                    )))
                                }
                                DataOperation::ReleaseSegments {
                                    region,
                                    from,
                                    bounded_mapped,
                                    ..
                                } => {
                                    let sub = if *region == ro_num {
                                        Subregion::Immutable
                                    } else {
                                        Subregion::Mutable
                                    };
                                    let bounded = bounded_mapped.unwrap_or(*from) as usize;
                                    p.take(DualPoolInput::Detach {
                                        subregion: sub,
                                        keep_owned: *from as usize,
                                        bounded_mapped: bounded,
                                        lease_drained: true,
                                        publish_drained: true,
                                    });
                                    let out = p.next().expect("Detach must emit output");
                                    assert!(
                                        matches!(out, DualPoolOutput::Detached { .. }),
                                        "DualPool::detach refused ({operation:?}): {out:?}"
                                    );
                                    OperatedReply::Devices(vec![0])
                                }
                                DataOperation::Places { .. } => OperatedReply::Places(Vec::new()),
                                DataOperation::ReclaimGpuInfo { .. } => {
                                    OperatedReply::ReclaimGpuInfo(
                                        crate::storage::client::ReclaimGpuInfo::default(),
                                    )
                                }
                                DataOperation::ReportReclaimed { .. } => OperatedReply::Unit,
                                other => panic!("unexpected peer operation: {other:?}"),
                            }
                        };
                        ops.push(operation);
                        let response = MainProcessResponse::Operated { reply };
                        channel.deliver(&FromPeer { id, response }).unwrap();
                    }
                    MainProcessRequest::Close => return ops,
                    other => panic!("unexpected peer request: {other:?}"),
                }
            }
        });

        let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
        let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
        let binding = WeightBinding::new(
            Vec::new(),
            Target::of(&config, BTreeMap::new()),
            vec![(vec![GROUP], Arc::clone(&remote))],
        );

        // Scheduler mock tracks actual mapped `kv_ro` (2 segs = 31 unreserved units) and `kv_rw` (4
        // segs = 63 unreserved units), driving real BufferPool `Resize` completions so Storage Server
        // withdrawals succeed cleanly. First mirror the `Resize(kv_ro, 31)` that `expand_arena` issues
        // during `RoToRw` so Storage Server's BufferPool matches the post-migration mapped extent.
        {
            let mut setup_rec = Vec::new();
            runtime::Request::SetTarget {
                arena: u32::from(ro_num),
                bytes: u64::from(2 * SEGMENT_UNITS - 1) * UNIT_BYTES,
            }
            .encode(runtime::RequestId(1), &mut setup_rec);
            assert!(pair.submit(&setup_rec).unwrap());
            loop {
                let seen = pair.signals();
                setup_rec.clear();
                if pair.next_completion(&mut setup_rec).unwrap() {
                    let (_, completion) = runtime::Completion::decode(&setup_rec).unwrap();
                    if matches!(completion, runtime::Completion::Resized { .. }) {
                        break;
                    }
                } else {
                    assert!(
                        pair.wait(
                            storage::Interest::RECORDS,
                            seen,
                            Some(Duration::from_secs(5)),
                        )
                        .unwrap()
                    );
                }
            }
        }
        let (tx, rx) = crossbeam_channel::unbounded::<Message>();
        let bound_log = Arc::new(Mutex::new(Vec::<(u8, u32)>::new()));
        let bound_log_bg = Arc::clone(&bound_log);
        let handler = std::thread::spawn(move || {
            let mut next_id = 2_u64;
            let mut record = Vec::new();
            let mut ro_units = 2 * SEGMENT_UNITS - 1;
            let mut rw_units = 4 * SEGMENT_UNITS - 1;
            while let Ok(msg) = rx.recv() {
                match msg {
                    Message::InspectTail(region, _, reply) => {
                        let units = if region == ro_num { ro_units } else { rw_units };
                        let _ = reply.send(crate::scheduler::TailState {
                            reach: units.saturating_sub(SEGMENT_UNITS),
                            running_reach: 0,
                            past_unowned: 0,
                            past_running: 0,
                            pending_demand: 0,
                        });
                    }
                    Message::DemoteUnheld(_, _, _, reply) => {
                        let _ = reply.send(crate::scheduler::DemotedUnheld::default());
                    }
                    Message::Bound(region, kept, _, _, reply) => {
                        bound_log_bg.lock().unwrap().push((region, kept));
                        let cur = if region == ro_num {
                            &mut ro_units
                        } else {
                            &mut rw_units
                        };
                        let target = (*cur).min(kept);
                        record.clear();
                        runtime::Request::SetTarget {
                            arena: u32::from(region),
                            bytes: u64::from(target) * UNIT_BYTES,
                        }
                        .encode(runtime::RequestId(next_id), &mut record);
                        next_id += 1;
                        assert!(pair.submit(&record).unwrap());
                        let reached = loop {
                            let seen = pair.signals();
                            record.clear();
                            if pair.next_completion(&mut record).unwrap() {
                                let (_, completion) = runtime::Completion::decode(&record).unwrap();
                                if let runtime::Completion::Resized { bytes } = completion {
                                    break u32::try_from(bytes / UNIT_BYTES).unwrap();
                                }
                            } else {
                                assert!(
                                    pair.wait(
                                        storage::Interest::RECORDS,
                                        seen,
                                        Some(Duration::from_secs(5)),
                                    )
                                    .unwrap()
                                );
                            }
                        };
                        *cur = reached;
                        let _ = reply.send(crate::scheduler::Bounded::Reached(reached));
                    }
                    _ => {}
                }
            }
            pair
        });

        let switch_host = Mutex::new(super::reclaim::ReclaimState::default());

        // Reclaim #1 (1 segment = 16 units): must return `kv_rw`'s 2 borrowed RO handles via
        // `Bound(kv_rw)` + `ParkDualSegments(kv_rw, 2)`, then release 1 parked handle (segment 3) with
        // `bounded_mapped = 2` and ZERO `Bound(kv_ro)` / ZERO mapped unmap!
        super::reclaim::reclaim_gpu(
            background,
            std::slice::from_ref(&tx),
            &head,
            &binding,
            &switch_host,
            &config,
            (gpu, u64::from(SEGMENT_UNITS) * UNIT_BYTES),
        )
        .unwrap();
        {
            let p = peer_pool.lock().unwrap();
            assert_eq!(p.ro_held(), 2, "Reclaim #1 must not unmap live ro_slots");
            assert_eq!(
                p.rw_held(),
                2,
                "Reclaim #1 must park 2 borrowed handles from kv_rw"
            );
            assert_eq!(
                p.free_held(),
                1,
                "1 borrowed handle remains parked in free_slots"
            );
            assert_eq!(p.owned_count(Subregion::Immutable), 3);
        }
        assert_eq!(
            head.session().unwrap().1.segments[1].len(),
            3,
            "Storage Server kv_ro table must shrink contiguously from 4 to 3"
        );
        assert!(
            bound_log
                .lock()
                .unwrap()
                .iter()
                .all(|&(region, _)| region == rw_num),
            "Reclaim #1 must only bound kv_rw (to return borrowed handles) and never bound kv_ro"
        );

        // Reclaim #2 (2 segments = 32 units): harvests the 1 remaining parked handle first (zero
        // eviction), then bounds `kv_ro` down to 1 mapped segment (`15` unreserved units) and detaches
        // `ro_slots[1..2]` with `bounded_mapped = 1`!
        super::reclaim::reclaim_gpu(
            background,
            std::slice::from_ref(&tx),
            &head,
            &binding,
            &switch_host,
            &config,
            (gpu, u64::from(2 * SEGMENT_UNITS) * UNIT_BYTES),
        )
        .unwrap();
        {
            let p = peer_pool.lock().unwrap();
            assert_eq!(p.ro_held(), 1);
            assert_eq!(p.rw_held(), 2);
            assert_eq!(p.free_held(), 0);
            assert_eq!(p.owned_count(Subregion::Immutable), 1);
            assert_eq!(p.owned_count(Subregion::Mutable), 2);
            assert_eq!(
                p.ro_slots().iter().map(|h| h.handle_id).collect::<Vec<_>>(),
                vec![0]
            );
        }
        assert_eq!(
            head.session().unwrap().1.segments[1].len(),
            1,
            "Storage Server kv_ro table must keep contiguous segment 0"
        );

        drop(tx);
        let _pair = handler.join().unwrap();
        drop(binding);
        remote.close();
        let ops = peer_thread.join().unwrap();
        assert!(
            ops.iter().any(|op| matches!(
                op,
                DataOperation::ParkDualSegments {
                    region,
                    count: 2,
                    ..
                } if *region == rw_num
            )),
            "expected ParkDualSegments(kv_rw, 2) before Detach(kv_ro), got {ops:?}"
        );
        assert!(
            ops.iter().any(|op| matches!(
                op,
                DataOperation::ReleaseSegments {
                    region,
                    from: 3,
                    bounded_mapped: Some(2),
                    ..
                } if *region == ro_num
            )),
            "expected parked-only ReleaseSegments(kv_ro, from=3, bounded_mapped=Some(2)), got {ops:?}"
        );
        assert!(
            ops.iter().any(|op| matches!(
                op,
                DataOperation::ReleaseSegments {
                    region,
                    from: 1,
                    bounded_mapped: Some(1),
                    ..
                } if *region == ro_num
            )),
            "expected bounded mapped ReleaseSegments(kv_ro, from=1, bounded_mapped=Some(1)), got {ops:?}"
        );
    })
}

/// Regression test (Defect U, engine side): an engine whose KV region ranks live exclusively on
/// `gpu_owned` must ignore an `Event::Reclaim` for foreign `gpu_foreign` without touching
/// `ReclaimState::active_gpus` or reporting `exhausted = true` to the Storage Server, while
/// still reporting `exhausted = true` for `gpu_owned` when no releasable segments past segment 0
/// remain.
#[test]
fn reclaim_ignores_foreign_gpu_without_reporting_exhausted_while_reporting_owned_gpu_exhausted() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::time::Duration;

        use crate::executor::messages::{
            DataOperation, FromPeer, MainProcessRequest, MainProcessResponse, OperatedReply, ToPeer,
        };
        use crate::executor::peers::{Liveness, Remote, accept, register};

        let server = StorageServer::start();
        let gpu_owned = [0x31_u8; 16];
        let gpu_foreign = [0x32_u8; 16];
        let limit = 1000;
        let claim1 = server.claim(1);
        let claim2 = server.claim(2);

        // Connect this engine's head (`epoch=1, generation=1`) and worker (`generation=1`) on
        // `gpu_owned` with ONLY segment 0 (no releasable tail past segment 0), plus a sibling replica
        // (`epoch=1, generation=2`) on `gpu_foreign`.
        let mut owned_layout = layout(1);
        owned_layout.regions[0].segments.truncate(1);
        let client = head(&server, 1);
        let _pairs = client.open(owned_layout).unwrap();
        let head = client;

        let mut owned_worker = storage::Client::connect(
            &server.socket,
            storage::Role::Worker {
                scope: storage::Scope {
                    deployment: DEPLOYMENT.to_owned(),
                    group: "model-0".to_owned(),
                    rank: 0,
                },
                generation: 1,
                claim: storage::Claim(claim1),
                epoch: 1,
            },
        )
        .unwrap();
        owned_worker
            .reserve(
                gpu_owned,
                2000,
                Some(limit),
                vec![(storage::StorageTag::Private, 800)],
            )
            .unwrap();

        let mut foreign_head = storage::Client::connect(
            &server.socket,
            storage::Role::Head {
                deployment: DEPLOYMENT.to_owned(),
                epoch: 1,
                generation: 2,
                claim: Some(storage::Claim(claim1)),
            },
        )
        .unwrap();
        let mut foreign_worker = storage::Client::connect(
            &server.socket,
            storage::Role::Worker {
                scope: storage::Scope {
                    deployment: DEPLOYMENT.to_owned(),
                    group: "model-1".to_owned(),
                    rank: 0,
                },
                generation: 2,
                claim: storage::Claim(claim1),
                epoch: 1,
            },
        )
        .unwrap();
        foreign_worker
            .reserve(
                gpu_foreign,
                2000,
                Some(limit),
                vec![(storage::StorageTag::Private, 800)],
            )
            .unwrap();

        // Mock peer rank serving ONLY `gpu_owned`, with only segment 0 (no releasable tail).
        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();
        let peer_thread = std::thread::spawn(move || {
            let mut channel = register(&address, 1, 1, LONG).unwrap();
            let mut queried_info = Vec::new();
            let mut reported_reclaimed = Vec::new();
            loop {
                let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                    continue;
                };
                match request {
                    MainProcessRequest::Data { operation } => {
                        let reply = match &operation {
                            DataOperation::DeviceRooms { .. } => {
                                OperatedReply::DeviceRooms(vec![(
                                    gpu_owned,
                                    crate::process::topology::binding::Room {
                                        quota: limit,
                                        free: 200,
                                        elsewhere: 0,
                                        quota_deficit: 0,
                                    },
                                    256,
                                )])
                            }
                            DataOperation::SegmentTables { .. } => {
                                OperatedReply::Tables(vec![Some(
                                    crate::storage::pool::info::CacheTable {
                                        segments: vec![crate::storage::pool::info::CacheSegment {
                                            epoch: 1,
                                            ordinal: 0,
                                            units: 4,
                                        }],
                                        held: 1,
                                        mapped: 1,
                                    },
                                )])
                            }
                            DataOperation::ReclaimGpuInfo { gpu } => {
                                queried_info.push(*gpu);
                                OperatedReply::ReclaimGpuInfo(
                                    crate::storage::client::ReclaimGpuInfo::default(),
                                )
                            }
                            DataOperation::ReportReclaimed { gpu, exhausted } => {
                                reported_reclaimed.push((*gpu, *exhausted));
                                OperatedReply::Unit
                            }
                            other => panic!("unexpected peer op: {other:?}"),
                        };
                        channel
                            .deliver(&FromPeer {
                                id,
                                response: MainProcessResponse::Operated { reply },
                            })
                            .unwrap();
                    }
                    MainProcessRequest::Close => break,
                    other => panic!("unexpected peer request: {other:?}"),
                }
            }
            (queried_info, reported_reclaimed)
        });

        let (_, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
        let remote = Remote::spawn(1, channel, Liveness::new(Arc::new(|| {}))).unwrap();
        let config = testkit::serving::launch().engine_config;
        let binding = WeightBinding::new(
            Vec::new(),
            Target::of(&config, BTreeMap::new()),
            vec![(vec![GROUP], Arc::clone(&remote))],
        );
        let switch_host = Mutex::new(super::reclaim::ReclaimState::default());

        // Queue an epoch-2 admission on `gpu_foreign` so any erroneous `reclaimed(gpu_foreign, true)`
        // would be observable both via `active_gpus` and via `target_foreign` failing.
        let socket_foreign = server.socket.clone();
        let target_foreign = std::thread::spawn(move || {
            let mut w = storage::Client::connect(
                &socket_foreign,
                storage::Role::Worker {
                    scope: storage::Scope {
                        deployment: DEPLOYMENT.to_owned(),
                        group: "model-1".to_owned(),
                        rank: 0,
                    },
                    generation: 3,
                    claim: storage::Claim(claim2),
                    epoch: 2,
                },
            )
            .unwrap();
            w.reserve(
                gpu_foreign,
                2000,
                Some(limit),
                vec![(storage::StorageTag::Private, 400)],
            )
        });
        let deadline = std::time::Instant::now() + LONG;
        let ev = match foreign_head.wait_next_event(None, Some(deadline)).unwrap() {
            storage::client::Wait::Done((ev, _)) => ev,
            other => panic!("expected Event::Reclaim for gpu_foreign, got {other:?}"),
        };
        assert_eq!(
            ev,
            storage::protocol::Event::Reclaim {
                gpu: gpu_foreign,
                bytes: 200,
            }
        );

        // 1. Invoking reclaim on this `gpu_owned`-only engine for `gpu_foreign` must be a clean no-op:
        //    `target_foreign` stays queued and no `ReclaimGpuInfo`/`ReportReclaimed` is issued.
        super::reclaim::reclaim_gpu(
            background,
            &[],
            &head,
            &binding,
            &switch_host,
            &config,
            (gpu_foreign, 200),
        )
        .unwrap();
        assert!(
            !target_foreign.is_finished(),
            "foreign GPU reclaim must not report exhausted or abort sibling epoch-2 admission"
        );

        // 2. Invoking reclaim for `gpu_owned` (which has only segment 0) MUST still report exhausted.
        let socket_owned = server.socket.clone();
        let target_owned = std::thread::spawn(move || {
            let mut w = storage::Client::connect(
                &socket_owned,
                storage::Role::Worker {
                    scope: storage::Scope {
                        deployment: DEPLOYMENT.to_owned(),
                        group: "model-0".to_owned(),
                        rank: 0,
                    },
                    generation: 4,
                    claim: storage::Claim(claim2),
                    epoch: 2,
                },
            )
            .unwrap();
            w.reserve(
                gpu_owned,
                2000,
                Some(limit),
                vec![(storage::StorageTag::Private, 400)],
            )
        });
        std::thread::sleep(Duration::from_millis(50));
        super::reclaim::reclaim_gpu(
            background,
            &[],
            &head,
            &binding,
            &switch_host,
            &config,
            (gpu_owned, 200),
        )
        .unwrap();

        // Release foreign_worker so `target_foreign` finishes cleanly and confirm `peer_thread` saw
        // `ReclaimGpuInfo(gpu_owned)` and `ReportReclaimed(gpu_owned, true)` and never `gpu_foreign`.
        foreign_worker
            .reserve(
                gpu_foreign,
                2000,
                Some(limit),
                vec![(storage::StorageTag::Private, 600)],
            )
            .unwrap();
        target_foreign.join().unwrap().unwrap();

        // `binding` has no local ranks and 1 remote, so `report_reclaimed(gpu_owned, true)` routed to
        // the peer; expire `target_owned` cleanly before joining.
        let mut daemon = storage::Client::connect(
            &server.socket,
            storage::Role::Head {
                deployment: DEPLOYMENT.to_owned(),
                epoch: 0,
                generation: 0,
                claim: None,
            },
        )
        .unwrap();
        let _ = daemon.expire_pending(DEPLOYMENT.to_owned(), 2);
        let _ = target_owned.join();

        drop(binding);
        remote.close();
        let (queried_info, reported) = peer_thread.join().unwrap();
        assert_eq!(
            queried_info,
            vec![gpu_owned],
            "expected ReclaimGpuInfo ONLY for gpu_owned and never for gpu_foreign"
        );
        assert_eq!(
            reported,
            vec![(gpu_owned, true)],
            "expected exhausted report ONLY for gpu_owned and never for gpu_foreign"
        );
    })
}

/// When writable `kv_rw` holds borrowed `kv_ro` handles at or below its live `running_reach`,
/// a reclaim pass never bounds `kv_rw` (`NoStarveWriteArena`), and since only running requests
/// hold what is left, it ends at once as exhausted: the Storage Server refuses the demand with the
/// exact shortfall instead of asking the head again while decode goes on.
#[test]
fn reclaim_defers_without_bounding_writable_peer_when_running_reach_covers_borrowed_handles() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use hlse_core::dual_pool::{
            DualPool, DualPoolInput, MigrateDir, RetireKind, SlotHandle, Subregion,
        };
        use hlse_core::machine::Machine;

        use crate::executor::messages::{
            DataOperation, FromPeer, MainProcessRequest, MainProcessResponse, OperatedReply, ToPeer,
        };
        use crate::executor::peers::{Liveness, Remote, accept, register};
        use crate::storage::pool::info::DualLayout;

        let server = StorageServer::start();
        let client = head(&server, 1);
        let layout = two_region_dual_open(1);
        let mut pairs = client.open(layout).unwrap();
        let _pair = pairs.remove(0);
        // Open a second live session sharing `kv_ro` (`ro_sessions == 2`) so `ExpandSingleSession`
        // forbids `Rehome` and `NoStarveWriteArena` must defer promptly without bounding `kv_rw`.
        let peer_client = head(&server, 2);
        let mut peer_layout = two_region_dual_open(2);
        peer_layout.regions[0].name = "kv rw 2".to_owned();
        peer_layout.regions[0].space = "kv rw 2".to_owned();
        peer_layout.regions[1].segments.clear();
        let _peer_pairs = peer_client.open(peer_layout).unwrap();
        let (_, opened) = client.session().unwrap();
        let rw_num = opened.regions[0].0;
        let ro_num = opened.regions[1].0;
        let head = client;
        let config = testkit::serving::launch().engine_config;
        let gpu = [0x91_u8; 16];

        // Seed `[RW(100), RW(101), RO(3), RO(2), RW(102), RW(103)]` in `rw_slots`:
        // `peer_borrowed(Immutable) = 2`, `peer_borrowed_floor(Immutable) = 2`, `rw_held = 6`.
        let mut pool = DualPool::new(12);
        for id in 0..4u64 {
            pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Immutable,
                handle: SlotHandle {
                    handle_id: id,
                    owner: Subregion::Immutable,
                    column: 0,
                },
            });
            while pool.next().is_some() {}
        }
        for id in 100..102u64 {
            pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Mutable,
                handle: SlotHandle {
                    handle_id: id,
                    owner: Subregion::Mutable,
                    column: 3,
                },
            });
            while pool.next().is_some() {}
        }
        pool.take(DualPoolInput::BeginRetire {
            kind: RetireKind::Migrate(MigrateDir::RoToRw),
            count: 2,
        });
        while pool.next().is_some() {}
        pool.take(DualPoolInput::ObserveLeaseDrain);
        pool.take(DualPoolInput::ObservePublishDrain);
        pool.take(DualPoolInput::CompleteRetire);
        while pool.next().is_some() {}
        for id in 102..104u64 {
            pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Mutable,
                handle: SlotHandle {
                    handle_id: id,
                    owner: Subregion::Mutable,
                    column: 3,
                },
            });
            while pool.next().is_some() {}
        }
        assert_eq!(pool.rw_held(), 6);
        assert_eq!(pool.borrowed_by_peer(Subregion::Immutable), 2);
        assert_eq!(pool.peer_borrowed_floor(Subregion::Immutable), 2);

        let peer_pool = Arc::new(Mutex::new(pool));
        let peer_pool_bg = Arc::clone(&peer_pool);
        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();
        let peer_thread = std::thread::spawn(move || {
            let mut channel = register(&address, 1, 1, LONG).unwrap();
            let mut ops = Vec::new();
            loop {
                let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                    continue;
                };
                match request {
                    MainProcessRequest::Data { operation } => {
                        let reply = {
                            let p = peer_pool_bg.lock().unwrap();
                            match &operation {
                                DataOperation::DeviceRooms { .. } => {
                                    OperatedReply::DeviceRooms(vec![(
                                        gpu,
                                        crate::process::topology::binding::Room {
                                            quota: 1 << 30,
                                            free: 1 << 30,
                                            elsewhere: 0,
                                            quota_deficit: 0,
                                        },
                                        UNIT_BYTES,
                                    )])
                                }
                                DataOperation::SegmentTables { region, .. } => {
                                    let sub = if *region == ro_num {
                                        Subregion::Immutable
                                    } else {
                                        Subregion::Mutable
                                    };
                                    let owned = p.owned_count(sub) as u32;
                                    let mapped = match sub {
                                        Subregion::Immutable => (p.ro_held() as u32).min(owned),
                                        Subregion::Mutable => (p.rw_held() as u32).min(owned),
                                    };
                                    let segments = (0..owned)
                                        .map(|ord| crate::storage::pool::info::CacheSegment {
                                            epoch: 1,
                                            ordinal: ord,
                                            units: SEGMENT_UNITS,
                                        })
                                        .collect();
                                    OperatedReply::Tables(vec![Some(
                                        crate::storage::pool::info::CacheTable {
                                            segments,
                                            held: owned,
                                            mapped,
                                        },
                                    )])
                                }
                                DataOperation::DualLayout { region, .. } => {
                                    let (sub, peer_sub, peer_region, mapped, peer_mapped) =
                                        if *region == ro_num {
                                            (
                                                Subregion::Immutable,
                                                Subregion::Mutable,
                                                rw_num,
                                                p.ro_held() as u32,
                                                p.rw_held() as u32,
                                            )
                                        } else {
                                            (
                                                Subregion::Mutable,
                                                Subregion::Immutable,
                                                ro_num,
                                                p.rw_held() as u32,
                                                p.ro_held() as u32,
                                            )
                                        };
                                    let (borrowed_slots, aliases) = p.relocation_plan(peer_sub);
                                    OperatedReply::DualLayout(Some(DualLayout {
                                        peer_region,
                                        mapped,
                                        peer_mapped,
                                        peer_borrowed: p.borrowed_by_peer(sub) as u32,
                                        peer_borrowed_floor: p.peer_borrowed_floor(sub) as u32,
                                        peer_borrowed_slots: borrowed_slots
                                            .into_iter()
                                            .map(|s| s as u32)
                                            .collect(),
                                        peer_relocation_aliases: aliases
                                            .into_iter()
                                            .map(|(s, d)| (s as u32, d as u32))
                                            .collect(),
                                        parked_owned: p.parked_owned(sub) as u32,
                                        peer_parked_owned: p.parked_owned(peer_sub) as u32,
                                        borrowed_tail: p.borrowed_tail_count(sub) as u32,
                                        owned: p.owned_count(sub) as u32,
                                        seg_units: SEGMENT_UNITS,
                                    }))
                                }
                                DataOperation::ReclaimGpuInfo { .. } => {
                                    OperatedReply::ReclaimGpuInfo(
                                        crate::storage::client::ReclaimGpuInfo::default(),
                                    )
                                }
                                DataOperation::ReportReclaimed { .. } => OperatedReply::Unit,
                                other => {
                                    panic!(
                                        "unexpected peer operation while held writable: {other:?}"
                                    )
                                }
                            }
                        };
                        ops.push(operation);
                        channel
                            .deliver(&FromPeer {
                                id,
                                response: MainProcessResponse::Operated { reply },
                            })
                            .unwrap();
                    }
                    MainProcessRequest::Close => return ops,
                    other => panic!("unexpected peer request: {other:?}"),
                }
            }
        });

        let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
        let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
        let binding = WeightBinding::new(
            Vec::new(),
            Target::of(&config, BTreeMap::new()),
            vec![(vec![GROUP], Arc::clone(&remote))],
        );

        // Mock scheduler: active decode holds `running_reach = 3 * SEGMENT_UNITS - 1` on `kv_rw`,
        // covering borrowed RO handle at slot 2 (`target_peer_units = 2 * SEGMENT_UNITS - 1`).
        let (tx, rx) = crossbeam_channel::unbounded::<Message>();
        let bound_log = Arc::new(Mutex::new(Vec::<(u8, u32)>::new()));
        let bound_log_bg = Arc::clone(&bound_log);
        let handler = std::thread::spawn(move || {
            while let Ok(msg) = rx.recv() {
                match msg {
                    Message::InspectTail(region, _, reply) => {
                        let (reach, running_reach, past_running) = if region == rw_num {
                            let r = 3 * SEGMENT_UNITS - 1;
                            (r, r, 1)
                        } else {
                            (SEGMENT_UNITS, 0, 0)
                        };
                        let _ = reply.send(crate::scheduler::TailState {
                            reach,
                            running_reach,
                            past_unowned: 0,
                            past_running,
                            pending_demand: 0,
                        });
                    }
                    Message::DemoteUnheld(_, _, _, reply) => {
                        let _ = reply.send(crate::scheduler::DemotedUnheld::default());
                    }
                    Message::Bound(region, kept, _, _, reply) => {
                        bound_log_bg.lock().unwrap().push((region, kept));
                        let _ = reply.send(crate::scheduler::Bounded::Held {
                            units: 6 * SEGMENT_UNITS - 1,
                            reach: 3 * SEGMENT_UNITS - 1,
                            requests: 1,
                            lends: 0,
                        });
                    }
                    _ => {}
                }
            }
        });

        let switch_host = Mutex::new(super::reclaim::ReclaimState::default());
        super::reclaim::reclaim_gpu(
            background,
            std::slice::from_ref(&tx),
            &head,
            &binding,
            &switch_host,
            &config,
            (gpu, u64::from(2 * SEGMENT_UNITS) * UNIT_BYTES),
        )
        .unwrap();

        assert!(
            bound_log.lock().unwrap().is_empty(),
            "must not issue Message::Bound on writable kv_rw below running_reach, got {:?}",
            bound_log.lock().unwrap()
        );
        {
            let p = peer_pool.lock().unwrap();
            assert_eq!(p.rw_held(), 6);
            assert_eq!(p.ro_held(), 2);
            assert_eq!(p.free_held(), 0);
            assert_eq!(p.borrowed_by_peer(Subregion::Immutable), 2);
        }

        drop(tx);
        handler.join().unwrap();
        drop(binding);
        remote.close();
        let ops = peer_thread.join().unwrap();
        assert!(
            ops.iter().any(|op| matches!(
                op,
                DataOperation::ReportReclaimed {
                    gpu: reported_gpu,
                    exhausted: true,
                } if *reported_gpu == gpu
            )),
            "expected exhausted ReportReclaimed(gpu, true), got {ops:?}"
        );
    })
}

/// Regression test (Bug X-3): when `kv_rw` has its own handles stacked above buried borrowed
/// `kv_ro` handles (`[RW, RW, RO, RO, RW, RW]`) and `running_reach` lies strictly below
/// `peer_borrowed_floor`, switch reclaim must:
/// 1. park down to `peer_borrowed_floor` in a SINGLE `ParkDualSegments` pass (`count = 4`),
/// 2. immediately restore the `2` unintended parked `kv_rw`-owned handles via owner-first
///    `MapFreeSegments` + `Message::Resize` without re-borrowing any `kv_ro` handle, and
/// 3. detach the `2` parked `kv_ro` handles with zero `Message::Bound(kv_ro)` / zero eviction.
#[test]
fn reclaim_clears_buried_peer_borrowed_handles_in_one_pass_and_restores_writable_headroom() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::time::Duration;

        use hlse_core::dual_pool::{
            DualPool, DualPoolInput, DualPoolOutput, MigrateDir, RetireKind, SlotHandle, Subregion,
        };
        use hlse_core::machine::Machine;

        use crate::executor::messages::{
            DataOperation, FromPeer, MainProcessRequest, MainProcessResponse, OperatedReply, ToPeer,
        };
        use crate::executor::peers::{Liveness, Remote, accept, register};
        use crate::storage::pool::info::DualLayout;

        let server = StorageServer::start();
        let client = head(&server, 1);
        let layout = two_region_dual_open(1);
        let mut pairs = client.open(layout).unwrap();
        let mut pair = pairs.remove(0);
        let (_, opened) = client.session().unwrap();
        let rw_num = opened.regions[0].0;
        let ro_num = opened.regions[1].0;
        let head = client;
        let config = testkit::serving::launch().engine_config;
        let gpu = [0x92_u8; 16];

        // Seed `[RW(100), RW(101), RO(3), RO(2), RW(102), RW(103)]` in `rw_slots`,
        // `ro_slots = [RO(0), RO(1)]`.
        let mut pool = DualPool::new(12);
        for id in 0..4u64 {
            pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Immutable,
                handle: SlotHandle {
                    handle_id: id,
                    owner: Subregion::Immutable,
                    column: 0,
                },
            });
            while pool.next().is_some() {}
        }
        for id in 100..102u64 {
            pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Mutable,
                handle: SlotHandle {
                    handle_id: id,
                    owner: Subregion::Mutable,
                    column: 3,
                },
            });
            while pool.next().is_some() {}
        }
        pool.take(DualPoolInput::BeginRetire {
            kind: RetireKind::Migrate(MigrateDir::RoToRw),
            count: 2,
        });
        while pool.next().is_some() {}
        pool.take(DualPoolInput::ObserveLeaseDrain);
        pool.take(DualPoolInput::ObservePublishDrain);
        pool.take(DualPoolInput::CompleteRetire);
        while pool.next().is_some() {}
        for id in 102..104u64 {
            pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Mutable,
                handle: SlotHandle {
                    handle_id: id,
                    owner: Subregion::Mutable,
                    column: 3,
                },
            });
            while pool.next().is_some() {}
        }
        assert_eq!(pool.rw_held(), 6);
        assert_eq!(pool.ro_held(), 2);
        assert_eq!(pool.borrowed_by_peer(Subregion::Immutable), 2);
        assert_eq!(pool.peer_borrowed_floor(Subregion::Immutable), 2);

        let peer_pool = Arc::new(Mutex::new(pool));
        let peer_pool_bg = Arc::clone(&peer_pool);
        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();
        let peer_thread = std::thread::spawn(move || {
            let mut channel = register(&address, 1, 1, LONG).unwrap();
            let mut ops = Vec::new();
            loop {
                let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                    continue;
                };
                match request {
                    MainProcessRequest::Data { operation } => {
                        let reply = {
                            let mut p = peer_pool_bg.lock().unwrap();
                            match &operation {
                                DataOperation::DeviceRooms { .. } => {
                                    OperatedReply::DeviceRooms(vec![(
                                        gpu,
                                        crate::process::topology::binding::Room {
                                            quota: 1 << 30,
                                            free: 1 << 30,
                                            elsewhere: 0,
                                            quota_deficit: 0,
                                        },
                                        UNIT_BYTES,
                                    )])
                                }
                                DataOperation::SegmentTables { region, .. } => {
                                    let sub = if *region == ro_num {
                                        Subregion::Immutable
                                    } else {
                                        Subregion::Mutable
                                    };
                                    let owned = p.owned_count(sub) as u32;
                                    let mapped = match sub {
                                        Subregion::Immutable => (p.ro_held() as u32).min(owned),
                                        Subregion::Mutable => (p.rw_held() as u32).min(owned),
                                    };
                                    let segments = (0..owned)
                                        .map(|ord| crate::storage::pool::info::CacheSegment {
                                            epoch: 1,
                                            ordinal: ord,
                                            units: SEGMENT_UNITS,
                                        })
                                        .collect();
                                    OperatedReply::Tables(vec![Some(
                                        crate::storage::pool::info::CacheTable {
                                            segments,
                                            held: owned,
                                            mapped,
                                        },
                                    )])
                                }
                                DataOperation::DualPoolUnits { .. } => {
                                    OperatedReply::DualPool(Some((
                                        (p.ro_held() as u32) * SEGMENT_UNITS,
                                        (p.rw_held() as u32) * SEGMENT_UNITS,
                                        (p.free_held() as u32) * SEGMENT_UNITS,
                                        SEGMENT_UNITS,
                                    )))
                                }
                                DataOperation::DualLayout { region, .. } => {
                                    let (sub, peer_sub, peer_region, mapped, peer_mapped) =
                                        if *region == ro_num {
                                            (
                                                Subregion::Immutable,
                                                Subregion::Mutable,
                                                rw_num,
                                                p.ro_held() as u32,
                                                p.rw_held() as u32,
                                            )
                                        } else {
                                            (
                                                Subregion::Mutable,
                                                Subregion::Immutable,
                                                ro_num,
                                                p.rw_held() as u32,
                                                p.ro_held() as u32,
                                            )
                                        };
                                    let (borrowed_slots, aliases) = p.relocation_plan(peer_sub);
                                    OperatedReply::DualLayout(Some(DualLayout {
                                        peer_region,
                                        mapped,
                                        peer_mapped,
                                        peer_borrowed: p.borrowed_by_peer(sub) as u32,
                                        peer_borrowed_floor: p.peer_borrowed_floor(sub) as u32,
                                        peer_borrowed_slots: borrowed_slots
                                            .into_iter()
                                            .map(|s| s as u32)
                                            .collect(),
                                        peer_relocation_aliases: aliases
                                            .into_iter()
                                            .map(|(s, d)| (s as u32, d as u32))
                                            .collect(),
                                        parked_owned: p.parked_owned(sub) as u32,
                                        peer_parked_owned: p.parked_owned(peer_sub) as u32,
                                        borrowed_tail: p.borrowed_tail_count(sub) as u32,
                                        owned: p.owned_count(sub) as u32,
                                        seg_units: SEGMENT_UNITS,
                                    }))
                                }
                                DataOperation::ParkDualSegments { region, count, .. } => {
                                    let sub = if *region == ro_num {
                                        Subregion::Immutable
                                    } else {
                                        Subregion::Mutable
                                    };
                                    p.take(DualPoolInput::BeginRetire {
                                        kind: RetireKind::Park(sub),
                                        count: *count as usize,
                                    });
                                    while p.next().is_some() {}
                                    p.take(DualPoolInput::ObserveLeaseDrain);
                                    if sub == Subregion::Immutable {
                                        p.take(DualPoolInput::ObservePublishDrain);
                                    }
                                    p.take(DualPoolInput::CompleteRetire);
                                    while let Some(out) = p.next() {
                                        assert!(
                                            !matches!(out, DualPoolOutput::Refused { .. }),
                                            "ParkDualSegments unexpectedly refused: {out:?}"
                                        );
                                    }
                                    OperatedReply::DualPool(Some((
                                        (p.ro_held() as u32) * SEGMENT_UNITS,
                                        (p.rw_held() as u32) * SEGMENT_UNITS,
                                        (p.free_held() as u32) * SEGMENT_UNITS,
                                        SEGMENT_UNITS,
                                    )))
                                }
                                DataOperation::MapFreeSegments { region, count, .. } => {
                                    let target = if *region == ro_num {
                                        Subregion::Immutable
                                    } else {
                                        Subregion::Mutable
                                    };
                                    p.take(DualPoolInput::MapFree {
                                        target,
                                        count: *count as usize,
                                    });
                                    let out = p.next().expect("MapFree must emit output");
                                    let mapped = match out {
                                        DualPoolOutput::MapFree { count, .. } => count as u32,
                                        other => {
                                            panic!(
                                                "MapFreeSegments unexpectedly refused: {other:?}"
                                            )
                                        }
                                    };
                                    OperatedReply::MappedFree {
                                        pool: Some((
                                            (p.ro_held() as u32) * SEGMENT_UNITS,
                                            (p.rw_held() as u32) * SEGMENT_UNITS,
                                            (p.free_held() as u32) * SEGMENT_UNITS,
                                            SEGMENT_UNITS,
                                        )),
                                        mapped,
                                    }
                                }
                                DataOperation::ReleaseSegments {
                                    region,
                                    from,
                                    bounded_mapped,
                                    ..
                                } => {
                                    let sub = if *region == ro_num {
                                        Subregion::Immutable
                                    } else {
                                        Subregion::Mutable
                                    };
                                    let bounded = bounded_mapped.unwrap_or(*from) as usize;
                                    p.take(DualPoolInput::Detach {
                                        subregion: sub,
                                        keep_owned: *from as usize,
                                        bounded_mapped: bounded,
                                        lease_drained: true,
                                        publish_drained: true,
                                    });
                                    let out = p.next().expect("Detach must emit output");
                                    assert!(
                                        matches!(out, DualPoolOutput::Detached { .. }),
                                        "DualPool::detach refused ({operation:?}): {out:?}"
                                    );
                                    OperatedReply::Devices(vec![0])
                                }
                                DataOperation::Places { .. } => OperatedReply::Places(Vec::new()),
                                DataOperation::ReclaimGpuInfo { .. } => {
                                    OperatedReply::ReclaimGpuInfo(
                                        crate::storage::client::ReclaimGpuInfo::default(),
                                    )
                                }
                                DataOperation::ReportReclaimed { .. } => OperatedReply::Unit,
                                other => panic!("unexpected peer operation: {other:?}"),
                            }
                        };
                        ops.push(operation);
                        channel
                            .deliver(&FromPeer {
                                id,
                                response: MainProcessResponse::Operated { reply },
                            })
                            .unwrap();
                    }
                    MainProcessRequest::Close => return ops,
                    other => panic!("unexpected peer request: {other:?}"),
                }
            }
        });

        let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
        let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
        let binding = WeightBinding::new(
            Vec::new(),
            Target::of(&config, BTreeMap::new()),
            vec![(vec![GROUP], Arc::clone(&remote))],
        );

        // Sync Storage Server BufferPool for `kv_ro` down to its post-migration mapped extent (2 segs).
        {
            let mut setup_rec = Vec::new();
            runtime::Request::SetTarget {
                arena: u32::from(ro_num),
                bytes: u64::from(2 * SEGMENT_UNITS - 1) * UNIT_BYTES,
            }
            .encode(runtime::RequestId(1), &mut setup_rec);
            assert!(pair.submit(&setup_rec).unwrap());
            loop {
                let seen = pair.signals();
                setup_rec.clear();
                if pair.next_completion(&mut setup_rec).unwrap() {
                    let (_, completion) = runtime::Completion::decode(&setup_rec).unwrap();
                    if matches!(completion, runtime::Completion::Resized { .. }) {
                        break;
                    }
                } else {
                    assert!(
                        pair.wait(
                            storage::Interest::RECORDS,
                            seen,
                            Some(Duration::from_secs(5)),
                        )
                        .unwrap()
                    );
                }
            }
        }

        let (tx, rx) = crossbeam_channel::unbounded::<Message>();
        let bound_log = Arc::new(Mutex::new(Vec::<(u8, u32)>::new()));
        let bound_log_bg = Arc::clone(&bound_log);
        let resize_log = Arc::new(Mutex::new(Vec::<(u8, u32)>::new()));
        let resize_log_bg = Arc::clone(&resize_log);
        let handler = std::thread::spawn(move || {
            let mut next_id = 2_u64;
            let mut record = Vec::new();
            let mut ro_units = 2 * SEGMENT_UNITS - 1;
            let mut rw_units = 4 * SEGMENT_UNITS - 1;
            let submit_resize = |pair: &mut storage::QueuePair,
                                 next_id: &mut u64,
                                 record: &mut Vec<u8>,
                                 region: u8,
                                 target: u32|
             -> u32 {
                record.clear();
                runtime::Request::SetTarget {
                    arena: u32::from(region),
                    bytes: u64::from(target) * UNIT_BYTES,
                }
                .encode(runtime::RequestId(*next_id), record);
                *next_id += 1;
                assert!(pair.submit(record).unwrap());
                loop {
                    let seen = pair.signals();
                    record.clear();
                    if pair.next_completion(record).unwrap() {
                        let (_, completion) = runtime::Completion::decode(record).unwrap();
                        if let runtime::Completion::Resized { bytes } = completion {
                            break u32::try_from(bytes / UNIT_BYTES).unwrap();
                        }
                    } else {
                        assert!(
                            pair.wait(
                                storage::Interest::RECORDS,
                                seen,
                                Some(Duration::from_secs(5)),
                            )
                            .unwrap()
                        );
                    }
                }
            };
            while let Ok(msg) = rx.recv() {
                match msg {
                    Message::InspectTail(region, _, reply) => {
                        // `kv_rw` has live `running_reach` strictly below `peer_borrowed_floor = 2`
                        // (`15 < 31` units), so parking down to slot 2 preserves writable headroom.
                        let (reach, running_reach) = if region == rw_num {
                            (SEGMENT_UNITS - 1, SEGMENT_UNITS - 1)
                        } else {
                            (ro_units.saturating_sub(SEGMENT_UNITS), 0)
                        };
                        let _ = reply.send(crate::scheduler::TailState {
                            reach,
                            running_reach,
                            past_unowned: 0,
                            past_running: 0,
                            pending_demand: 0,
                        });
                    }
                    Message::DemoteUnheld(_, _, _, reply) => {
                        let _ = reply.send(crate::scheduler::DemotedUnheld::default());
                    }
                    Message::Bound(region, kept, _, _, reply) => {
                        bound_log_bg.lock().unwrap().push((region, kept));
                        let cur = if region == ro_num {
                            &mut ro_units
                        } else {
                            &mut rw_units
                        };
                        let target = (*cur).min(kept);
                        let reached =
                            submit_resize(&mut pair, &mut next_id, &mut record, region, target);
                        *cur = reached;
                        let _ = reply.send(crate::scheduler::Bounded::Reached(reached));
                    }
                    Message::Resize(region, units, reply) => {
                        resize_log_bg.lock().unwrap().push((region, units));
                        let cur = if region == ro_num {
                            &mut ro_units
                        } else {
                            &mut rw_units
                        };
                        let reached =
                            submit_resize(&mut pair, &mut next_id, &mut record, region, units);
                        *cur = reached;
                        let _ = reply.send(reached);
                    }
                    _ => {}
                }
            }
            pair
        });

        let switch_host = Mutex::new(super::reclaim::ReclaimState::default());
        super::reclaim::reclaim_gpu(
            background,
            std::slice::from_ref(&tx),
            &head,
            &binding,
            &switch_host,
            &config,
            (gpu, u64::from(2 * SEGMENT_UNITS) * UNIT_BYTES),
        )
        .unwrap();

        {
            let p = peer_pool.lock().unwrap();
            assert_eq!(p.ro_held(), 2, "must not unmap live ro_slots");
            assert_eq!(
                p.rw_held(),
                4,
                "kv_rw must immediately restore both unintended parked RW-owned handles"
            );
            assert_eq!(p.free_held(), 0, "both parked RO handles must be detached");
            assert_eq!(
                p.borrowed_by_peer(Subregion::Immutable),
                0,
                "owner-first map_free must not re-borrow any RO handle"
            );
            assert!(
                p.rw_slots().iter().all(|h| h.owner == Subregion::Mutable),
                "every restored rw_slots handle must be Mutable-owned"
            );
            assert_eq!(p.owned_count(Subregion::Immutable), 2);
            assert_eq!(p.owned_count(Subregion::Mutable), 4);
        }
        assert_eq!(
            head.session().unwrap().1.segments[1].len(),
            2,
            "Storage Server kv_ro table must shrink contiguously from 4 to 2"
        );
        assert!(
            bound_log
                .lock()
                .unwrap()
                .iter()
                .all(|&(region, _)| region == rw_num),
            "must only bound kv_rw (once, to clear buried RO handles) and never bound kv_ro"
        );
        assert_eq!(
            *resize_log.lock().unwrap(),
            vec![(rw_num, 4 * SEGMENT_UNITS - 1)],
            "must immediately Resize kv_rw back to full 4-segment writable headroom"
        );

        drop(tx);
        let _pair = handler.join().unwrap();
        drop(binding);
        remote.close();
        let ops = peer_thread.join().unwrap();
        let park_ops: Vec<u32> = ops
            .iter()
            .filter_map(|op| match op {
                DataOperation::ParkDualSegments { region, count, .. } if *region == rw_num => {
                    Some(*count)
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            park_ops,
            vec![4],
            "must clear all 4 tail slots down to peer_borrowed_floor=2 in ONE ParkDualSegments pass"
        );
        assert!(
            ops.iter().any(|op| matches!(
                op,
                DataOperation::MapFreeSegments {
                    region,
                    count: 2,
                    ..
                } if *region == rw_num
            )),
            "expected immediate MapFreeSegments(kv_rw, 2) to restore RW headroom, got {ops:?}"
        );
    })
}

/// Regression test for `#783` (`TP2 -> TP4` / `generation_update` switch reclaim under
/// `ExpandSingleSession`):
/// when writable `kv_rw` holds borrowed `Immutable` (`kv_ro`) handles inside active
/// `running_reach` (`NoStarveWriteArena` forbids bounding `kv_rw`), `return_peer_borrowed_segments`
/// must:
/// 1. NEVER issue `Message::Bound` on writable `kv_rw`,
/// 2. shrink `kv_ro`, withdraw the unmapped tail from `BufferPool::segments[kv_ro]`, and call
///    `DataOperation::RehomeDualSegments` to atomically transfer ownership of the borrowed handles
///    to `Mutable` (`peer_borrowed -> 0`), and
/// 3. immediately reclaim unpinned `kv_ro` segments (`freed_bytes > 0`) while `kv_rw` stays 100%
///    mapped and untouched!
#[test]
fn switch_reclaim_rehomes_live_borrowed_handles_under_single_session_without_starving_kv_rw() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::time::Duration;

        use hlse_core::dual_pool::{
            DualPool, DualPoolInput, DualPoolOutput, MigrateDir, RetireKind, SlotHandle, Subregion,
        };
        use hlse_core::machine::Machine;

        use crate::executor::messages::{
            DataOperation, FromPeer, MainProcessRequest, MainProcessResponse, OperatedReply, ToPeer,
        };
        use crate::executor::peers::{Liveness, Remote, accept, register};
        use crate::storage::pool::info::DualLayout;

        let server = StorageServer::start();
        let client = head(&server, 1);
        let layout = two_region_dual_open(1);
        let mut pairs = client.open(layout).unwrap();
        let mut pair = pairs.remove(0);
        let (_, opened) = client.session().unwrap();
        let rw_num = opened.regions[0].0;
        let ro_num = opened.regions[1].0;
        let head = client;
        let config = testkit::serving::launch().engine_config;
        let gpu = [0x93_u8; 16];

        // Seed 4 RO segments (`0..4`) + 2 RW segments (`100..102`), migrate 1 RO segment (`3`) into
        // `rw_slots` so `ro_held = 3`, `rw_held = 3`, `peer_borrowed(Immutable) = 1`,
        // `peer_borrowed_floor(Immutable) = 2`.
        let mut pool = DualPool::new(12);
        for id in 0..4u64 {
            pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Immutable,
                handle: SlotHandle {
                    handle_id: id,
                    owner: Subregion::Immutable,
                    column: 0,
                },
            });
            while pool.next().is_some() {}
        }
        for id in 100..102u64 {
            pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Mutable,
                handle: SlotHandle {
                    handle_id: id,
                    owner: Subregion::Mutable,
                    column: 3,
                },
            });
            while pool.next().is_some() {}
        }
        pool.take(DualPoolInput::BeginRetire {
            kind: RetireKind::Migrate(MigrateDir::RoToRw),
            count: 1,
        });
        while pool.next().is_some() {}
        pool.take(DualPoolInput::ObserveLeaseDrain);
        pool.take(DualPoolInput::ObservePublishDrain);
        pool.take(DualPoolInput::CompleteRetire);
        while pool.next().is_some() {}
        assert_eq!(pool.ro_held(), 3);
        assert_eq!(pool.rw_held(), 3);
        assert_eq!(pool.borrowed_by_peer(Subregion::Immutable), 1);

        let peer_pool = Arc::new(Mutex::new(pool));
        let peer_pool_bg = Arc::clone(&peer_pool);
        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();
        let peer_thread = std::thread::spawn(move || {
            let mut channel = register(&address, 1, 1, LONG).unwrap();
            let mut ops = Vec::new();
            loop {
                let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                    continue;
                };
                match request {
                    MainProcessRequest::Data { operation } => {
                        let reply = {
                            let mut p = peer_pool_bg.lock().unwrap();
                            match &operation {
                                DataOperation::DeviceRooms { .. } => {
                                    OperatedReply::DeviceRooms(vec![(
                                        gpu,
                                        crate::storage::capacity::Room {
                                            quota: 0,
                                            quota_deficit: 0,
                                            free: 0,
                                            elsewhere: 0,
                                        },
                                        UNIT_BYTES,
                                    )])
                                }
                                DataOperation::SegmentTables { region, .. } => {
                                    let sub = if *region == ro_num {
                                        Subregion::Immutable
                                    } else {
                                        Subregion::Mutable
                                    };
                                    let owned = p.owned_count(sub) as u32;
                                    let mapped = match sub {
                                        Subregion::Immutable => (p.ro_held() as u32).min(owned),
                                        Subregion::Mutable => (p.rw_held() as u32).min(owned),
                                    };
                                    let segments = (0..owned)
                                        .map(|ord| crate::storage::pool::info::CacheSegment {
                                            epoch: 1,
                                            ordinal: ord,
                                            units: SEGMENT_UNITS,
                                        })
                                        .collect();
                                    OperatedReply::Tables(vec![Some(
                                        crate::storage::pool::info::CacheTable {
                                            segments,
                                            held: owned,
                                            mapped,
                                        },
                                    )])
                                }
                                DataOperation::DualLayout { region, .. } => {
                                    let (sub, peer_sub, peer_region, mapped, peer_mapped) =
                                        if *region == ro_num {
                                            (
                                                Subregion::Immutable,
                                                Subregion::Mutable,
                                                rw_num,
                                                p.ro_held() as u32,
                                                p.rw_held() as u32,
                                            )
                                        } else {
                                            (
                                                Subregion::Mutable,
                                                Subregion::Immutable,
                                                ro_num,
                                                p.rw_held() as u32,
                                                p.ro_held() as u32,
                                            )
                                        };
                                    let (borrowed_slots, aliases) = p.relocation_plan(peer_sub);
                                    OperatedReply::DualLayout(Some(DualLayout {
                                        peer_region,
                                        mapped,
                                        peer_mapped,
                                        peer_borrowed: p.borrowed_by_peer(sub) as u32,
                                        peer_borrowed_floor: p.peer_borrowed_floor(sub) as u32,
                                        peer_borrowed_slots: borrowed_slots
                                            .into_iter()
                                            .map(|s| s as u32)
                                            .collect(),
                                        peer_relocation_aliases: aliases
                                            .into_iter()
                                            .map(|(s, d)| (s as u32, d as u32))
                                            .collect(),
                                        parked_owned: p.parked_owned(sub) as u32,
                                        peer_parked_owned: p.parked_owned(peer_sub) as u32,
                                        borrowed_tail: p.borrowed_tail_count(sub) as u32,
                                        owned: p.owned_count(sub) as u32,
                                        seg_units: SEGMENT_UNITS,
                                    }))
                                }
                                DataOperation::RehomeDualSegments { region, .. } => {
                                    let target = if *region == ro_num {
                                        Subregion::Immutable
                                    } else {
                                        Subregion::Mutable
                                    };
                                    p.take(DualPoolInput::Rehome { target });
                                    let mut rehomed = false;
                                    while let Some(out) = p.next() {
                                        if matches!(out, DualPoolOutput::Rehomed { .. }) {
                                            rehomed = true;
                                        }
                                    }
                                    assert!(rehomed, "DualPool must emit Rehomed");
                                    OperatedReply::DualPool(Some((
                                        (p.ro_held() as u32) * SEGMENT_UNITS,
                                        (p.rw_held() as u32) * SEGMENT_UNITS,
                                        (p.free_held() as u32) * SEGMENT_UNITS,
                                        SEGMENT_UNITS,
                                    )))
                                }
                                DataOperation::ReleaseSegments {
                                    region,
                                    from,
                                    bounded_mapped,
                                    ..
                                } => {
                                    let sub = if *region == ro_num {
                                        Subregion::Immutable
                                    } else {
                                        Subregion::Mutable
                                    };
                                    let bounded = bounded_mapped.unwrap_or(*from) as usize;
                                    p.take(DualPoolInput::Detach {
                                        subregion: sub,
                                        keep_owned: *from as usize,
                                        bounded_mapped: bounded,
                                        lease_drained: true,
                                        publish_drained: true,
                                    });
                                    let mut detached = false;
                                    while let Some(out) = p.next() {
                                        if matches!(out, DualPoolOutput::Detached { .. }) {
                                            detached = true;
                                        }
                                    }
                                    assert!(detached, "DualPool must detach cleanly after Rehome");
                                    OperatedReply::Devices(vec![0])
                                }
                                DataOperation::Places { .. } => OperatedReply::Places(Vec::new()),
                                DataOperation::DualPoolUnits { .. } => {
                                    OperatedReply::DualPool(Some((
                                        (p.ro_held() as u32) * SEGMENT_UNITS,
                                        (p.rw_held() as u32) * SEGMENT_UNITS,
                                        (p.free_held() as u32) * SEGMENT_UNITS,
                                        SEGMENT_UNITS,
                                    )))
                                }
                                DataOperation::ReclaimGpuInfo { .. } => {
                                    OperatedReply::ReclaimGpuInfo(
                                        crate::storage::client::ReclaimGpuInfo::default(),
                                    )
                                }
                                DataOperation::ReportReclaimed { .. } => OperatedReply::Unit,
                                other => panic!("unexpected peer operation: {other:?}"),
                            }
                        };
                        ops.push(operation);
                        channel
                            .deliver(&FromPeer {
                                id,
                                response: MainProcessResponse::Operated { reply },
                            })
                            .unwrap();
                    }
                    MainProcessRequest::Close => return ops,
                    other => panic!("unexpected peer request: {other:?}"),
                }
            }
        });

        let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
        let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
        let binding = WeightBinding::new(
            Vec::new(),
            Target::of(&config, BTreeMap::new()),
            vec![(vec![GROUP], Arc::clone(&remote))],
        );

        // Resize `kv_rw` to its initial `rw_held = 3` extent while leaving `kv_ro` at its full 4-segment
        // extent in Storage Server's BufferPool (matching 3 mapped RO segments + 1 borrowed by `kv_rw`).
        {
            let mut record = Vec::new();
            runtime::Request::SetTarget {
                arena: u32::from(rw_num),
                bytes: u64::from(3 * SEGMENT_UNITS - 1) * UNIT_BYTES,
            }
            .encode(runtime::RequestId(1), &mut record);
            assert!(pair.submit(&record).unwrap());
            loop {
                let seen = pair.signals();
                record.clear();
                if pair.next_completion(&mut record).unwrap() {
                    let (_, completion) = runtime::Completion::decode(&record).unwrap();
                    assert!(
                        matches!(completion, runtime::Completion::Resized { .. }),
                        "expected Resized completion for kv_rw setup, got {completion:?}"
                    );
                    break;
                }
                assert!(
                    pair.wait(
                        storage::Interest::RECORDS,
                        seen,
                        Some(Duration::from_secs(5)),
                    )
                    .unwrap()
                );
            }
        }

        let (tx, rx) = crossbeam_channel::unbounded::<Message>();
        let bound_log = Arc::new(Mutex::new(Vec::<(u8, u32)>::new()));
        let bound_log_bg = Arc::clone(&bound_log);
        let handler = std::thread::spawn(move || {
            let mut next_id = 2_u64;
            let mut record = Vec::new();
            let mut ro_units = 4 * SEGMENT_UNITS - 1;
            let mut rw_units = 3 * SEGMENT_UNITS - 1;
            let submit_resize = |pair: &mut storage::QueuePair,
                                 next_id: &mut u64,
                                 record: &mut Vec<u8>,
                                 region: u8,
                                 target: u32|
             -> u32 {
                record.clear();
                runtime::Request::SetTarget {
                    arena: u32::from(region),
                    bytes: u64::from(target) * UNIT_BYTES,
                }
                .encode(runtime::RequestId(*next_id), record);
                *next_id += 1;
                assert!(pair.submit(record).unwrap());
                loop {
                    let seen = pair.signals();
                    record.clear();
                    if pair.next_completion(record).unwrap() {
                        let (_, completion) = runtime::Completion::decode(record).unwrap();
                        if let runtime::Completion::Resized { bytes } = completion {
                            break u32::try_from(bytes / UNIT_BYTES).unwrap();
                        }
                    } else {
                        assert!(
                            pair.wait(
                                storage::Interest::RECORDS,
                                seen,
                                Some(Duration::from_secs(5)),
                            )
                            .unwrap()
                        );
                    }
                }
            };
            while let Ok(msg) = rx.recv() {
                match msg {
                    Message::InspectTail(region, _, reply) => {
                        // Active decode holds `running_reach = 3 * SEGMENT_UNITS - 1` on `kv_rw`,
                        // covering the borrowed RO handle at slot 2 (`NoStarveWriteArena` forbids
                        // bounding `kv_rw`). `kv_ro` holds unpinned cache (`running_reach = 0`).
                        let (reach, running_reach, past_running) = if region == rw_num {
                            let r = 3 * SEGMENT_UNITS - 1;
                            (r, r, 1)
                        } else {
                            (ro_units.saturating_sub(SEGMENT_UNITS), 0, 0)
                        };
                        let _ = reply.send(crate::scheduler::TailState {
                            reach,
                            running_reach,
                            past_unowned: 0,
                            past_running,
                            pending_demand: 0,
                        });
                    }
                    Message::DemoteUnheld(_, _, _, reply) => {
                        let _ = reply.send(crate::scheduler::DemotedUnheld::default());
                    }
                    Message::Bound(region, kept, _, _, reply) => {
                        bound_log_bg.lock().unwrap().push((region, kept));
                        let cur = if region == ro_num {
                            &mut ro_units
                        } else {
                            &mut rw_units
                        };
                        let target = (*cur).min(kept);
                        let reached =
                            submit_resize(&mut pair, &mut next_id, &mut record, region, target);
                        *cur = reached;
                        let _ = reply.send(crate::scheduler::Bounded::Reached(reached));
                    }
                    Message::Resize(region, units, reply) => {
                        let cur = if region == ro_num {
                            &mut ro_units
                        } else {
                            &mut rw_units
                        };
                        let reached =
                            submit_resize(&mut pair, &mut next_id, &mut record, region, units);
                        *cur = reached;
                        let _ = reply.send(reached);
                    }
                    _ => {}
                }
            }
            pair
        });

        let switch_host = Mutex::new(super::reclaim::ReclaimState::default());
        super::reclaim::reclaim_gpu(
            background,
            std::slice::from_ref(&tx),
            &head,
            &binding,
            &switch_host,
            &config,
            (gpu, u64::from(SEGMENT_UNITS) * UNIT_BYTES),
        )
        .unwrap();

        {
            let p = peer_pool.lock().unwrap();
            assert_eq!(p.rw_held(), 3, "kv_rw must stay 100% mapped and unstarved");
            assert_eq!(
                p.ro_held(),
                2,
                "kv_ro must immediately release 1 unpinned segment"
            );
            assert_eq!(p.borrowed_by_peer(Subregion::Immutable), 0);
            assert_eq!(p.owned_count(Subregion::Immutable), 2);
            assert_eq!(p.owned_count(Subregion::Mutable), 3);
        }
        assert!(
            bound_log
                .lock()
                .unwrap()
                .iter()
                .all(|&(region, _)| region == ro_num),
            "must NEVER bound writable kv_rw below running_reach, got {:?}",
            bound_log.lock().unwrap()
        );
        assert_eq!(
            head.session().unwrap().1.segments[1].len(),
            2,
            "Storage Server kv_ro table must shrink contiguously from 4 -> 3 (rehome) -> 2 (reclaim)"
        );

        drop(tx);
        let _pair = handler.join().unwrap();
        drop(binding);
        remote.close();
        let ops = peer_thread.join().unwrap();
        assert!(
            ops.iter()
                .any(|op| matches!(op, DataOperation::RehomeDualSegments { .. })),
            "must invoke RehomeDualSegments to clear live peer_borrowed without starving kv_rw"
        );
        assert!(
            ops.iter()
                .any(|op| matches!(op, DataOperation::ReleaseSegments { .. })),
            "must release reclaimed kv_ro tail segments immediately after Rehome"
        );
        drop(head);
        drop(server);
    })
}

/// A dual arena's read-only half releases no segment while its writable half maps one of its
/// handles, and the writable half gives its borrowed handles back only by unmapping every slot
/// from its lowest borrowed one (its floor) on. With a running request's page past the floor, the
/// release plan lists the read-only half's tail segment held by that request; once the request was
/// handed over, the release of that segment gives the borrowed handles back, maps the writable
/// half's own handles again and releases the segment. A standing lend no planned object names is
/// listed in the plan's lends.
#[test]
fn a_read_only_tail_is_held_by_the_writable_floor_and_released_after_its_hand_over() {
    use std::sync::atomic::{AtomicBool, Ordering};

    use hlse_core::dual_pool::{
        DualPool, DualPoolInput, DualPoolOutput, MigrateDir, RetireKind, SlotHandle, Subregion,
    };
    use hlse_core::machine::Machine;
    use storage::protocol::{ReleaseStep, RequestKey};

    use super::handover::{self, Parts, Plans};
    use crate::executor::messages::{
        DataOperation, FromPeer, MainProcessRequest, MainProcessResponse, OperatedReply, ToPeer,
    };
    use crate::executor::peers::{Liveness, Remote, accept, register};
    use crate::scheduler::{Bounded, DemotedUnheld, SegmentHolders, TailState};
    use crate::storage::pool::info::{CacheSegment, CacheTable, DualLayout};

    let server = StorageServer::start();
    let head = head(&server, 1);
    let mut pairs = head.open(two_region_dual_open(1)).unwrap();
    let mut pair = pairs.remove(0);
    let (_, opened) = head.session().unwrap();
    let rw_num = opened.regions[0].0;
    let ro_num = opened.regions[1].0;
    let config = testkit::serving::launch().engine_config;
    let gpu = [0x93_u8; 16];
    let holder = RequestKey {
        origin: 1,
        request: 77,
    };
    // A request whose lend stands while none of its pages lies in a segment the plan lists.
    let standing = RequestKey {
        origin: 1,
        request: 78,
    };

    // `rw_slots = [RW(100), RW(101), RO(3), RO(2), RW(102), RW(103)]`, `ro_slots = [RO(0), RO(1)]`:
    // the writable half borrows two handles of the read-only half, the lower in its slot 2, which is
    // its floor.
    let mut pool = DualPool::new(12);
    let seed = |pool: &mut DualPool, subregion: Subregion, handle_id: u64| {
        pool.take(DualPoolInput::SeedMapped {
            subregion,
            handle: SlotHandle {
                handle_id,
                owner: subregion,
                column: if subregion == Subregion::Immutable {
                    0
                } else {
                    3
                },
            },
        });
        while pool.next().is_some() {}
    };
    for id in 0..4u64 {
        seed(&mut pool, Subregion::Immutable, id);
    }
    for id in 100..102u64 {
        seed(&mut pool, Subregion::Mutable, id);
    }
    pool.take(DualPoolInput::BeginRetire {
        kind: RetireKind::Migrate(MigrateDir::RoToRw),
        count: 2,
    });
    while pool.next().is_some() {}
    pool.take(DualPoolInput::ObserveLeaseDrain);
    pool.take(DualPoolInput::ObservePublishDrain);
    pool.take(DualPoolInput::CompleteRetire);
    while pool.next().is_some() {}
    for id in 102..104u64 {
        seed(&mut pool, Subregion::Mutable, id);
    }
    assert_eq!(pool.borrowed_by_peer(Subregion::Immutable), 2);
    assert_eq!(pool.peer_borrowed_floor(Subregion::Immutable), 2);

    // The peer rank holds the dual pool and the Storage Server of the GPU: it answers the dual
    // pool's operations and keeps the plans and the commands done it is told.
    let peer_pool = Arc::new(Mutex::new(pool));
    let peer_pool_bg = Arc::clone(&peer_pool);
    type StatedPlan = (Vec<ReleaseStep>, Vec<RequestKey>);
    let stated: Arc<Mutex<Vec<StatedPlan>>> = Arc::default();
    let stated_bg = Arc::clone(&stated);
    let done: Arc<Mutex<Vec<u64>>> = Arc::default();
    let done_bg = Arc::clone(&done);
    let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.endpoint().to_string();
    let peer_thread = std::thread::spawn(move || {
        let mut channel = register(&address, 1, 1, LONG).unwrap();
        loop {
            let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                continue;
            };
            let operation = match request {
                MainProcessRequest::Data { operation } => operation,
                MainProcessRequest::Close => return,
                other => panic!("unexpected peer request: {other:?}"),
            };
            let mut p = peer_pool_bg.lock().unwrap();
            let subregion = |region: u8| {
                if region == ro_num {
                    Subregion::Immutable
                } else {
                    Subregion::Mutable
                }
            };
            let units = |p: &DualPool| {
                Some((
                    (p.ro_held() as u32) * SEGMENT_UNITS,
                    (p.rw_held() as u32) * SEGMENT_UNITS,
                    (p.free_held() as u32) * SEGMENT_UNITS,
                    SEGMENT_UNITS,
                ))
            };
            let reply = match &operation {
                DataOperation::DeviceRooms { .. } => OperatedReply::DeviceRooms(vec![(
                    gpu,
                    crate::process::topology::binding::Room {
                        quota: 1 << 30,
                        free: 1 << 30,
                        elsewhere: 0,
                        quota_deficit: 0,
                    },
                    UNIT_BYTES,
                )]),
                DataOperation::SegmentTables { region, .. } => {
                    let sub = subregion(*region);
                    let owned = p.owned_count(sub) as u32;
                    let mapped = match sub {
                        Subregion::Immutable => (p.ro_held() as u32).min(owned),
                        Subregion::Mutable => (p.rw_held() as u32).min(owned),
                    };
                    let segments = (0..owned)
                        .map(|ordinal| CacheSegment {
                            epoch: 1,
                            ordinal,
                            units: SEGMENT_UNITS,
                        })
                        .collect();
                    OperatedReply::Tables(vec![Some(CacheTable {
                        segments,
                        held: owned,
                        mapped,
                    })])
                }
                DataOperation::DualPoolUnits { .. } => OperatedReply::DualPool(units(&p)),
                DataOperation::DualLayout { region, .. } => {
                    let sub = subregion(*region);
                    let peer_sub = subregion(if *region == ro_num { rw_num } else { ro_num });
                    let (mapped, peer_mapped, peer_region) = if sub == Subregion::Immutable {
                        (p.ro_held(), p.rw_held(), rw_num)
                    } else {
                        (p.rw_held(), p.ro_held(), ro_num)
                    };
                    let (borrowed_slots, aliases) = p.relocation_plan(peer_sub);
                    OperatedReply::DualLayout(Some(DualLayout {
                        peer_region,
                        mapped: mapped as u32,
                        peer_mapped: peer_mapped as u32,
                        peer_borrowed: p.borrowed_by_peer(sub) as u32,
                        peer_borrowed_floor: p.peer_borrowed_floor(sub) as u32,
                        peer_borrowed_slots: borrowed_slots.into_iter().map(|s| s as u32).collect(),
                        peer_relocation_aliases: aliases
                            .into_iter()
                            .map(|(s, d)| (s as u32, d as u32))
                            .collect(),
                        parked_owned: p.parked_owned(sub) as u32,
                        peer_parked_owned: p.parked_owned(peer_sub) as u32,
                        borrowed_tail: p.borrowed_tail_count(sub) as u32,
                        owned: p.owned_count(sub) as u32,
                        seg_units: SEGMENT_UNITS,
                    }))
                }
                DataOperation::RelocateDualSegments { region, .. } => {
                    let sub = subregion(*region);
                    p.take(DualPoolInput::Relocate {
                        subregion: sub,
                        drained: true,
                    });
                    while let Some(out) = p.next() {
                        assert!(
                            !matches!(out, DualPoolOutput::Refused { .. }),
                            "the relocate was refused: {out:?}"
                        );
                    }
                    OperatedReply::DualPool(units(&p))
                }
                DataOperation::FinishRelocateDualSegments { .. } => {
                    p.take(DualPoolInput::ObserveLeaseDrain);
                    p.take(DualPoolInput::CompleteRetire);
                    while let Some(out) = p.next() {
                        assert!(
                            !matches!(out, DualPoolOutput::Refused { .. }),
                            "the relocate finish was refused: {out:?}"
                        );
                    }
                    OperatedReply::DualPool(units(&p))
                }
                DataOperation::ParkDualSegments { region, count, .. } => {
                    let sub = subregion(*region);
                    p.take(DualPoolInput::BeginRetire {
                        kind: RetireKind::Park(sub),
                        count: *count as usize,
                    });
                    while p.next().is_some() {}
                    p.take(DualPoolInput::ObserveLeaseDrain);
                    if sub == Subregion::Immutable {
                        p.take(DualPoolInput::ObservePublishDrain);
                    }
                    p.take(DualPoolInput::CompleteRetire);
                    while let Some(out) = p.next() {
                        assert!(
                            !matches!(out, DualPoolOutput::Refused { .. }),
                            "the park was refused: {out:?}"
                        );
                    }
                    OperatedReply::DualPool(units(&p))
                }
                DataOperation::MapFreeSegments { region, count, .. } => {
                    p.take(DualPoolInput::MapFree {
                        target: subregion(*region),
                        count: *count as usize,
                    });
                    let mapped = match p.next().expect("a map of free handles answers") {
                        DualPoolOutput::MapFree { count, .. } => count as u32,
                        other => panic!("the map of free handles was refused: {other:?}"),
                    };
                    OperatedReply::MappedFree {
                        pool: units(&p),
                        mapped,
                    }
                }
                DataOperation::ReleaseSegments {
                    region,
                    from,
                    bounded_mapped,
                    ..
                } => {
                    p.take(DualPoolInput::Detach {
                        subregion: subregion(*region),
                        keep_owned: *from as usize,
                        bounded_mapped: bounded_mapped.unwrap_or(*from) as usize,
                        lease_drained: true,
                        publish_drained: true,
                    });
                    let out = p.next().expect("a detach answers");
                    assert!(
                        matches!(out, DualPoolOutput::Detached { .. }),
                        "the dual pool refused the release ({operation:?}): {out:?}"
                    );
                    OperatedReply::Devices(vec![0])
                }
                DataOperation::Places { .. } => OperatedReply::Places(Vec::new()),
                DataOperation::ReclaimGpuInfo { .. } => {
                    OperatedReply::ReclaimGpuInfo(crate::storage::client::ReclaimGpuInfo::default())
                }
                DataOperation::ReportReleasePlan { steps, lends, .. } => {
                    stated_bg
                        .lock()
                        .unwrap()
                        .push((steps.clone(), lends.clone()));
                    OperatedReply::Unit
                }
                DataOperation::ReportCommandDone { command, .. } => {
                    done_bg.lock().unwrap().push(*command);
                    OperatedReply::Unit
                }
                other => panic!("unexpected peer operation: {other:?}"),
            };
            drop(p);
            channel
                .deliver(&FromPeer {
                    id,
                    response: MainProcessResponse::Operated { reply },
                })
                .unwrap();
        }
    });
    let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
    let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
    let binding = WeightBinding::new(
        Vec::new(),
        Target::of(&config, BTreeMap::new()),
        vec![(vec![GROUP], Arc::clone(&remote))],
    );

    // The region extents at the Storage Server's pool, which a bound or a resize moves.
    let resize = |pair: &mut storage::QueuePair, number: &mut u64, region: u8, units: u32| {
        let mut record = Vec::new();
        runtime::Request::SetTarget {
            arena: u32::from(region),
            bytes: u64::from(units) * UNIT_BYTES,
        }
        .encode(runtime::RequestId(*number), &mut record);
        *number += 1;
        assert!(pair.submit(&record).unwrap());
        loop {
            let seen = pair.signals();
            record.clear();
            if pair.next_completion(&mut record).unwrap() {
                let (_, completion) = runtime::Completion::decode(&record).unwrap();
                if let runtime::Completion::Resized { bytes } = completion {
                    break u32::try_from(bytes / UNIT_BYTES).unwrap();
                }
            } else {
                assert!(
                    pair.wait(
                        storage::Interest::RECORDS,
                        seen,
                        Some(Duration::from_secs(5))
                    )
                    .unwrap()
                );
            }
        }
    };
    let mut number = 1_u64;
    let _ = resize(&mut pair, &mut number, ro_num, 2 * SEGMENT_UNITS - 1);

    // The scheduler of both halves. Until the hand over, request `holder` owns a page of the
    // writable half in its slot 2, past the floor.
    let floor_units = 2 * SEGMENT_UNITS - 1;
    let handed = Arc::new(AtomicBool::new(false));
    let handed_bg = Arc::clone(&handed);
    let (tx, rx) = crossbeam_channel::unbounded::<Message>();
    let scheduler = std::thread::spawn(move || {
        let held = || !handed_bg.load(Ordering::SeqCst);
        while let Ok(message) = rx.recv() {
            match message {
                Message::InspectTail(region, _, reply) => {
                    let running_reach = if region == rw_num && held() {
                        floor_units + 1
                    } else {
                        SEGMENT_UNITS - 1
                    };
                    let _ = reply.send(TailState {
                        reach: running_reach,
                        running_reach,
                        past_unowned: 0,
                        past_running: usize::from(region == rw_num && held()),
                        pending_demand: 0,
                    });
                }
                Message::TailPages(region, _, reply) => {
                    let offsets = if region == rw_num && held() {
                        vec![u64::from(floor_units + 1) * UNIT_BYTES]
                    } else {
                        Vec::new()
                    };
                    let _ = reply.send(storage::protocol::TailPages {
                        arena: u32::from(region),
                        groups: vec![GROUP],
                        offsets,
                    });
                }
                Message::Holders(region, starts, _, reply) => {
                    let found = SegmentHolders {
                        holders: if region == rw_num && held() {
                            vec![(holder, false)]
                        } else {
                            Vec::new()
                        },
                        foreign: false,
                    };
                    let _ = reply.send(vec![found; starts.len()]);
                }
                Message::RelocatePages { region, reply, .. } => {
                    let offsets = if region == rw_num && held() {
                        vec![u64::from(floor_units + 1) * UNIT_BYTES]
                    } else {
                        Vec::new()
                    };
                    let _ = reply.send(storage::protocol::TailPages {
                        arena: u32::from(region),
                        groups: vec![GROUP],
                        offsets,
                    });
                }
                Message::ProvisionDualWritable(_, reply) => {
                    let _ = reply.send(None);
                }
                Message::RelocateHolders { region, reply, .. } => {
                    let found = SegmentHolders {
                        holders: if region == rw_num && held() {
                            vec![(holder, false)]
                        } else {
                            Vec::new()
                        },
                        foreign: false,
                    };
                    let _ = reply.send(found);
                }
                Message::WaitRelocateClear { reply, .. } => {
                    let _ = reply.send(true);
                }
                Message::Relocate { drained, .. } => {
                    let _ = drained.send(());
                }
                Message::Lends(reply) => {
                    let _ = reply.send(vec![holder, standing]);
                }
                Message::DemoteUnheld(_, _, _, reply) => {
                    let _ = reply.send(DemotedUnheld::default());
                }
                Message::Bound(region, units, _, _, reply) => {
                    let reached = resize(&mut pair, &mut number, region, units);
                    let _ = reply.send(Bounded::Reached(reached));
                }
                Message::Resize(region, units, reply) => {
                    let _ = reply.send(resize(&mut pair, &mut number, region, units));
                }
                _ => {}
            }
        }
    });

    let switch_host = Mutex::new(super::reclaim::ReclaimState::default());
    let plans = Mutex::new(Plans::default());
    platform::background::run(platform::Admission::Immediate, |background| {
        let parts = Parts {
            background,
            schedulers: std::slice::from_ref(&tx),
            head: &head,
            binding: &binding,
            switch_host: &switch_host,
            config: &config,
            plans: &plans,
        };

        // The plan of one segment's bytes lists the read-only half's tail segment, held by the
        // request whose page lies past the writable half's floor; nothing was given back yet.
        handover::describe_release(&parts, gpu, u64::from(SEGMENT_UNITS) * UNIT_BYTES, None)
            .unwrap();
        let (steps, lends) = stated.lock().unwrap().pop().expect("the plan is stated");
        // Of the two standing lends, the plan names the holder of its object; the other lend is
        // listed apart, for the Storage Server to hand over before it refuses for retirement.
        assert_eq!(lends, vec![standing]);
        let first = steps.first().expect("the plan lists the read-only tail");
        assert_eq!(first.chain, Some(u64::from(ro_num)));
        assert_eq!(first.bytes, u64::from(SEGMENT_UNITS) * UNIT_BYTES);
        assert_eq!(
            first
                .holders
                .iter()
                .map(|holder| holder.request)
                .collect::<Vec<_>>(),
            vec![holder]
        );
        assert_eq!(
            peer_pool
                .lock()
                .unwrap()
                .borrowed_by_peer(Subregion::Immutable),
            2
        );

        // Handed over, the request leaves the writable half; the segment the Storage Server then
        // commands released goes back, after the borrowed handles did.
        handed.store(true, Ordering::SeqCst);
        handover::release(&parts, gpu, 7, &[first.object]).unwrap();
    });
    {
        let p = peer_pool.lock().unwrap();
        assert_eq!(p.borrowed_by_peer(Subregion::Immutable), 0);
        assert_eq!(
            p.owned_count(Subregion::Immutable),
            3,
            "one segment released"
        );
        assert_eq!(
            p.rw_held(),
            4,
            "the writable half maps its own four handles again"
        );
        assert!(p.rw_slots().iter().all(|h| h.owner == Subregion::Mutable));
    }
    assert_eq!(head.session().unwrap().1.segments[1].len(), 3);
    assert_eq!(*done.lock().unwrap(), vec![7]);

    drop(tx);
    scheduler.join().unwrap();
    drop(binding);
    remote.close();
    peer_thread.join().unwrap();
    drop(head);
    drop(server);
}

/// Regression test (`04_to_tep4` same-layout switch): when a dual arena's read-only half (`kv_ro`)
/// is 100% shared with the incoming epoch, the leaving epoch's release plan must still advertise
/// and detach its epoch-private writable half's (`kv_rw`) tail segments instead of answering
/// `objects = 0, complete = true` while holding unshared `kv_rw` memory.
#[test]
fn describe_release_and_release_reclaim_private_kv_rw_tail_when_kv_ro_is_fully_shared() {
    use std::sync::{Arc, Mutex};

    use hlse_core::Machine;
    use hlse_core::dual_pool::{DualPool, DualPoolInput, DualPoolOutput, SlotHandle, Subregion};
    use storage::protocol::{ReleaseStep, RequestKey, Segment};

    use super::handover::{self, Parts, Plans};
    use crate::executor::messages::{
        DataOperation, FromPeer, MainProcessRequest, MainProcessResponse, OperatedReply, ToPeer,
    };
    use crate::executor::peers::{Liveness, Remote, accept, register};
    use crate::scheduler::{Bounded, DemotedUnheld, SegmentHolders};
    use crate::storage::pool::info::{CacheSegment, CacheTable, DualLayout};

    let server = StorageServer::start();
    let head = head(&server, 1);
    let mut pairs = head.open(two_region_dual_open(1)).unwrap();
    let mut pair = pairs.remove(0);
    let (_, opened) = head.session().unwrap();
    let rw_num = opened.regions[0].0;
    let ro_num = opened.regions[1].0;
    let ro_segments: Vec<Segment> = opened.segments[1].iter().map(|&(seg, _, _)| seg).collect();
    let config = testkit::serving::launch().engine_config;
    let gpu = [0x94_u8; 16];

    // Four owned `kv_ro` segments (all shared with the incoming epoch) and four owned `kv_rw`
    // segments (epoch-private).
    let mut pool = DualPool::new(12);
    let seed = |pool: &mut DualPool, subregion: Subregion, handle_id: u64| {
        pool.take(DualPoolInput::SeedMapped {
            subregion,
            handle: SlotHandle {
                handle_id,
                owner: subregion,
                column: if subregion == Subregion::Immutable {
                    0
                } else {
                    3
                },
            },
        });
        while pool.next().is_some() {}
    };
    for id in 0..4u64 {
        seed(&mut pool, Subregion::Immutable, id);
    }
    for id in 100..104u64 {
        seed(&mut pool, Subregion::Mutable, id);
    }

    let peer_pool = Arc::new(Mutex::new(pool));
    let peer_pool_bg = Arc::clone(&peer_pool);
    type StatedPlan = (Vec<ReleaseStep>, bool, Vec<RequestKey>);
    let stated: Arc<Mutex<Vec<StatedPlan>>> = Arc::default();
    let stated_bg = Arc::clone(&stated);
    let done: Arc<Mutex<Vec<u64>>> = Arc::default();
    let done_bg = Arc::clone(&done);
    let shared_ro = ro_segments;

    let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.endpoint().to_string();
    let peer_thread = std::thread::spawn(move || {
        let mut channel = register(&address, 1, 1, LONG).unwrap();
        loop {
            let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                continue;
            };
            let operation = match request {
                MainProcessRequest::Data { operation } => operation,
                MainProcessRequest::Close => return,
                other => panic!("unexpected peer request: {other:?}"),
            };
            let mut p = peer_pool_bg.lock().unwrap();
            let subregion = |region: u8| {
                if region == ro_num {
                    Subregion::Immutable
                } else {
                    Subregion::Mutable
                }
            };
            let units = |p: &DualPool| {
                Some((
                    (p.ro_held() as u32) * SEGMENT_UNITS,
                    (p.rw_held() as u32) * SEGMENT_UNITS,
                    (p.free_held() as u32) * SEGMENT_UNITS,
                    SEGMENT_UNITS,
                ))
            };
            let reply = match &operation {
                DataOperation::DeviceRooms { .. } => OperatedReply::DeviceRooms(vec![(
                    gpu,
                    crate::process::topology::binding::Room {
                        quota: 1 << 30,
                        free: 1 << 30,
                        elsewhere: 0,
                        quota_deficit: 0,
                    },
                    UNIT_BYTES,
                )]),
                DataOperation::SegmentTables { region, .. } => {
                    let sub = subregion(*region);
                    let mapped = match sub {
                        Subregion::Immutable => p.ro_held() as u32,
                        Subregion::Mutable => p.rw_held() as u32,
                    };
                    let segments = (0..mapped)
                        .map(|ordinal| CacheSegment {
                            epoch: 1,
                            ordinal,
                            units: SEGMENT_UNITS,
                        })
                        .collect();
                    OperatedReply::Tables(vec![Some(CacheTable {
                        segments,
                        held: p.owned_count(sub) as u32,
                        mapped,
                    })])
                }
                DataOperation::DualPoolUnits { .. } => OperatedReply::DualPool(units(&p)),
                DataOperation::DualLayout { region, .. } => {
                    let sub = subregion(*region);
                    let peer_sub = subregion(if *region == ro_num { rw_num } else { ro_num });
                    let (mapped, peer_mapped, peer_region) = if sub == Subregion::Immutable {
                        (p.ro_held(), p.rw_held(), rw_num)
                    } else {
                        (p.rw_held(), p.ro_held(), ro_num)
                    };
                    let (borrowed_slots, aliases) = p.relocation_plan(peer_sub);
                    OperatedReply::DualLayout(Some(DualLayout {
                        peer_region,
                        mapped: mapped as u32,
                        peer_mapped: peer_mapped as u32,
                        peer_borrowed: p.borrowed_by_peer(sub) as u32,
                        peer_borrowed_floor: p.peer_borrowed_floor(sub) as u32,
                        peer_borrowed_slots: borrowed_slots.into_iter().map(|s| s as u32).collect(),
                        peer_relocation_aliases: aliases
                            .into_iter()
                            .map(|(s, d)| (s as u32, d as u32))
                            .collect(),
                        parked_owned: p.parked_owned(sub) as u32,
                        peer_parked_owned: p.parked_owned(peer_sub) as u32,
                        borrowed_tail: p.borrowed_tail_count(sub) as u32,
                        owned: p.owned_count(sub) as u32,
                        seg_units: SEGMENT_UNITS,
                    }))
                }
                DataOperation::ReleaseSegments {
                    region,
                    from,
                    bounded_mapped,
                    ..
                } => {
                    p.take(DualPoolInput::Detach {
                        subregion: subregion(*region),
                        keep_owned: *from as usize,
                        bounded_mapped: bounded_mapped.unwrap_or(*from) as usize,
                        lease_drained: true,
                        publish_drained: true,
                    });
                    let out = p.next().expect("a detach answers");
                    assert!(
                        matches!(out, DualPoolOutput::Detached { .. }),
                        "the dual pool refused the release ({operation:?}): {out:?}"
                    );
                    OperatedReply::Devices(vec![0])
                }
                DataOperation::Places { .. } => OperatedReply::Places(Vec::new()),
                DataOperation::ReclaimGpuInfo { .. } => {
                    // Mark every `kv_ro` segment as shared with the incoming epoch.
                    OperatedReply::ReclaimGpuInfo(crate::storage::client::ReclaimGpuInfo {
                        shared_cache_segments: shared_ro.iter().copied().collect(),
                        ..Default::default()
                    })
                }
                DataOperation::ReportReleasePlan {
                    steps,
                    complete,
                    lends,
                    ..
                } => {
                    stated_bg
                        .lock()
                        .unwrap()
                        .push((steps.clone(), *complete, lends.clone()));
                    OperatedReply::Unit
                }
                DataOperation::ReportCommandDone { command, .. } => {
                    done_bg.lock().unwrap().push(*command);
                    OperatedReply::Unit
                }
                other => panic!("unexpected peer operation: {other:?}"),
            };
            drop(p);
            channel
                .deliver(&FromPeer {
                    id,
                    response: MainProcessResponse::Operated { reply },
                })
                .unwrap();
        }
    });
    let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
    let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
    let binding = WeightBinding::new(
        Vec::new(),
        Target::of(&config, BTreeMap::new()),
        vec![(vec![GROUP], Arc::clone(&remote))],
    );

    let resize = |pair: &mut storage::QueuePair, number: &mut u64, region: u8, units: u32| {
        let mut record = Vec::new();
        runtime::Request::SetTarget {
            arena: u32::from(region),
            bytes: u64::from(units) * UNIT_BYTES,
        }
        .encode(runtime::RequestId(*number), &mut record);
        *number += 1;
        assert!(pair.submit(&record).unwrap());
        loop {
            let seen = pair.signals();
            record.clear();
            if pair.next_completion(&mut record).unwrap() {
                let (_, completion) = runtime::Completion::decode(&record).unwrap();
                if let runtime::Completion::Resized { bytes } = completion {
                    break u32::try_from(bytes / UNIT_BYTES).unwrap();
                }
            } else {
                assert!(
                    pair.wait(
                        storage::Interest::RECORDS,
                        seen,
                        Some(Duration::from_secs(5))
                    )
                    .unwrap()
                );
            }
        }
    };
    let mut number = 1_u64;
    let _ = resize(&mut pair, &mut number, rw_num, 4 * SEGMENT_UNITS - 1);

    type FenceRanges = Vec<(u64, u64)>;
    let last_rw_fence: Arc<Mutex<Option<FenceRanges>>> = Arc::default();
    let last_rw_fence_bg = Arc::clone(&last_rw_fence);
    let (tx, rx) = crossbeam_channel::unbounded::<Message>();
    let scheduler = std::thread::spawn(move || {
        while let Ok(message) = rx.recv() {
            match message {
                Message::Fence(region, ranges) if region == rw_num => {
                    *last_rw_fence_bg.lock().unwrap() = Some(ranges);
                }
                Message::TailPages(region, _, reply) => {
                    let _ = reply.send(storage::protocol::TailPages {
                        arena: u32::from(region),
                        groups: vec![GROUP],
                        offsets: Vec::new(),
                    });
                }
                Message::ProvisionDualWritable(_, reply) => {
                    let _ = reply.send(None);
                }
                Message::Holders(_, starts, _, reply) => {
                    let _ = reply.send(vec![SegmentHolders::default(); starts.len()]);
                }
                Message::Lends(reply) => {
                    let _ = reply.send(Vec::new());
                }
                Message::DemoteUnheld(_, _, _, reply) => {
                    let _ = reply.send(DemotedUnheld::default());
                }
                Message::Bound(region, units, _, _, reply) => {
                    let reached = resize(&mut pair, &mut number, region, units);
                    let _ = reply.send(Bounded::Reached(reached));
                }
                Message::Resize(region, units, reply) => {
                    let _ = reply.send(resize(&mut pair, &mut number, region, units));
                }
                _ => {}
            }
        }
    });

    let switch_host = Mutex::new(super::reclaim::ReclaimState::default());
    let plans = Mutex::new(Plans::default());
    platform::background::run(platform::Admission::Immediate, |background| {
        let parts = Parts {
            background,
            schedulers: std::slice::from_ref(&tx),
            head: &head,
            binding: &binding,
            switch_host: &switch_host,
            config: &config,
            plans: &plans,
        };

        // Request 2 segments worth of room: `kv_ro` is 100% shared, so the plan must list `kv_rw`
        // tail segments 3 and 2 (NOT `objects = 0`) and keep `kv_rw`'s fence standing.
        let need = 2 * u64::from(SEGMENT_UNITS) * UNIT_BYTES;
        handover::describe_release(&parts, gpu, need, None).unwrap();
        let (steps, complete, _) = stated.lock().unwrap().pop().expect("the plan is stated");
        assert_eq!(steps.len(), 2, "expected 2 kv_rw tail segments: {steps:?}");
        assert!(
            steps.iter().all(|s| s.chain == Some(u64::from(rw_num))),
            "all planned objects must belong to kv_rw: {steps:?}"
        );
        assert!(
            !complete,
            "segment 1 of kv_rw still remains below the 2 planned segments"
        );
        // Synchronize with the scheduler mailbox right after `describe_release` to verify the
        // final fence installed for `kv_rw` was NOT cleared by `unplanned` `kv_ro`.
        let (sync_tx, sync_rx) = crossbeam_channel::bounded(1);
        tx.send(Message::Lends(sync_tx)).unwrap();
        let _ = sync_rx.recv().unwrap();
        let rw_fence = last_rw_fence
            .lock()
            .unwrap()
            .clone()
            .expect("kv_rw must have received a fence");
        assert!(
            !rw_fence.is_empty(),
            "unplanned kv_ro must not clear kv_rw's own tail fence"
        );
        // Once `handover::release` releases all planned objects of `kv_rw`, the obsolete fence
        // must be lifted immediately so `kv_rw` is not starved waiting for sibling GPUs to lift.
        let object_ids: Vec<u64> = steps.iter().map(|s| s.object).collect();
        handover::release(&parts, gpu, 11, &object_ids).unwrap();
        let (sync_tx, sync_rx) = crossbeam_channel::bounded(1);
        tx.send(Message::Lends(sync_tx)).unwrap();
        let _ = sync_rx.recv().unwrap();
        let rw_fence_after_release = last_rw_fence
            .lock()
            .unwrap()
            .clone()
            .expect("kv_rw fence state present");
        assert!(
            rw_fence_after_release.is_empty(),
            "releasing all planned kv_rw objects must lift its obsolete fence immediately"
        );
    });

    {
        let p = peer_pool.lock().unwrap();
        assert_eq!(
            p.owned_count(Subregion::Mutable),
            2,
            "two private kv_rw tail segments released"
        );
        assert_eq!(p.rw_held(), 2);
        assert_eq!(
            p.owned_count(Subregion::Immutable),
            4,
            "shared kv_ro segments remain untouched"
        );
    }
    assert_eq!(*done.lock().unwrap(), vec![11]);

    // When `kv_ro` is unshared and covers `need`, Tier 1 drains `kv_ro` exclusively and never
    // touches `kv_rw`, while `Plans::is_active()` stays true until `handover::lift` clears it.
    assert!(plans.lock().unwrap().is_active());
    handover::lift(std::slice::from_ref(&tx), &plans, gpu);
    assert!(!plans.lock().unwrap().is_active());

    drop(tx);
    scheduler.join().unwrap();
    drop(binding);
    remote.close();
    peer_thread.join().unwrap();
    drop(head);
    drop(server);
}

/// Regression test (`02_to_dp4` / `07_to_dp4`): when unshared `kv_ro` alone covers the requested
/// `need`, `handover::describe_release` must plan exclusively from `kv_ro` (Tier 1) without
/// fencing, querying, or shrinking epoch-private `kv_rw` (Tier 2).
#[test]
fn describe_release_prefers_unshared_kv_ro_over_private_kv_rw_when_ro_covers_need() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    use hlse_core::Machine;
    use hlse_core::dual_pool::{DualPool, DualPoolInput, SlotHandle, Subregion};
    use storage::protocol::ReleaseStep;

    use super::handover::{self, Parts, Plans};
    use crate::executor::messages::{
        DataOperation, FromPeer, MainProcessRequest, MainProcessResponse, OperatedReply, ToPeer,
    };
    use crate::executor::peers::{Liveness, Remote, accept, register};
    use crate::scheduler::SegmentHolders;
    use crate::storage::pool::info::{CacheSegment, CacheTable, DualLayout};

    let server = StorageServer::start();
    let head = head(&server, 1);
    let _pairs = head.open(two_region_dual_open(1)).unwrap();
    let (_, opened) = head.session().unwrap();
    let rw_num = opened.regions[0].0;
    let ro_num = opened.regions[1].0;
    let config = testkit::serving::launch().engine_config;
    let gpu = [0x95_u8; 16];

    let mut pool = DualPool::new(12);
    for (sub, start) in [(Subregion::Immutable, 0u64), (Subregion::Mutable, 100u64)] {
        for id in start..start + 4 {
            pool.take(DualPoolInput::SeedMapped {
                subregion: sub,
                handle: SlotHandle {
                    handle_id: id,
                    owner: sub,
                    column: if sub == Subregion::Immutable { 0 } else { 3 },
                },
            });
            while pool.next().is_some() {}
        }
    }

    let peer_pool = Arc::new(Mutex::new(pool));
    let peer_pool_bg = Arc::clone(&peer_pool);
    let stated: Arc<Mutex<Vec<Vec<ReleaseStep>>>> = Arc::default();
    let stated_bg = Arc::clone(&stated);

    let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.endpoint().to_string();
    let peer_thread = std::thread::spawn(move || {
        let mut channel = register(&address, 1, 1, LONG).unwrap();
        loop {
            let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                continue;
            };
            let operation = match request {
                MainProcessRequest::Data { operation } => operation,
                MainProcessRequest::Close => return,
                other => panic!("unexpected peer request: {other:?}"),
            };
            let p = peer_pool_bg.lock().unwrap();
            let subregion = |region: u8| {
                if region == ro_num {
                    Subregion::Immutable
                } else {
                    Subregion::Mutable
                }
            };
            let reply = match &operation {
                DataOperation::DeviceRooms { .. } => OperatedReply::DeviceRooms(vec![(
                    gpu,
                    crate::process::topology::binding::Room {
                        quota: 1 << 30,
                        free: 1 << 30,
                        elsewhere: 0,
                        quota_deficit: 0,
                    },
                    UNIT_BYTES,
                )]),
                DataOperation::SegmentTables { region, .. } => {
                    let sub = subregion(*region);
                    let mapped = match sub {
                        Subregion::Immutable => p.ro_held() as u32,
                        Subregion::Mutable => p.rw_held() as u32,
                    };
                    let segments = (0..mapped)
                        .map(|ordinal| CacheSegment {
                            epoch: 1,
                            ordinal,
                            units: SEGMENT_UNITS,
                        })
                        .collect();
                    OperatedReply::Tables(vec![Some(CacheTable {
                        segments,
                        held: p.owned_count(sub) as u32,
                        mapped,
                    })])
                }
                DataOperation::DualLayout { region, .. } => {
                    let sub = subregion(*region);
                    let peer_sub = subregion(if *region == ro_num { rw_num } else { ro_num });
                    let (mapped, peer_mapped, peer_region) = if sub == Subregion::Immutable {
                        (p.ro_held(), p.rw_held(), rw_num)
                    } else {
                        (p.rw_held(), p.ro_held(), ro_num)
                    };
                    let (borrowed_slots, aliases) = p.relocation_plan(peer_sub);
                    OperatedReply::DualLayout(Some(DualLayout {
                        peer_region,
                        mapped: mapped as u32,
                        peer_mapped: peer_mapped as u32,
                        peer_borrowed: p.borrowed_by_peer(sub) as u32,
                        peer_borrowed_floor: p.peer_borrowed_floor(sub) as u32,
                        peer_borrowed_slots: borrowed_slots.into_iter().map(|s| s as u32).collect(),
                        peer_relocation_aliases: aliases
                            .into_iter()
                            .map(|(s, d)| (s as u32, d as u32))
                            .collect(),
                        parked_owned: p.parked_owned(sub) as u32,
                        peer_parked_owned: p.parked_owned(peer_sub) as u32,
                        borrowed_tail: p.borrowed_tail_count(sub) as u32,
                        owned: p.owned_count(sub) as u32,
                        seg_units: SEGMENT_UNITS,
                    }))
                }
                DataOperation::ReclaimGpuInfo { .. } => {
                    OperatedReply::ReclaimGpuInfo(crate::storage::client::ReclaimGpuInfo::default())
                }
                DataOperation::ReportReleasePlan { steps, .. } => {
                    stated_bg.lock().unwrap().push(steps.clone());
                    OperatedReply::Unit
                }
                other => panic!("unexpected peer operation: {other:?}"),
            };
            drop(p);
            channel
                .deliver(&FromPeer {
                    id,
                    response: MainProcessResponse::Operated { reply },
                })
                .unwrap();
        }
    });
    let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
    let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
    let binding = WeightBinding::new(
        Vec::new(),
        Target::of(&config, BTreeMap::new()),
        vec![(vec![GROUP], Arc::clone(&remote))],
    );

    let rw_queried = Arc::new(AtomicBool::new(false));
    let rw_queried_bg = Arc::clone(&rw_queried);
    let (tx, rx) = crossbeam_channel::unbounded::<Message>();
    let scheduler = std::thread::spawn(move || {
        while let Ok(message) = rx.recv() {
            match message {
                Message::TailPages(region, _, reply) => {
                    if region == rw_num {
                        rw_queried_bg.store(true, Ordering::SeqCst);
                    }
                    let _ = reply.send(storage::protocol::TailPages {
                        arena: u32::from(region),
                        groups: vec![GROUP],
                        offsets: Vec::new(),
                    });
                }
                Message::ProvisionDualWritable(_, reply) => {
                    let _ = reply.send(None);
                }
                Message::Holders(region, starts, _, reply) => {
                    if region == rw_num {
                        rw_queried_bg.store(true, Ordering::SeqCst);
                    }
                    let _ = reply.send(vec![SegmentHolders::default(); starts.len()]);
                }
                Message::Lends(reply) => {
                    let _ = reply.send(Vec::new());
                }
                _ => {}
            }
        }
    });

    let switch_host = Mutex::new(super::reclaim::ReclaimState::default());
    let plans = Mutex::new(Plans::default());
    platform::background::run(platform::Admission::Immediate, |background| {
        let parts = Parts {
            background,
            schedulers: std::slice::from_ref(&tx),
            head: &head,
            binding: &binding,
            switch_host: &switch_host,
            config: &config,
            plans: &plans,
        };
        let need = 2 * u64::from(SEGMENT_UNITS) * UNIT_BYTES;
        handover::describe_release(&parts, gpu, need, None).unwrap();
    });

    let steps = stated.lock().unwrap().pop().expect("the plan is stated");
    assert_eq!(steps.len(), 2);
    assert!(
        steps.iter().all(|s| s.chain == Some(u64::from(ro_num))),
        "unshared kv_ro must be drained before touching private kv_rw: {steps:?}"
    );
    assert!(
        !rw_queried.load(Ordering::SeqCst),
        "kv_rw must not be queried for TailPages/Holders when kv_ro covers need"
    );

    drop(tx);
    scheduler.join().unwrap();
    drop(binding);
    remote.close();
    peer_thread.join().unwrap();
    drop(head);
    drop(server);
}

/// A `DescribeRelease` superseded by a wire-later `Event::LiftReclaim` must immediately send an
/// empty `ReleasePlan` (satisfying `HandoverBook::stale_describes`) without sending any scheduler
/// `Fence` / `Holders` / `DemoteUnheld` / `Bound` messages or activating `Plans`, while a later
/// `DescribeRelease` stamped after the lift runs normally.
#[test]
fn describe_release_superseded_by_wire_later_lift_short_circuits_with_empty_plan() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use hlse_core::Machine;
    use hlse_core::dual_pool::{DualPool, DualPoolInput, SlotHandle, Subregion};
    use storage::protocol::ReleaseStep;

    use super::handover::{self, Parts, Plans};
    use crate::executor::messages::{
        DataOperation, FromPeer, MainProcessRequest, MainProcessResponse, OperatedReply, ToPeer,
    };
    use crate::executor::peers::{Liveness, Remote, accept, register};
    use crate::scheduler::SegmentHolders;
    use crate::storage::pool::info::{CacheSegment, CacheTable, DualLayout};

    let server = StorageServer::start();
    let head = head(&server, 1);
    let _pairs = head.open(two_region_dual_open(1)).unwrap();
    let (_, opened) = head.session().unwrap();
    let rw_num = opened.regions[0].0;
    let ro_num = opened.regions[1].0;
    let config = testkit::serving::launch().engine_config;
    let gpu = [0x96_u8; 16];

    let mut pool = DualPool::new(12);
    for (sub, start) in [(Subregion::Immutable, 0u64), (Subregion::Mutable, 100u64)] {
        for id in start..start + 4 {
            pool.take(DualPoolInput::SeedMapped {
                subregion: sub,
                handle: SlotHandle {
                    handle_id: id,
                    owner: sub,
                    column: if sub == Subregion::Immutable { 0 } else { 3 },
                },
            });
            while pool.next().is_some() {}
        }
    }

    type StatedPlan = (Vec<ReleaseStep>, bool, usize);

    let peer_pool = Arc::new(Mutex::new(pool));
    let peer_pool_bg = Arc::clone(&peer_pool);
    let stated: Arc<Mutex<Vec<StatedPlan>>> = Arc::default();
    let stated_bg = Arc::clone(&stated);

    let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.endpoint().to_string();
    let peer_thread = std::thread::spawn(move || {
        let mut channel = register(&address, 1, 1, LONG).unwrap();
        loop {
            let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                continue;
            };
            let operation = match request {
                MainProcessRequest::Data { operation } => operation,
                MainProcessRequest::Close => return,
                other => panic!("unexpected peer request: {other:?}"),
            };
            let p = peer_pool_bg.lock().unwrap();
            let subregion = |region: u8| {
                if region == ro_num {
                    Subregion::Immutable
                } else {
                    Subregion::Mutable
                }
            };
            let reply = match &operation {
                DataOperation::DeviceRooms { .. } => OperatedReply::DeviceRooms(vec![(
                    gpu,
                    crate::process::topology::binding::Room {
                        quota: 1 << 30,
                        free: 1 << 30,
                        elsewhere: 0,
                        quota_deficit: 0,
                    },
                    UNIT_BYTES,
                )]),
                DataOperation::SegmentTables { region, .. } => {
                    let sub = subregion(*region);
                    let mapped = match sub {
                        Subregion::Immutable => p.ro_held() as u32,
                        Subregion::Mutable => p.rw_held() as u32,
                    };
                    let segments = (0..mapped)
                        .map(|ordinal| CacheSegment {
                            epoch: 1,
                            ordinal,
                            units: SEGMENT_UNITS,
                        })
                        .collect();
                    OperatedReply::Tables(vec![Some(CacheTable {
                        segments,
                        held: p.owned_count(sub) as u32,
                        mapped,
                    })])
                }
                DataOperation::DualLayout { region, .. } => {
                    let sub = subregion(*region);
                    let peer_sub = subregion(if *region == ro_num { rw_num } else { ro_num });
                    let (mapped, peer_mapped, peer_region) = if sub == Subregion::Immutable {
                        (p.ro_held(), p.rw_held(), rw_num)
                    } else {
                        (p.rw_held(), p.ro_held(), ro_num)
                    };
                    let (borrowed_slots, aliases) = p.relocation_plan(peer_sub);
                    OperatedReply::DualLayout(Some(DualLayout {
                        peer_region,
                        mapped: mapped as u32,
                        peer_mapped: peer_mapped as u32,
                        peer_borrowed: p.borrowed_by_peer(sub) as u32,
                        peer_borrowed_floor: p.peer_borrowed_floor(sub) as u32,
                        peer_borrowed_slots: borrowed_slots.into_iter().map(|s| s as u32).collect(),
                        peer_relocation_aliases: aliases
                            .into_iter()
                            .map(|(s, d)| (s as u32, d as u32))
                            .collect(),
                        parked_owned: p.parked_owned(sub) as u32,
                        peer_parked_owned: p.parked_owned(peer_sub) as u32,
                        borrowed_tail: p.borrowed_tail_count(sub) as u32,
                        owned: p.owned_count(sub) as u32,
                        seg_units: SEGMENT_UNITS,
                    }))
                }
                DataOperation::ReclaimGpuInfo { .. } => {
                    OperatedReply::ReclaimGpuInfo(crate::storage::client::ReclaimGpuInfo::default())
                }
                DataOperation::ReportReleasePlan {
                    steps,
                    complete,
                    lends,
                    ..
                } => {
                    stated_bg
                        .lock()
                        .unwrap()
                        .push((steps.clone(), *complete, lends.len()));
                    OperatedReply::Unit
                }
                other => panic!("unexpected peer operation: {other:?}"),
            };
            drop(p);
            channel
                .deliver(&FromPeer {
                    id,
                    response: MainProcessResponse::Operated { reply },
                })
                .unwrap();
        }
    });

    let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
    let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
    let binding = WeightBinding::new(
        Vec::new(),
        Target::of(&config, BTreeMap::new()),
        vec![(vec![GROUP], Arc::clone(&remote))],
    );
    binding.record_peer_gpu(1, gpu);

    let scheduler_msgs = Arc::new(AtomicUsize::new(0));
    let scheduler_msgs_bg = Arc::clone(&scheduler_msgs);
    let (tx, rx) = crossbeam_channel::unbounded();
    let scheduler = std::thread::spawn(move || {
        while let Ok(message) = rx.recv() {
            scheduler_msgs_bg.fetch_add(1, Ordering::SeqCst);
            match message {
                Message::TailPages(region, _, reply) => {
                    let _ = reply.send(storage::protocol::TailPages {
                        arena: u32::from(region),
                        groups: vec![GROUP],
                        offsets: Vec::new(),
                    });
                }
                Message::ProvisionDualWritable(_, reply) => {
                    let _ = reply.send(None);
                }
                Message::Holders(_, starts, _, reply) => {
                    let _ = reply.send(vec![SegmentHolders::default(); starts.len()]);
                }
                Message::Lends(reply) => {
                    let _ = reply.send(Vec::new());
                }
                _ => {}
            }
        }
    });

    let switch_host = Mutex::new(super::reclaim::ReclaimState::default());
    let plans = Mutex::new(Plans::default());
    let need = 2 * u64::from(SEGMENT_UNITS) * UNIT_BYTES;

    // 1. DescribeRelease arrives (`seq1`), then LiftReclaim arrives strictly later in wire order.
    let seq1 = plans.lock().unwrap().record_describe();
    plans.lock().unwrap().record_lift(gpu);

    platform::background::run(platform::Admission::Immediate, |background| {
        let parts = Parts {
            background,
            schedulers: std::slice::from_ref(&tx),
            head: &head,
            binding: &binding,
            switch_host: &switch_host,
            config: &config,
            plans: &plans,
        };
        handover::describe_release(&parts, gpu, need, Some(seq1)).unwrap();
    });

    let (steps, complete, lends) = stated
        .lock()
        .unwrap()
        .pop()
        .expect("superseded describe_release must still reply with empty ReleasePlan");
    assert!(steps.is_empty());
    assert!(!complete);
    assert_eq!(lends, 0);
    assert_eq!(
        scheduler_msgs.load(Ordering::SeqCst),
        0,
        "superseded describe_release must send zero scheduler messages"
    );
    assert!(
        !plans.lock().unwrap().is_active(),
        "superseded describe_release must not leave Plans active"
    );

    // 2. A fresh DescribeRelease arriving strictly after the lift (`seq2`) runs normally.
    let seq2 = plans.lock().unwrap().record_describe();
    platform::background::run(platform::Admission::Immediate, |background| {
        let parts = Parts {
            background,
            schedulers: std::slice::from_ref(&tx),
            head: &head,
            binding: &binding,
            switch_host: &switch_host,
            config: &config,
            plans: &plans,
        };
        handover::describe_release(&parts, gpu, need, Some(seq2)).unwrap();
    });

    let (steps, _, _) = stated
        .lock()
        .unwrap()
        .pop()
        .expect("fresh describe_release after lift must state its plan");
    assert_eq!(steps.len(), 2);
    assert!(steps.iter().all(|s| s.chain == Some(u64::from(ro_num))));
    assert!(plans.lock().unwrap().is_active());

    drop(tx);
    scheduler.join().unwrap();
    drop(binding);
    remote.close();
    peer_thread.join().unwrap();
    drop(head);
    drop(server);
}

/// Regression for E08 `ranks disagree on dual-arena reclaim state`:
/// Every `writable_of` (`dual_layout`) snapshot inside `handover::describe_release` must hold
/// `WeightBinding::restructuring_groups(&region.groups)` so a concurrent peer `kv_rw` grow
/// updating ranks/hosts one by one under `restructuring_groups` can never be observed half-way
/// through (`peer_mapped: 4 vs 6`).
#[test]
fn describe_release_serializes_writable_of_behind_restructuring_during_concurrent_peer_grow() {
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::{Arc, Mutex};

    use storage::protocol::ReleaseStep;

    use super::handover::{self, Parts, Plans};
    use crate::executor::messages::{
        DataOperation, FromPeer, MainProcessRequest, MainProcessResponse, OperatedReply, ToPeer,
    };
    use crate::executor::peers::{Liveness, Remote, accept, register};
    use crate::scheduler::SegmentHolders;
    use crate::storage::pool::info::{CacheSegment, CacheTable, DualLayout};

    let server = StorageServer::start();
    let head = head(&server, 1);
    let _pairs = head.open(two_region_dual_open(1)).unwrap();
    let (_, opened) = head.session().unwrap();
    let rw_num = opened.regions[0].0;
    let ro_num = opened.regions[1].0;
    let config = testkit::serving::launch().engine_config;
    let gpu = [0x97_u8; 16];

    type StatedPlan = (Vec<ReleaseStep>, bool, usize);

    let rw_mapped_1 = Arc::new(AtomicU32::new(4));
    let rw_mapped_2 = Arc::new(AtomicU32::new(4));
    let stated: Arc<Mutex<Vec<StatedPlan>>> = Arc::default();

    let spawn_peer =
        |peer_rank: u32, rw_mapped: Arc<AtomicU32>, stated_bg: Arc<Mutex<Vec<StatedPlan>>>| {
            let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
            let address = listener.endpoint().to_string();
            let thread = std::thread::spawn(move || {
                let mut channel = register(&address, peer_rank, 1, LONG).unwrap();
                loop {
                    let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                        continue;
                    };
                    let operation = match request {
                        MainProcessRequest::Data { operation } => operation,
                        MainProcessRequest::Close => return,
                        other => panic!("unexpected peer request: {other:?}"),
                    };
                    let cur_rw = rw_mapped.load(Ordering::Acquire);
                    let cur_ro = 4_u32;
                    let reply = match &operation {
                        DataOperation::DeviceRooms { .. } => OperatedReply::DeviceRooms(vec![(
                            gpu,
                            crate::process::topology::binding::Room {
                                quota: 1 << 30,
                                free: 1 << 30,
                                elsewhere: 0,
                                quota_deficit: 0,
                            },
                            UNIT_BYTES,
                        )]),
                        DataOperation::SegmentTables { region, .. } => {
                            let mapped = if *region == ro_num { cur_ro } else { cur_rw };
                            let segments = (0..mapped)
                                .map(|ordinal| CacheSegment {
                                    epoch: 1,
                                    ordinal,
                                    units: SEGMENT_UNITS,
                                })
                                .collect();
                            OperatedReply::Tables(vec![Some(CacheTable {
                                segments,
                                held: mapped,
                                mapped,
                            })])
                        }
                        DataOperation::DualLayout { region, .. } => {
                            let (mapped, peer_mapped, peer_region) = if *region == ro_num {
                                (cur_ro, cur_rw, rw_num)
                            } else {
                                (cur_rw, cur_ro, ro_num)
                            };
                            OperatedReply::DualLayout(Some(DualLayout {
                                peer_region,
                                mapped,
                                peer_mapped,
                                peer_borrowed: 0,
                                peer_borrowed_floor: peer_mapped,
                                peer_borrowed_slots: Vec::new(),
                                peer_relocation_aliases: Vec::new(),
                                parked_owned: 0,
                                peer_parked_owned: 0,
                                borrowed_tail: 0,
                                owned: mapped,
                                seg_units: SEGMENT_UNITS,
                            }))
                        }
                        DataOperation::ReclaimGpuInfo { .. } => OperatedReply::ReclaimGpuInfo(
                            crate::storage::client::ReclaimGpuInfo::default(),
                        ),
                        DataOperation::ReportReleasePlan {
                            steps,
                            complete,
                            lends,
                            ..
                        } => {
                            stated_bg
                                .lock()
                                .unwrap()
                                .push((steps.clone(), *complete, lends.len()));
                            OperatedReply::Unit
                        }
                        other => panic!("unexpected peer operation: {other:?}"),
                    };
                    channel
                        .deliver(&FromPeer {
                            id,
                            response: MainProcessResponse::Operated { reply },
                        })
                        .unwrap();
                }
            });
            let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
            let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
            (remote, thread)
        };

    let (remote1, thread1) = spawn_peer(1, Arc::clone(&rw_mapped_1), Arc::clone(&stated));
    let (remote2, thread2) = spawn_peer(2, Arc::clone(&rw_mapped_2), Arc::clone(&stated));
    let binding = Arc::new(WeightBinding::new(
        Vec::new(),
        Target::of(&config, BTreeMap::new()),
        vec![
            (vec![GROUP], Arc::clone(&remote1)),
            (vec![GROUP], Arc::clone(&remote2)),
        ],
    ));
    binding.record_peer_gpu(1, gpu);
    binding.record_peer_gpu(2, gpu);

    let (holders_tx, holders_rx) = crossbeam_channel::bounded::<()>(1);
    let (torn_tx, torn_rx) = crossbeam_channel::bounded::<()>(1);
    let (tx, rx) = crossbeam_channel::unbounded();
    let scheduler = std::thread::spawn(move || {
        let mut triggered_grow = false;
        while let Ok(message) = rx.recv() {
            match message {
                Message::TailPages(region, _, reply) => {
                    let _ = reply.send(storage::protocol::TailPages {
                        arena: u32::from(region),
                        groups: vec![GROUP],
                        offsets: Vec::new(),
                    });
                }
                Message::ProvisionDualWritable(_, reply) => {
                    let _ = reply.send(None);
                }
                Message::Holders(_, starts, _, reply) => {
                    if !triggered_grow {
                        triggered_grow = true;
                        let _ = holders_tx.send(());
                        // Wait until the concurrent grow holds `restructuring_groups` with peer 1
                        // already updated to 6 while peer 2 is still at 4, then let
                        // `describe_release` advance straight into `fence_writable`/`writable_of`.
                        let _ = torn_rx.recv_timeout(LONG);
                    }
                    let _ = reply.send(vec![SegmentHolders::default(); starts.len()]);
                }
                Message::Lends(reply) => {
                    let _ = reply.send(Vec::new());
                }
                _ => {}
            }
        }
    });

    let binding_grow = Arc::clone(&binding);
    let rw1_grow = Arc::clone(&rw_mapped_1);
    let rw2_grow = Arc::clone(&rw_mapped_2);
    let grow_thread = std::thread::spawn(move || {
        holders_rx.recv_timeout(LONG).unwrap();
        let _held = binding_grow.restructuring_groups(&[GROUP]);
        // Torn mid-grow window: peer 1 updated to 6 while peer 2 is still at 4.
        rw1_grow.store(6, Ordering::Release);
        torn_tx.send(()).unwrap();
        std::thread::sleep(Duration::from_millis(120));
        rw2_grow.store(6, Ordering::Release);
    });

    let switch_host = Mutex::new(super::reclaim::ReclaimState::default());
    let plans = Mutex::new(Plans::default());
    let need = 2 * u64::from(SEGMENT_UNITS) * UNIT_BYTES;
    let seq = plans.lock().unwrap().record_describe();

    platform::background::run(platform::Admission::Immediate, |background| {
        let parts = Parts {
            background,
            schedulers: std::slice::from_ref(&tx),
            head: &head,
            binding: &binding,
            switch_host: &switch_host,
            config: &config,
            plans: &plans,
        };
        handover::describe_release(&parts, gpu, need, Some(seq)).expect(
            "describe_release must serialize behind restructuring_groups without torn read",
        );
    });

    grow_thread.join().unwrap();
    let (steps, _, _) = stated
        .lock()
        .unwrap()
        .pop()
        .expect("describe_release must state its release plan");
    assert_eq!(steps.len(), 2);

    drop(tx);
    scheduler.join().unwrap();
    drop(binding);
    remote1.close();
    remote2.close();
    thread1.join().unwrap();
    thread2.join().unwrap();
    drop(head);
    drop(server);
}

/// Regression for 2-wave EPLB `StartExperts -> shrink_for_limits` dual-arena starvation:
/// `kv_ro` (immutable) must be planned and compacted (`BoundMode::Compact`) strictly before
/// writable `kv_rw`. When `kv_ro` alone covers the requested staging headroom (e.g. 20-layer EPLB
/// wave needing 36.58 GB on a GPU with 68 GB `kv_ro` and 1.8 GB `kv_rw`), `kv_rw` is untouched
/// (`plan_region_shrink_first == None`) and never receives a starving `Message::Bound`.
#[test]
fn shrink_for_limits_orders_kv_ro_before_kv_rw_and_compacts_kv_ro() {
    let open = two_region_dual_open(1);
    let dual_mutable = super::super::epoch::dual_mutable_regions(&open);
    let dual_immutable = super::super::epoch::dual_immutable_regions(&open);
    assert!(dual_mutable.contains(&0));
    assert!(!dual_mutable.contains(&1));
    assert!(!dual_immutable.contains(&0));
    assert!(dual_immutable.contains(&1));

    let ordered =
        super::order_shrink_regions(super::super::epoch::kv_regions(&open), &dual_mutable);
    assert_eq!(
        ordered,
        vec![1, 0],
        "immutable kv_ro (1) must be planned ahead of writable kv_rw (0)"
    );

    // Bound mode selection: dual-arena `kv_ro` uses `BoundMode::Compact` when `!demote`, while
    // `kv_rw` / single-arena keeps `BoundMode::Wait` and `demote = true` always uses `Yield`.
    assert!(matches!(
        super::shrink_bound_mode(false, true),
        crate::scheduler::BoundMode::Compact
    ));
    assert!(matches!(
        super::shrink_bound_mode(false, false),
        crate::scheduler::BoundMode::Wait
    ));
    assert!(matches!(
        super::shrink_bound_mode(true, true),
        crate::scheduler::BoundMode::Yield
    ));
    assert!(matches!(
        super::shrink_bound_mode(true, false),
        crate::scheduler::BoundMode::Yield
    ));

    // Mirror the live 2-wave EPLB segment layout on a single GPU:
    // - `kv_rw`: 7 segments (~1.8 GiB)
    // - `kv_ro`: 253 segments (~67.9 GiB)
    // - Wave 2 needs 137 segments (~36.8 GiB) with 0 free quota headroom.
    let seg_bytes = 256_u64 * 1024 * 1024;
    let make_table = |segs: u32| -> storage::runtime::Segments {
        (0..segs)
            .map(|ordinal| (storage::Segment { epoch: 1, ordinal }, ordinal, 1))
            .collect()
    };
    let rw_table = make_table(7);
    let ro_table = make_table(253);
    let gpu = [0x42_u8; 16];
    let room = crate::storage::capacity::Room {
        quota: 0,
        quota_deficit: 0,
        free: 300 * seg_bytes,
        elsewhere: 0,
    };
    let rooms = vec![(gpu, room, seg_bytes)];

    // Case 1: Wave 2 (137 segments needed) fits inside `kv_ro` alone -> `kv_ro` releases 137 tail
    // segments (`first = 116`) and `kv_rw` plans `None` (completely untouched).
    let wave2_need = 137 * seg_bytes;
    let mut freed_by_gpu = BTreeMap::new();
    let mut planned = Vec::new();
    for index in &ordered {
        let table = if *index == 1 { &ro_table } else { &rw_table };
        if let Some(first) =
            super::plan_region_shrink_first(table, &rooms, &freed_by_gpu, &|_| wave2_need)
        {
            let released: u64 = table[first..].iter().map(|&(_, _, u)| u64::from(u)).sum();
            *freed_by_gpu.entry(gpu).or_insert(0) += released * seg_bytes;
            planned.push((*index, first));
        }
    }
    assert_eq!(
        planned,
        vec![(1, 116)],
        "kv_ro alone must satisfy wave 2 while leaving writable kv_rw completely untouched"
    );

    // Case 2: Larger demand (254 segments needed > 252 releasable in `kv_ro`, <= 258 across both)
    // takes `kv_ro` down to segment 0 first and only takes the remaining 2 segments from `kv_rw`.
    let big_need = 254 * seg_bytes;
    let mut freed_big = BTreeMap::new();
    let mut planned_big = Vec::new();
    for index in &ordered {
        let table = if *index == 1 { &ro_table } else { &rw_table };
        if let Some(first) =
            super::plan_region_shrink_first(table, &rooms, &freed_big, &|_| big_need)
        {
            let released: u64 = table[first..].iter().map(|&(_, _, u)| u64::from(u)).sum();
            *freed_big.entry(gpu).or_insert(0) += released * seg_bytes;
            planned_big.push((*index, first));
        }
    }
    assert_eq!(
        planned_big,
        vec![(1, 1), (0, 5)],
        "kv_ro must exhaust its releasable tail before touching only the exact deficit on kv_rw"
    );
}
