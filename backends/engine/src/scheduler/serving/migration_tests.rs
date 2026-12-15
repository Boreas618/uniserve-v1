//! Behavioral regression tests for intra-engine group migration (`Migrate`):
//! - shortage parking, retry, and deferred old-group slot release (`HANDOFF.md:265-272`)
//! - deferred owner switch until `Lend` succeeds and zero-leak cleanup on failure (`HANDOFF.md:797-802`)
//! - complete state reclamation on mid-migration cancellation across all stages (`HANDOFF.md:274-281`)

use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;

use arc_swap::ArcSwap;
use crossbeam_channel::{Receiver, unbounded};
use hlse_core::Machine as _;
use hlse_core::serving::Input;
use proto::config::{DeviceKind, SchedulerConfig, WorkerGroupConfig};
use proto::request::{
    CachePolicy, Event, FinishReason, GenerationLimits, GenerationRequest, Request, RequestId,
    SamplingParams,
};
use service::lock;
use storage::runtime::{
    Cause, Class, Completion, Context, Group, GroupId, Medium, Open, Opened, OwnerId, Region,
    Registers, Request as PoolRequest, RequestId as PoolRequestId, Segments, TransportCode,
    VERSIONS,
};
use storage::{Key, QueuePair};

use crate::batch::capacity::CapturedShapes;
use crate::batch::{
    BatchOutput, CallOutput, CallStatus, Generations, Numerics, ScheduleOutput, Shape, StepMode,
    TimingCounters,
};
use crate::scheduler::tests::{built_in, capacity, tuned};
use crate::scheduler::{Executor, Message, Output, Scheduler};
use hlse_core::contexts::ContextDecl;

type SharedBatches = Arc<Mutex<Vec<ScheduleOutput>>>;
type SharedStamped = Arc<Mutex<Vec<PoolRequest>>>;

struct RecordingExecutor {
    batches: SharedBatches,
    stamped: SharedStamped,
}

impl RecordingExecutor {
    fn new() -> (Self, SharedBatches, SharedStamped) {
        let batches = Arc::new(Mutex::new(Vec::new()));
        let stamped = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                batches: Arc::clone(&batches),
                stamped: Arc::clone(&stamped),
            },
            batches,
            stamped,
        )
    }
}

impl Executor for RecordingExecutor {
    fn submit(&self, batch: ScheduleOutput) {
        lock(&self.batches).push(batch);
    }

    fn map(&self, _: GroupId, _: Vec<crate::scheduler::Mapping>) {}

    fn stamp(&self, _group: GroupId, requests: Vec<PoolRequest>) {
        lock(&self.stamped).extend(requests);
    }
}

fn cached_builtins() -> registry::Module {
    static BUILTINS: LazyLock<registry::Module> = LazyLock::new(|| built_in().0);
    BUILTINS.clone()
}

struct TwoGroupFixture {
    sched: Scheduler,
    pool: QueuePair,
    batches: Arc<Mutex<Vec<ScheduleOutput>>>,
    stamped: Arc<Mutex<Vec<PoolRequest>>>,
    out_rx: Receiver<Output>,
    next_slot: [u32; 2],
}

impl TwoGroupFixture {
    fn new(lease: Option<Duration>) -> Self {
        Self::build(lease, true, 0)
    }

    fn new_attention_only(lease: Option<Duration>) -> Self {
        Self::build(lease, false, 0)
    }

    fn new_speculating(drafts: usize) -> Self {
        Self::build(Some(Duration::from_secs(30)), false, drafts)
    }

    fn build(lease: Option<Duration>, hybrid: bool, draft_tokens: usize) -> Self {
        let mut pool_pair = QueuePair::create(1 << 20, 1).expect("QueuePair::create");
        let sched_pair =
            QueuePair::open(pool_pair.duplicate().expect("QueuePair::duplicate"), true)
                .expect("QueuePair::open");
        let mut scratch = Vec::new();
        while pool_pair.next_request(&mut scratch).expect("drain init") {}

        let block_size = 16u32;
        let mut classes = vec![Class {
            units: 1,
            host: None,
            tensors: [1; 32],
            encoding: [0x11; 32],
            context: Some(Context::Appended {
                positions: block_size,
            }),
            pages: vec![(64, 64)],
        }];
        if hybrid {
            classes.push(Class {
                units: 1,
                host: None,
                tensors: [2; 32],
                encoding: [0x22; 32],
                context: Some(Context::Overwritten),
                pages: vec![(64, 64)],
            });
        }
        let trajectory = classes.len() as u8;
        classes.push(Class {
            units: 0,
            host: None,
            tensors: [0; 32],
            encoding: [0; 32],
            context: None,
            pages: Vec::new(),
        });
        let regions = vec![
            Region {
                name: "kv-g0".to_owned(),
                tier: Medium::Device,
                space: "kv-g0".to_owned(),
                unit_bytes: 64,
                part_bytes: 64,
                reserved: 0,
                units: 128,
                limit: 128,
                segments: Vec::new(),
                memory: String::new(),
            },
            Region {
                name: "kv-g1".to_owned(),
                tier: Medium::Device,
                space: "kv-g1".to_owned(),
                unit_bytes: 64,
                part_bytes: 64,
                reserved: 0,
                units: 128,
                limit: 128,
                segments: Vec::new(),
                memory: String::new(),
            },
        ];
        let g0_regions = if hybrid {
            vec![vec![0], vec![0], Vec::new()]
        } else {
            vec![vec![0], Vec::new()]
        };
        let g1_regions = if hybrid {
            vec![vec![1], vec![1], Vec::new()]
        } else {
            vec![vec![1], Vec::new()]
        };
        let open = Open {
            oldest: VERSIONS.oldest(),
            newest: Some(VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions,
            classes,
            trajectory,
            groups: vec![
                Group {
                    id: GroupId(0),
                    memory: "mem-g0".to_owned(),
                    slots: 8,
                    regions: g0_regions,
                    receives: Vec::new(),
                    parts: Vec::new(),
                },
                Group {
                    id: GroupId(1),
                    memory: "mem-g1".to_owned(),
                    slots: 8,
                    regions: g1_regions,
                    receives: Vec::new(),
                    parts: Vec::new(),
                },
            ],
            schedulers: vec![vec![GroupId(0), GroupId(1)]],
        };
        let opened = Opened {
            regions: vec![(0, 128), (1, 128)],
            segments: vec![Segments::default(); 2],
            limits: vec![128, 128],
            registers: vec![Registers {
                completed: vec![0, 0],
            }],
            session: 7,
            version: Some(VERSIONS.newest()),
            transports: vec![TransportCode(0)],
        };

        let make_cap = || {
            let mut cap = capacity();
            cap.slots = 8;
            cap.call_window = 1;
            cap.kv_cache = Some(proto::config::KvCacheConfig {
                block_size: std::num::NonZeroU32::new(16),
                host_tier: false,
                ..proto::config::KvCacheConfig::default()
            });
            if draft_tokens > 0 {
                let stride = 1 + draft_tokens as u32;
                cap.functions.insert("forward".to_owned(), 8);
                cap.functions.insert("verify".to_owned(), 8);
                cap.buckets = CapturedShapes::from(vec![
                    Shape::step("forward", StepMode::PREFILL_GREEDY, 8, 64),
                    Shape::step("forward", StepMode::PREFILL_WRITE, 8, 64),
                    Shape::step("forward", StepMode::PREFILL_OUTPUT, 8, 64),
                    Shape::step("verify", StepMode::DECODE_GREEDY, 8, 8 * stride),
                    Shape::step("verify", StepMode::DECODE_SAMPLED, 8, 8 * stride),
                ]);
            } else {
                cap.functions.insert("prefill".to_owned(), 8);
                cap.functions.insert("decode".to_owned(), 8);
                cap.buckets = CapturedShapes::from(vec![
                    Shape::prefill(8, 64, StepMode::PREFILL_GREEDY),
                    Shape::prefill(8, 64, StepMode::PREFILL_WRITE),
                    Shape::prefill(8, 64, StepMode::PREFILL_OUTPUT),
                    Shape::decode(8, true),
                    Shape::decode(8, false),
                ]);
            }
            cap.cache_groups = if hybrid {
                vec![(ContextDecl::append(), 16), (ContextDecl::overwrite(), 16)]
            } else {
                vec![(ContextDecl::append(), 16)]
            };
            cap.seeds = if hybrid {
                vec![Key([0x11; 32]), Key([0x22; 32])]
            } else {
                vec![Key([0x11; 32])]
            };
            cap
        };

        let group_cfgs = WorkerGroupConfig::data_parallel(
            &["localhost".to_owned()],
            DeviceKind::Cpu,
            2,
            1,
            2,
            BTreeMap::new(),
        );
        let groups: Vec<_> = group_cfgs
            .into_iter()
            .map(|cfg| (cfg, make_cap()))
            .collect();
        assert_eq!(groups.len(), 2);

        let tuning_arc = tuned();
        let mut tuning = (**tuning_arc.load()).clone();
        tuning.prefix_caching = true;
        tuning.lease = lease;
        let tuning_arc = Arc::new(ArcSwap::from_pointee(tuning));

        let builtins = cached_builtins();
        let (executor, batches, stamped) = RecordingExecutor::new();
        let (out_tx, out_rx) = unbounded();
        let mut sched = Scheduler::new(
            SchedulerConfig {
                max_running_requests: 16,
                lease,
                draft_tokens,
                ..Default::default()
            },
            GenerationLimits {
                features: proto::request::GenerationFeatures::UNDERSTANDING,
                ..GenerationLimits::default()
            },
            &open,
            &opened,
            0,
            sched_pair,
            groups,
            (builtins, None, Numerics(Key([0xAA; 32]))),
            Box::new(executor),
            out_tx,
            Arc::new(Generations::new(1, 1)),
            tuning_arc,
        )
        .expect("construct two-group test scheduler");

        // Drain initial List if emitted.
        sched.step();
        let mut fix = Self {
            sched,
            pool: pool_pair,
            batches,
            stamped,
            out_rx,
            next_slot: [0, 0],
        };
        let init_reqs = fix.drain_pool_requests();
        for (id, req) in init_reqs {
            if matches!(req, PoolRequest::List) {
                fix.push_completion(id, Completion::Listing { keys: Vec::new() });
            }
        }
        fix.sched.step();
        fix
    }

    fn drain_pool_requests(&mut self) -> Vec<(PoolRequestId, PoolRequest)> {
        // Flush any stamped requests that the executor intercepted back onto the pool queue.
        let stamped = std::mem::take(&mut *lock(&self.stamped));
        if !stamped.is_empty() {
            self.sched.apply(Message::Submit(stamped));
            self.sched.step();
        }
        let mut out = Vec::new();
        let mut record = Vec::new();
        while self.pool.next_request(&mut record).expect("next_request") {
            out.push(PoolRequest::decode(&record).expect("decode PoolRequest"));
        }
        out
    }

    fn flush_stamped_for(&mut self, _group: GroupId) -> Vec<(PoolRequestId, PoolRequest)> {
        let stamped = std::mem::take(&mut *lock(&self.stamped));
        if !stamped.is_empty() {
            self.sched.apply(Message::Submit(stamped));
            self.sched.step();
        }
        let mut out = Vec::new();
        let mut record = Vec::new();
        while self.pool.next_request(&mut record).expect("next_request") {
            out.push(PoolRequest::decode(&record).expect("decode PoolRequest"));
        }
        out
    }

    fn push_completion(&mut self, id: PoolRequestId, completion: Completion) {
        let mut record = Vec::new();
        completion.encode(id, &mut record);
        assert!(self.pool.complete(&record).expect("complete"));
    }

    fn take_batches(&self) -> Vec<ScheduleOutput> {
        std::mem::take(&mut *lock(&self.batches))
    }

    fn drain_outputs(&self) -> Vec<Output> {
        let mut out = Vec::new();
        while let Ok(item) = self.out_rx.try_recv() {
            out.push(item);
        }
        out
    }

    fn submit_request(&mut self, id: u64, prompt: Vec<u32>, max_tokens: usize) {
        let req = Request::Generation(Box::new(GenerationRequest {
            request_id: RequestId(id),
            prompt_token_ids: prompt,
            multimodal_inputs: Default::default(),
            sampling: SamplingParams::default(),
            max_und_tokens: max_tokens,
            priority: 0,
            cache: CachePolicy::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: None,
            extras: Default::default(),
            trace: 0,
        }));
        self.sched.apply(Message::AddRequest(
            req,
            std::num::NonZeroU32::new(64).expect("nonzero window"),
            Vec::new(),
        ));
    }

    /// Drives request `id` through admission, prefill, and shared-block commits on Group 0 so it
    /// is running, idle (no steps in flight), holding committed shared blocks and an overwritten
    /// live state page on Group 0. Returns `(owner, committed_keys)`.
    fn land_prefill_on_group0(&mut self, id: u64, prompt: Vec<u32>) -> (OwnerId, Vec<Key>) {
        self.submit_request(id, prompt, 16);
        let mut owner: Option<OwnerId> = None;
        let mut committed_keys = Vec::new();
        let mut prefill_completed = false;

        for _ in 0..16 {
            self.sched.step();
            let reqs = self.flush_stamped_for(GroupId(0));
            let mut progress = !reqs.is_empty();
            for (pid, req) in reqs {
                match req {
                    PoolRequest::Attach { owner: o, group } => {
                        let g = group.0 as usize;
                        let slot = self.next_slot[g];
                        self.next_slot[g] += 1;
                        if owner.is_none() && g == 0 {
                            owner = Some(o);
                        }
                        self.push_completion(pid, Completion::Attached { slot });
                    }
                    PoolRequest::Grow { items, .. } => {
                        for (o, reaches) in items {
                            let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                            let mut blocks = Vec::new();
                            for (class, _) in reaches {
                                if class == 1 {
                                    blocks.push((1u8, 0u32, Vec::new()));
                                }
                            }
                            self.push_completion(
                                pid,
                                Completion::Place {
                                    owner: o,
                                    blocks,
                                    through,
                                },
                            );
                        }
                    }
                    PoolRequest::Commit { key, .. } => {
                        committed_keys.push(key);
                        self.push_completion(pid, Completion::Committed);
                    }
                    PoolRequest::Release { .. } => {
                        self.push_completion(pid, Completion::Done);
                    }
                    other => panic!(
                        "unexpected setup pool request: {other:?}; prefill_completed={prefill_completed}; outputs={:?}",
                        self.drain_outputs()
                    ),
                }
            }

            let batches = self.take_batches();
            if !batches.is_empty() {
                progress = true;
            }
            for batch in batches {
                if !prefill_completed {
                    let any_samples = batch.columns.rows.logits_rows.iter().any(|&row| row >= 0);
                    if any_samples {
                        prefill_completed = true;
                        // Pause scheduling before completing the final prefill chunk so request 1
                        // settles cleanly idle (`in_flight == 0`) with its committed blocks ready
                        // for `Input::MoveGroup`.
                        self.sched
                            .control
                            .take(hlse_core::serving::ControlInput::Pause);
                    }
                    let calls = batch
                        .requests
                        .iter()
                        .enumerate()
                        .map(|(i, _)| {
                            let samples =
                                batch.columns.rows.logits_rows.get(i).copied().unwrap_or(-1) >= 0;
                            let span = batch
                                .columns
                                .rows
                                .query_offsets
                                .get(i + 1)
                                .zip(batch.columns.rows.query_offsets.get(i))
                                .map_or(1, |(&end, &start)| (end - start).max(1) as u32);
                            CallOutput {
                                status: CallStatus::Ok,
                                error_code: None,
                                error_message: None,
                                tokens: if samples { vec![99] } else { Vec::new() },
                                committed: span,
                                token_logprobs: Vec::new(),
                                prompt_logprobs: Vec::new(),
                                media_output: None,
                            }
                        })
                        .collect();
                    self.sched.apply(Message::Output(
                        batch,
                        Ok(BatchOutput {
                            calls,
                            timing: TimingCounters::default(),
                            forward_stats: None,
                        }),
                    ));
                } else {
                    lock(&self.batches).push(batch);
                    progress = false;
                }
            }
            if prefill_completed && !committed_keys.is_empty() && !progress {
                break;
            }
        }

        // Wait until no step is in flight (if a decode batch was already launched, don't start it
        // — we pause before triggering MoveGroup by making sure `preemptible` contains `id`).
        let owner = owner.expect("request 1 must have attached on group 0");
        assert!(
            !committed_keys.is_empty(),
            "prefill must commit at least one shared block before migration"
        );
        assert_eq!(self.sched.groups[0].held, 1);
        assert_eq!(self.sched.groups[1].held, 0);
        (owner, committed_keys)
    }

    /// Ensures request `id` is idle in `Serving` (finishing any in-flight step while paused so no
    /// new step launches) and initiates `Input::MoveGroup { request: id, group: to }`.
    fn start_move_to_group(&mut self, id: u64, to: u32) {
        // Pause scheduling so completing any in-flight decode batch leaves `id` idle for MoveGroup.
        let (tx, _rx) = crossbeam_channel::bounded(1);
        self.sched.apply(Message::Pause(tx));
        self.sched.step();
        let in_flight = self.take_batches();
        for batch in in_flight {
            let calls = batch
                .requests
                .iter()
                .map(|_| CallOutput {
                    status: CallStatus::Ok,
                    error_code: None,
                    error_message: None,
                    tokens: vec![100],
                    committed: 1,
                    token_logprobs: Vec::new(),
                    prompt_logprobs: Vec::new(),
                    media_output: None,
                })
                .collect();
            self.sched.apply(Message::Output(
                batch,
                Ok(BatchOutput {
                    calls,
                    timing: TimingCounters::default(),
                    forward_stats: None,
                }),
            ));
        }
        self.sched.step();
        for (pid, req) in self.flush_stamped_for(GroupId(0)) {
            if matches!(req, PoolRequest::Commit { .. }) {
                self.push_completion(pid, Completion::Committed);
            }
        }
        self.sched.step();

        assert!(
            self.sched.serving.preemptible().contains(&RequestId(id)),
            "request {id} must be idle before MoveGroup"
        );
        self.sched.take(Input::MoveGroup {
            request: RequestId(id),
            group: to,
        });
        self.sched.perform();
        self.sched.apply(Message::Resume);
        self.sched.step();
    }
}

/// Blocking Defect 1a (`HANDOFF.md:265-272`):
/// Intra-engine group migration hitting `Completion::Shortage` on its `Request::Import` MUST NOT
/// prematurely release the old group's slot and MUST NOT stall forever: once space frees and
/// `wake_short_imports()` runs, the scheduler retries `Request::Import`, releases the old group's
/// slot ONLY after the final `Completion::Imported` outcome, commits the copied shared blocks,
/// and resumes decoding on Group 1.
#[test]
fn group_move_shortage_waits_retries_and_releases_old_group_only_on_final_outcome() {
    let mut fix = TwoGroupFixture::new(Some(Duration::from_secs(30)));
    let (from_owner, _) = fix.land_prefill_on_group0(1, (10..42).collect());

    fix.start_move_to_group(1, 1);

    // 1. Answer `Lend { owner: from_owner }` -> `Completion::Done`.
    let reqs = fix.flush_stamped_for(GroupId(0));
    let lend_id = reqs
        .iter()
        .find_map(|(pid, req)| match req {
            PoolRequest::Lend { owner, .. } if *owner == from_owner => Some(*pid),
            _ => None,
        })
        .expect("MoveGroup must submit Request::Lend for old owner");
    fix.push_completion(lend_id, Completion::Done);
    fix.sched.step();

    // 2. Capture `Attach { owner: new_owner, group: 1 }` and `Import { owner: new_owner }`.
    let reqs = fix.flush_stamped_for(GroupId(1));
    let mut new_owner = None;
    let mut first_import = None;
    for (pid, req) in reqs {
        match req {
            PoolRequest::Attach {
                owner,
                group: GroupId(1),
            } => {
                new_owner = Some(owner);
                fix.push_completion(pid, Completion::Attached { slot: 0 });
            }
            PoolRequest::Import { owner, lender, .. } => {
                assert_eq!(lender.owner, from_owner);
                first_import = Some((pid, owner));
            }
            other => panic!("unexpected pool request after Lend: {other:?}"),
        }
    }
    let new_owner = new_owner.expect("Attach for new group owner must be submitted after Lend");
    let (import_id, import_owner) = first_import.expect("initial move Import must be submitted");
    assert_eq!(import_owner, new_owner);
    assert_eq!(
        fix.sched.groups[0].held, 1,
        "old group slot must stay held while move Import is in flight"
    );
    assert_eq!(fix.sched.groups[1].held, 1);

    // 3. Pool answers `Completion::Shortage` on the move's `Request::Import`.
    fix.push_completion(
        import_id,
        Completion::Shortage {
            owner: Some(new_owner),
            rollback_pages: Vec::new(),
        },
    );
    fix.sched.step();
    let _ = fix.flush_stamped_for(GroupId(1));

    // Old group's slot MUST still be held because the lend did NOT end on `Shortage`.
    assert_eq!(
        fix.sched.groups[0].held, 1,
        "Completion::Shortage must NOT release the old group's slot prematurely"
    );
    assert_eq!(fix.sched.groups[1].held, 1);

    // 4. Space frees on Group 1 -> `wake_short_imports` + `step` MUST retry `Request::Import`.
    fix.sched.wake_short_imports();
    fix.sched.step();
    let retry_reqs = fix.flush_stamped_for(GroupId(1));
    let retry_import_id = retry_reqs
        .iter()
        .find_map(|(pid, req)| match req {
            PoolRequest::Import { owner, lender, .. }
                if *owner == new_owner && lender.owner == from_owner =>
            {
                Some(*pid)
            }
            _ => None,
        })
        .expect("shortage-parked group move must retry Request::Import after room wakes");

    // 5. Answer retried `Request::Import` -> `Completion::Imported`.
    fix.push_completion(retry_import_id, Completion::Imported { pages: Vec::new() });
    fix.sched.step();

    // NOW and ONLY now the old group's slot is released.
    assert_eq!(
        fix.sched.groups[0].held, 0,
        "old group's slot must be released once move Import reaches final Imported outcome"
    );
    assert_eq!(fix.sched.groups[1].held, 1);

    // 6. Answer copied shared block commits on Group 1 -> request finishes moving and runs on Group 1.
    let commit_reqs = fix.flush_stamped_for(GroupId(1));
    let mut commit_count = 0usize;
    for (pid, req) in commit_reqs {
        if let PoolRequest::Commit { owner, .. } = req {
            assert_eq!(owner, new_owner);
            commit_count += 1;
            fix.push_completion(pid, Completion::Committed);
        }
    }
    assert!(
        commit_count > 0,
        "group move must commit copied shared blocks after Import lands"
    );
    fix.sched.step();

    // Verify request is no longer blocked as moving and schedules on Group 1.
    let mut progressed_on_g1 = false;
    for _ in 0..4 {
        let reqs = fix.flush_stamped_for(GroupId(1));
        for (pid, req) in reqs {
            if let PoolRequest::Grow { items, .. } = req {
                for (o, reaches) in items {
                    assert_eq!(o, new_owner);
                    let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                    fix.push_completion(
                        pid,
                        Completion::Place {
                            owner: o,
                            blocks: Vec::new(),
                            through,
                        },
                    );
                }
            }
        }
        fix.sched.step();
        let batches = fix.take_batches();
        if batches
            .iter()
            .any(|b| b.group == GroupId(1) && b.requests.contains(&RequestId(1)))
        {
            progressed_on_g1 = true;
            break;
        }
    }
    assert!(
        progressed_on_g1,
        "migrated request must resume executing steps on Group 1 after shortage retry succeeds"
    );
}

/// Architectural Defect (`HANDOFF.md:797-802`):
/// During an intra-engine group move, the scheduler MUST NOT switch ownership away from the old
/// owner before `Request::Lend` takes effect. If `Lend` is refused, the old owner is cleanly
/// detached (releasing all its KV blocks and its Group 0 slot) and Group 1 is never leaked.
#[test]
fn group_move_lend_refusal_keeps_old_owner_and_detaches_without_leak() {
    let mut fix = TwoGroupFixture::new(None);
    let (from_owner, _) = fix.land_prefill_on_group0(1, (10..42).collect());

    fix.start_move_to_group(1, 1);

    // Before `Lend` completes, request 1 MUST still own `from_owner` on Group 0 and Group 1 MUST
    // NOT have a prematurely attached owner holding a slot.
    assert_eq!(
        fix.sched.groups[1].held, 0,
        "target group slot must not be claimed before Lend takes effect"
    );
    assert_eq!(
        fix.sched.request_of(from_owner),
        Some(RequestId(1)),
        "old owner must remain bound to request until Lend takes effect"
    );

    let reqs = fix.flush_stamped_for(GroupId(0));
    let lend_id = reqs
        .iter()
        .find_map(|(pid, req)| match req {
            PoolRequest::Lend { owner, .. } if *owner == from_owner => Some(*pid),
            _ => None,
        })
        .expect("MoveGroup must submit Request::Lend for old owner");

    // Pool refuses `Lend` -> request fails cleanly and detaches `from_owner` on Group 0.
    fix.push_completion(
        lend_id,
        Completion::Refused {
            cause: Cause::Request,
        },
    );
    fix.sched.step();

    let after = fix.flush_stamped_for(GroupId(0));
    let detach_from = after
        .iter()
        .find_map(|(pid, req)| match req {
            PoolRequest::Detach { owner, .. } if *owner == from_owner => Some(*pid),
            _ => None,
        })
        .expect("Lend refusal must detach old owner instead of leaking its KV and slot");

    fix.push_completion(detach_from, Completion::Done);
    fix.sched.step();

    assert_eq!(fix.sched.groups[0].held, 0, "old group slot must be freed");
    assert_eq!(
        fix.sched.groups[1].held, 0,
        "target group slot must remain 0"
    );
    assert!(
        fix.sched.control.detaching_is_empty(),
        "no stale detaching entry may remain"
    );
    let outputs = fix.drain_outputs();
    assert!(
        outputs.iter().any(|o| matches!(
            o,
            Output::Events(events)
                if events.iter().any(|(id, ev)| *id == RequestId(1) && matches!(ev, Event::Error { .. }))
        )),
        "failed migration must surface an error terminal to the client"
    );
}

/// Architectural Defect (`HANDOFF.md:797-802`, post-`Lend` failure with infinite lease):
/// When `Lend` succeeds with `lease = None` (`u64::MAX`) and the subsequent `Request::Import`
/// fails (`Completion::Failed`, which does NOT call `BufferPool::give_back`), the scheduler MUST
/// detach BOTH the lent old owner (releasing its KV & Group 0 slot) AND the new owner (releasing
/// Group 1 slot) so nothing leaks forever.
#[test]
fn group_move_import_failure_after_lend_detaches_both_owners_without_leak() {
    let mut fix = TwoGroupFixture::new(None);
    let (from_owner, _) = fix.land_prefill_on_group0(1, (10..42).collect());

    fix.start_move_to_group(1, 1);

    let reqs = fix.flush_stamped_for(GroupId(0));
    let lend_id = reqs
        .iter()
        .find_map(|(pid, req)| match req {
            PoolRequest::Lend { owner, .. } if *owner == from_owner => Some(*pid),
            _ => None,
        })
        .expect("Lend submitted");
    fix.push_completion(lend_id, Completion::Done);
    fix.sched.step();

    let reqs = fix.flush_stamped_for(GroupId(1));
    let mut new_owner = None;
    let mut import_id = None;
    for (pid, req) in reqs {
        match req {
            PoolRequest::Attach {
                owner,
                group: GroupId(1),
            } => {
                new_owner = Some(owner);
                fix.push_completion(pid, Completion::Attached { slot: 0 });
            }
            PoolRequest::Import { owner, .. } => {
                import_id = Some((pid, owner));
            }
            other => panic!("unexpected request: {other:?}"),
        }
    }
    let new_owner = new_owner.expect("new owner attached");
    let (import_id, _) = import_id.expect("move Import submitted");

    // Pool returns `Completion::Failed` synchronously (does NOT call `give_back`).
    fix.push_completion(import_id, Completion::Failed);
    fix.sched.step();

    let mut detaches = Vec::new();
    detaches.extend(fix.flush_stamped_for(GroupId(0)));
    detaches.extend(fix.flush_stamped_for(GroupId(1)));
    let detach_from = detaches
        .iter()
        .find_map(|(pid, req)| match req {
            PoolRequest::Detach { owner, .. } if *owner == from_owner => Some(*pid),
            _ => None,
        })
        .expect(
            "post-Lend Import failure must Detach old owner so infinite-lease lend cannot leak",
        );
    let detach_new = detaches
        .iter()
        .find_map(|(pid, req)| match req {
            PoolRequest::Detach { owner, .. } if *owner == new_owner => Some(*pid),
            _ => None,
        })
        .expect("post-Lend Import failure must Detach new owner on target group");

    fix.push_completion(detach_from, Completion::Done);
    fix.push_completion(detach_new, Completion::Done);
    fix.sched.step();

    assert_eq!(fix.sched.groups[0].held, 0, "Group 0 slot must be freed");
    assert_eq!(fix.sched.groups[1].held, 0, "Group 1 slot must be freed");
    assert!(
        fix.sched.control.detaching_is_empty(),
        "exec.detaching must be completely empty after both owners detach"
    );
}

/// Blocking Defect 2 (`HANDOFF.md:274-281`) — Part A (cancel while Import is in flight / parked):
/// Canceling a request mid-migration MUST reclaim ALL migration state through the single cleanup
/// entry point (import entry, old-group hold, new-group hold), MUST NOT have registered prefix
/// commit keys before actually submitting `Request::Commit`, and MUST allow a subsequent request
/// hitting the exact same prefix on Group 1 to proceed immediately without hanging.
#[test]
fn cancel_mid_group_migration_during_import_reclaims_all_state_and_unblocks_same_prefix() {
    let mut fix = TwoGroupFixture::new(None);
    let prompt: Vec<u32> = (20..52).collect();
    let (from_owner, committed_keys) = fix.land_prefill_on_group0(1, prompt.clone());

    fix.start_move_to_group(1, 1);

    // Even while `Lend` is in flight, no prefix commit keys may be registered yet.
    for key in &committed_keys {
        assert!(
            !fix.sched.committing(key),
            "prefix key must NOT be registered as committing before Request::Commit is submitted"
        );
    }

    let reqs = fix.flush_stamped_for(GroupId(0));
    let lend_id = reqs
        .iter()
        .find_map(|(pid, req)| match req {
            PoolRequest::Lend { owner, .. } if *owner == from_owner => Some(*pid),
            _ => None,
        })
        .expect("Lend submitted");
    fix.push_completion(lend_id, Completion::Done);
    fix.sched.step();

    let reqs = fix.flush_stamped_for(GroupId(1));
    let mut new_owner = None;
    let mut import_id = None;
    for (pid, req) in reqs {
        match req {
            PoolRequest::Attach {
                owner,
                group: GroupId(1),
            } => {
                new_owner = Some(owner);
                fix.push_completion(pid, Completion::Attached { slot: 0 });
            }
            PoolRequest::Import { owner, .. } => {
                import_id = Some((pid, owner));
            }
            other => panic!("unexpected request: {other:?}"),
        }
    }
    let new_owner = new_owner.expect("new owner attached");
    let (import_id, _) = import_id.expect("move Import submitted");

    // Still ZERO committing prefix keys while Import is in flight!
    for key in &committed_keys {
        assert!(
            !fix.sched.committing(key),
            "prefix key must NOT be registered as committing while Import is still in flight"
        );
    }

    // Cancel request 1 mid-migration while Import is in flight!
    fix.sched.cancel(RequestId(1), FinishReason::Cancelled);
    fix.sched.step();

    let mut detaches = Vec::new();
    detaches.extend(fix.flush_stamped_for(GroupId(0)));
    detaches.extend(fix.flush_stamped_for(GroupId(1)));
    let detach_from = detaches
        .iter()
        .find_map(|(pid, req)| match req {
            PoolRequest::Detach { owner, .. } if *owner == from_owner => Some(*pid),
            _ => None,
        })
        .expect("cancel mid-migration must detach old lent owner");
    let detach_new = detaches
        .iter()
        .find_map(|(pid, req)| match req {
            PoolRequest::Detach { owner, .. } if *owner == new_owner => Some(*pid),
            _ => None,
        })
        .expect("cancel mid-migration must detach new owner");

    // Answer detaches and deliver a late Import completion: must not panic or double-unhold.
    fix.push_completion(detach_from, Completion::Done);
    fix.push_completion(detach_new, Completion::Done);
    fix.push_completion(import_id, Completion::Failed);
    fix.sched.step();

    assert_eq!(fix.sched.groups[0].held, 0);
    assert_eq!(fix.sched.groups[1].held, 0);
    assert!(fix.sched.control.detaching_is_empty());
    for key in &committed_keys {
        assert!(
            !fix.sched.committing(key),
            "no stale committing key may remain after cancellation"
        );
    }

    // Now submit a new request with the EXACT SAME prefix and verify it is NOT blocked waiting on
    // any stuck committing key (zero entries stuck in `blocks.pins`).
    fix.submit_request(2, prompt, 8);
    fix.sched.step();
    let req2_pool = fix.flush_stamped_for(GroupId(0));
    let mut req2_attached = false;
    for (pid, req) in req2_pool {
        match req {
            PoolRequest::Attach { .. } => {
                req2_attached = true;
                fix.push_completion(pid, Completion::Attached { slot: 0 });
            }
            PoolRequest::Pin { keys, .. } => {
                // Whether on Group 0 (cached) or Group 1 (miss), Pin must be submitted immediately
                // and NEVER parked forever waiting on a dead committing key.
                fix.push_completion(
                    pid,
                    Completion::Pinned {
                        blocks: vec![Vec::new(); keys.len()],
                        host: 0,
                    },
                );
            }
            PoolRequest::Grow { items, .. } => {
                for (o, _) in items {
                    fix.push_completion(
                        pid,
                        Completion::Place {
                            owner: o,
                            blocks: Vec::new(),
                            through: 0,
                        },
                    );
                }
            }
            _ => {}
        }
    }
    assert!(
        req2_attached,
        "subsequent request 2 must be admitted cleanly"
    );
    fix.sched.step();
    assert!(
        !fix.sched.blocks.pins.has_pending_for(RequestId(2)),
        "subsequent same-prefix request must NEVER hang waiting on a cancelled move's prefix key"
    );
}

/// Blocking Defect 2 (`HANDOFF.md:274-281`) — Part B (cancel during `Committing` stage):
/// Once `Import` lands and `Request::Commit` is actually submitted for copied shared blocks on
/// Group 1, those keys ARE registered as committing; if request 1 is then cancelled BEFORE its
/// `Commit` completions return, cleanup immediately clears those committing keys and wakes any
/// waiting `Pin` for another request hitting the same prefix on Group 1, and late `Committed`
/// replies for the cancelled owner do not underflow or panic.
#[test]
fn cancel_mid_group_migration_during_commit_releases_committing_keys_and_wakes_waiting_pin() {
    let mut fix = TwoGroupFixture::new(None);
    let prompt: Vec<u32> = (30..62).collect();
    let (from_owner, _) = fix.land_prefill_on_group0(1, prompt.clone());

    fix.start_move_to_group(1, 1);

    let reqs = fix.flush_stamped_for(GroupId(0));
    let lend_id = reqs
        .iter()
        .find_map(|(pid, req)| match req {
            PoolRequest::Lend { owner, .. } if *owner == from_owner => Some(*pid),
            _ => None,
        })
        .expect("Lend submitted");
    fix.push_completion(lend_id, Completion::Done);
    fix.sched.step();

    let reqs = fix.flush_stamped_for(GroupId(1));
    let mut new_owner = None;
    let mut import_id = None;
    for (pid, req) in reqs {
        match req {
            PoolRequest::Attach {
                owner,
                group: GroupId(1),
            } => {
                new_owner = Some(owner);
                fix.push_completion(pid, Completion::Attached { slot: 0 });
            }
            PoolRequest::Import { owner, .. } => {
                import_id = Some((pid, owner));
            }
            other => panic!("unexpected request: {other:?}"),
        }
    }
    let new_owner = new_owner.expect("new owner attached");
    let (import_id, _) = import_id.expect("move Import submitted");

    // Import lands -> Group 0 slot releases, and `Request::Commit`s are submitted on Group 1.
    fix.push_completion(import_id, Completion::Imported { pages: Vec::new() });
    fix.sched.step();
    assert_eq!(fix.sched.groups[0].held, 0);

    let commit_reqs: Vec<(PoolRequestId, Key)> = fix
        .flush_stamped_for(GroupId(1))
        .into_iter()
        .filter_map(|(pid, req)| match req {
            PoolRequest::Commit { owner, key, .. } if owner == new_owner => Some((pid, key)),
            _ => None,
        })
        .collect();
    assert!(
        !commit_reqs.is_empty(),
        "move Import landing must submit Commit for copied shared blocks"
    );
    for &(_, key) in &commit_reqs {
        assert!(
            fix.sched.committing(&key),
            "prefix key must be registered as committing once Request::Commit is submitted"
        );
    }

    // Submit Request 2 hitting the exact same cached prefix while Request 1's copied-block commits
    // are still in flight: its `Pin` MUST park behind the committing keys.
    fix.submit_request(2, prompt, 8);
    fix.sched.step();
    for (pid, req) in fix.flush_stamped_for(GroupId(0)) {
        if let PoolRequest::Attach { .. } = req {
            fix.push_completion(pid, Completion::Attached { slot: 1 });
        }
    }
    fix.sched.step();
    assert!(
        fix.sched.blocks.pins.has_pending_for(RequestId(2)),
        "Request 2's same-prefix Pin must wait while Request 1's move Commit is in flight"
    );

    // Cancel request 1 BEFORE its `Commit` completions return!
    fix.sched.cancel(RequestId(1), FinishReason::Cancelled);
    fix.sched.step();

    for &(_, key) in &commit_reqs {
        assert!(
            !fix.sched.committing(&key),
            "cancelling during Committing must immediately release every unanswered committing key"
        );
    }
    assert!(
        !fix.sched.blocks.pins.has_pending_for(RequestId(2)),
        "cancelling Request 1 during Committing must immediately wake Request 2's waiting Pin"
    );

    let mut after_cancel = Vec::new();
    after_cancel.extend(fix.flush_stamped_for(GroupId(0)));
    after_cancel.extend(fix.flush_stamped_for(GroupId(1)));
    assert!(
        after_cancel
            .iter()
            .any(|(_, req)| matches!(req, PoolRequest::Pin { .. })),
        "waking Request 2's pending Pin must immediately submit Request::Pin to the pool"
    );
    let detach_new = after_cancel
        .iter()
        .find_map(|(pid, req)| match req {
            PoolRequest::Detach { owner, .. } if *owner == new_owner => Some(*pid),
            _ => None,
        })
        .expect("cancelling during Committing must detach new owner");
    fix.push_completion(detach_new, Completion::Done);
    // Deliver late `Completion::Committed` replies for the cancelled owner: must be safe no-ops.
    for (pid, _) in commit_reqs {
        fix.push_completion(pid, Completion::Committed);
    }
    fix.sched.step();

    // Request 2 now holds the single slot on Group 0; Group 1 is completely free and no detach
    // state leaked.
    assert_eq!(fix.sched.groups[0].held, 1);
    assert_eq!(fix.sched.groups[1].held, 0);
    assert!(fix.sched.control.detaching_is_empty());
}

/// Blocking Defect 2 (`HANDOFF.md:274-281`) — Part C (cancel during `Lending` stage):
/// Canceling a request while `Request::Lend` is still in flight cleans up the migration record
/// immediately, detaches `from_owner`, leaves Group 1 completely untouched, and safely ignores
/// the late `Lend` completion.
#[test]
fn cancel_mid_group_migration_during_lending_reclaims_old_owner_without_touching_target_group() {
    let mut fix = TwoGroupFixture::new(None);
    let (from_owner, _) = fix.land_prefill_on_group0(1, (40..72).collect());

    fix.start_move_to_group(1, 1);

    let reqs = fix.flush_stamped_for(GroupId(0));
    let lend_id = reqs
        .iter()
        .find_map(|(pid, req)| match req {
            PoolRequest::Lend { owner, .. } if *owner == from_owner => Some(*pid),
            _ => None,
        })
        .expect("Lend submitted");
    assert_eq!(fix.sched.groups[1].held, 0);

    // Cancel BEFORE `Lend` completes!
    fix.sched.cancel(RequestId(1), FinishReason::Cancelled);
    fix.sched.step();

    let after = fix.flush_stamped_for(GroupId(0));
    let detach_from = after
        .iter()
        .find_map(|(pid, req)| match req {
            PoolRequest::Detach { owner, .. } if *owner == from_owner => Some(*pid),
            _ => None,
        })
        .expect("cancel during Lending must detach old owner");

    // Late `Lend` completes followed by `Detach`: must NOT attach new owner or leak Group 0/1 slots.
    fix.push_completion(lend_id, Completion::Done);
    fix.push_completion(detach_from, Completion::Done);
    fix.sched.step();

    let stray = fix.flush_stamped_for(GroupId(1));
    assert!(
        stray.is_empty(),
        "late Lend completion after cancel must not submit Attach or Import: {stray:?}"
    );
    assert_eq!(fix.sched.groups[0].held, 0);
    assert_eq!(fix.sched.groups[1].held, 0);
    assert!(fix.sched.control.detaching_is_empty());
}

/// Consolidation 3 (`HANDOFF.md:605`):
/// A group move parked in `shortage_wait` that waits past `SchedulerConfig::lease` MUST fail
/// through the shared room-gated `ImportTransfer` timeout path, detaching both the lent old
/// owner and the new target-group owner with zero leaks.
#[test]
fn group_move_shortage_past_lease_expires_and_detaches_both_owners() {
    let mut fix = TwoGroupFixture::new(Some(Duration::ZERO));
    let (from_owner, _) = fix.land_prefill_on_group0(1, (50..82).collect());

    fix.start_move_to_group(1, 1);

    let reqs = fix.flush_stamped_for(GroupId(0));
    let lend_id = reqs
        .iter()
        .find_map(|(pid, req)| match req {
            PoolRequest::Lend { owner, .. } if *owner == from_owner => Some(*pid),
            _ => None,
        })
        .expect("Lend submitted");
    fix.push_completion(lend_id, Completion::Done);
    fix.sched.step();

    // With `lease = Duration::ZERO`, `submit_roomed_imports()` inside `move_lent` immediately
    // expires the unsubmitted `MoveStage::Importing` transfer and detaches both owners.
    let mut after = Vec::new();
    after.extend(fix.flush_stamped_for(GroupId(0)));
    after.extend(fix.flush_stamped_for(GroupId(1)));
    let detach_from = after
        .iter()
        .find_map(|(pid, req)| match req {
            PoolRequest::Detach { owner, .. } if *owner == from_owner => Some(*pid),
            _ => None,
        })
        .expect("lease-expired group move must detach old lent owner");
    let detach_new = after
        .iter()
        .find_map(|(pid, req)| match req {
            PoolRequest::Detach { owner, .. } if *owner != from_owner => Some(*pid),
            _ => None,
        })
        .expect("lease-expired group move must detach new target-group owner");
    fix.push_completion(detach_from, Completion::Done);
    fix.push_completion(detach_new, Completion::Done);
    fix.sched.step();

    assert_eq!(fix.sched.groups[0].held, 0);
    assert_eq!(fix.sched.groups[1].held, 0);
    assert!(fix.sched.control.detaching_is_empty());
    assert!(
        fix.sched.handoff.imports.is_empty(),
        "expired move must leave HandoffState::imports empty"
    );
}

/// Consolidation 3 (`HANDOFF.md:605`):
/// Pre-copy holders, in-place `Adopting` continuations, and intra-engine `Moving` transfers all
/// coexist cleanly inside the single `OwnerId`-keyed `HandoffState::imports` table, and cancelling
/// an `Adopting` continuation reclaims its entry through the single `cleanup_request_import` path
/// without disturbing unrelated holders or active group moves.
#[test]
fn single_import_table_coexists_precopy_adopting_and_moving_and_reclaims_cleanly() {
    let mut fix = TwoGroupFixture::new(Some(Duration::from_secs(30)));
    let (from_owner, _) = fix.land_prefill_on_group0(1, (60..92).collect());

    // 1. Put Request 1 into `ImportPhase::Moving { stage: MoveStage::Lending }` in `imports`.
    fix.start_move_to_group(1, 1);
    assert_eq!(fix.sched.handoff.imports.len(), 1);

    // 2. Submit a continuation arriving with a same-pool `Lend` so it enters
    // `ImportPhase::Adopting` in the SAME `HandoffState::imports` table.
    let cont_req = Request::Generation(Box::new(GenerationRequest {
        request_id: RequestId(2),
        prompt_token_ids: (100..133).collect(),
        multimodal_inputs: Default::default(),
        sampling: SamplingParams::default(),
        max_und_tokens: 8,
        priority: 0,
        cache: CachePolicy::default(),
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: Some(proto::request::Lend {
            endpoint: None,
            session: 99,
            owner: 777,
            tokens: 32,
            root: Some(fix.sched.lend_root_for_test(0)),
        }),
        extras: Default::default(),
        trace: 0,
    }));
    fix.sched.apply(Message::AddRequest(
        cont_req,
        std::num::NonZeroU32::new(64).expect("nonzero window"),
        Vec::new(),
    ));
    fix.sched.step();
    let reqs = fix.flush_stamped_for(GroupId(0));
    let mut cont_owner = None;
    let mut take_ids = Vec::new();
    for (pid, req) in reqs {
        match req {
            PoolRequest::Attach { owner, .. } => {
                cont_owner = Some(owner);
                fix.push_completion(pid, Completion::Attached { slot: 1 });
            }
            PoolRequest::Take { owner, .. } => {
                take_ids.push((pid, owner));
            }
            PoolRequest::Lend { owner, .. } if owner == from_owner => {}
            _ => {}
        }
    }
    let cont_owner = cont_owner.expect("continuation must attach an owner");
    assert!(
        !take_ids.is_empty(),
        "local-pool continuation must enter ImportPhase::Adopting via Request::Take"
    );
    assert!(
        fix.sched.adoption_taking(cont_owner),
        "continuation owner must be tracked as Adopting in HandoffState::imports"
    );
    assert_eq!(
        fix.sched.handoff.imports.len(),
        2,
        "Moving and Adopting entries must coexist in the single HandoffState::imports table"
    );

    // 3. Cancel Request 2 while `Request::Take` is still in flight: `Serving` defers
    // `Output::Forget` until `Take` settles so the pool cannot race `Detach` against the in-flight
    // `Take`. Once `Completion::Taken` arrives, `adopted_in_place` detects the cancellation and
    // gives the import up: it imports no position, and the continuation's owner returns the lend
    // the request names by a zero-page `Request::Import`, since nothing else answers that lend.
    // Once the pool answered, `token.failed()` lets `Serving` emit `Output::Forget` -> `Detach`.
    // Request 1's `Moving` entry stays completely intact, with zero leaked `adoptions_done`.
    fix.sched.cancel(RequestId(2), FinishReason::Cancelled);
    fix.sched.step();
    for (pid, _) in take_ids {
        fix.push_completion(pid, Completion::Taken { blocks: Vec::new() });
    }
    fix.sched.step();
    assert!(
        !fix.sched.adoption_taking(cont_owner),
        "settling Take on a cancelled continuation must end its adoption"
    );
    let after = fix.flush_stamped_for(GroupId(0));
    let returns: Vec<_> = after
        .iter()
        .filter_map(|(pid, req)| match req {
            PoolRequest::Import {
                owner,
                tables,
                lender,
                follow: false,
                ..
            } if *owner == cont_owner => Some((*pid, tables.clone(), lender.session, lender.owner)),
            _ => None,
        })
        .collect();
    assert_eq!(
        returns.len(),
        1,
        "a cancelled Adopting continuation must answer the lend it names once: {after:?}"
    );
    let (return_id, tables, session, lent) = &returns[0];
    assert!(
        tables.is_empty(),
        "a cancelled Adopting continuation must import no position: {tables:?}"
    );
    assert_eq!((*session, *lent), (99, OwnerId(777)));
    assert!(
        !after.iter().any(
            |(_, req)| matches!(req, PoolRequest::Detach { owner, .. } if *owner == cont_owner)
        ),
        "the continuation's owner must stay attached until the pool answered the return"
    );

    fix.push_completion(*return_id, Completion::Imported { pages: Vec::new() });
    fix.sched.step();
    assert_eq!(
        fix.sched.handoff.imports.len(),
        1,
        "Request 1's Moving entry must stay intact when Request 2 cancels"
    );
    assert!(
        !fix.sched.handoff.adoptions_done.contains(&cont_owner),
        "cancelling during Adopting must not leak adoptions_done"
    );
    let after = fix.flush_stamped_for(GroupId(0));
    let detach_cont = after
        .iter()
        .find_map(|(pid, req)| match req {
            PoolRequest::Detach { owner, .. } if *owner == cont_owner => Some(*pid),
            _ => None,
        })
        .expect("settling cancelled Adopting continuation must immediately Detach its owner");
    fix.push_completion(detach_cont, Completion::Done);
    fix.sched.step();
    assert_eq!(
        fix.sched.groups[0].held, 1,
        "only Request 1's Group 0 hold must remain after Request 2 detaches"
    );
}

/// Intra-engine multi-group streaming follow on a hybrid model (class 0 = `Appended` KV, class 1
/// = `Overwritten` recurrent state): a follower on Group 1 streams only `Appended` blocks `[0..2)`
/// from Group 0's running owner (skipping `Overwritten` class 1), and when `Output::Migrate` lends
/// Group 0's owner to move to Group 1, `move_lent` adopts the already-attached follower owner
/// (zero duplicate `Attach`) and imports ONLY the unfollowed KV tail block `(0, 2, 1)` plus the
/// final overwritten state `(1, 0, 1)`.
#[test]
fn intra_group_streaming_follow_adopts_followed_blocks_and_moves_only_tail() {
    let mut fix = TwoGroupFixture::new(Some(Duration::from_secs(30)));
    let (from_owner, _) = fix.land_prefill_on_group0(1, (1..49).collect());

    // 1. Start an intra-group streaming follow on Group 1 for all 3 KV blocks (48 tokens / 16).
    fix.sched.start_intra_group_follow(from_owner, 1, 48, 0);
    fix.sched.step();
    let reqs = fix.flush_stamped_for(GroupId(1));
    let mut follower_owner = None;
    let mut follow_id = None;
    for (pid, req) in reqs {
        match req {
            PoolRequest::Attach { owner, group } => {
                assert_eq!(group, GroupId(1));
                follower_owner = Some(owner);
                fix.push_completion(pid, Completion::Attached { slot: 0 });
            }
            PoolRequest::Import {
                owner,
                tables,
                follow,
                ..
            } => {
                assert!(follow, "intra-group follow must submit follow: true");
                assert_eq!(
                    tables,
                    vec![(0, 0, 3)],
                    "streaming follow must include only Appended KV class 0 and exclude Overwritten class 1"
                );
                follower_owner = Some(owner);
                follow_id = Some(pid);
            }
            other => panic!("unexpected intra-group follow request: {other:?}"),
        }
    }
    let follower_owner = follower_owner.expect("follower attached on Group 1");
    let follow_id = follow_id.expect("intra-group follow Import submitted");

    // 2. Deliver KV blocks 0 and 1 incrementally (`done: false`).
    fix.push_completion(
        follow_id,
        Completion::Followed {
            blocks: vec![(0, 0), (0, 1)],
            pages: Vec::new(),
            done: false,
        },
    );
    fix.sched.step();
    assert_eq!(fix.sched.handoff.imports[&follower_owner].held.len(), 2);

    // 3. Trigger group migration from Group 0 -> Group 1: `Lend` closes the follow (`done: true`)
    //    and then answers `Done`. `move_lent` must adopt `follower_owner` without attaching a new
    //    owner and import ONLY the unfollowed KV tail `(0, 2, 1)` + final overwritten state
    //    `(1, 0, 1)`.
    fix.start_move_to_group(1, 1);
    let move_reqs = fix.flush_stamped_for(GroupId(0));
    let lend_id = move_reqs
        .iter()
        .find_map(|(pid, req)| match req {
            PoolRequest::Lend { owner, .. } if *owner == from_owner => Some(*pid),
            _ => None,
        })
        .expect("group migration submits Request::Lend");
    fix.push_completion(
        follow_id,
        Completion::Followed {
            blocks: Vec::new(),
            pages: Vec::new(),
            done: true,
        },
    );
    fix.push_completion(lend_id, Completion::Done);
    fix.sched.step();

    let after_lend = fix.flush_stamped_for(GroupId(1));
    assert!(
        !after_lend
            .iter()
            .any(|(_, req)| matches!(req, PoolRequest::Attach { .. })),
        "adopting intra-group follower must NOT submit a second Request::Attach"
    );
    let final_import = after_lend.iter().find_map(|(_, req)| match req {
        PoolRequest::Import {
            owner,
            tables,
            follow,
            ..
        } => Some((*owner, tables.clone(), *follow)),
        _ => None,
    });
    assert_eq!(
        final_import,
        Some((follower_owner, vec![(0, 2, 1), (1, 0, 1)], false)),
        "final move Import must adopt follower_owner and copy ONLY unfollowed KV tail (0, 2, 1) plus final overwritten state (1, 0, 1)"
    );
}

/// Regression for `#2082` Defect 2: on a pure-attention model whose prompt length is an exact
/// multiple of `block_size` (32 tokens = 2 blocks), when an intra-group follower already streamed
/// every block (`move_tables.is_empty()`), `move_lent` must advance into `MoveStage::Importing`
/// and submit a zero-page `Request::Import { tables: [], lender: from, follow: false }` (returning
/// `from`'s lend rather than issuing `Request::Detach` or stalling in `MoveStage::Lending`), and
/// complete the migration cleanly when `Completion::Imported { pages: [] }` lands.
#[test]
fn intra_group_streaming_follow_all_blocks_followed_completes_move_and_returns_lend() {
    let mut fix = TwoGroupFixture::new_attention_only(None);
    let (from_owner, _) = fix.land_prefill_on_group0(1, (1..33).collect());

    // 1. Follow all 2 blocks (32 tokens / 16) onto Group 1.
    fix.sched.start_intra_group_follow(from_owner, 1, 32, 0);
    fix.sched.step();
    let reqs = fix.flush_stamped_for(GroupId(1));
    let mut follower_owner = None;
    let mut follow_id = None;
    for (pid, req) in reqs {
        match req {
            PoolRequest::Attach { owner, group } => {
                assert_eq!(group, GroupId(1));
                follower_owner = Some(owner);
                fix.push_completion(pid, Completion::Attached { slot: 0 });
            }
            PoolRequest::Import {
                owner,
                tables,
                follow: true,
                ..
            } => {
                assert_eq!(tables, vec![(0, 0, 2)]);
                follower_owner = Some(owner);
                follow_id = Some(pid);
            }
            other => panic!("unexpected follow request: {other:?}"),
        }
    }
    let follower_owner = follower_owner.expect("follower attached");
    let follow_id = follow_id.expect("follow Import submitted");

    // 2. All 2 blocks arrive before migration starts.
    fix.push_completion(
        follow_id,
        Completion::Followed {
            blocks: vec![(0, 0), (0, 1)],
            pages: Vec::new(),
            done: true,
        },
    );
    fix.sched.step();
    assert_eq!(fix.sched.handoff.imports[&follower_owner].held.len(), 2);

    // 3. Migrate from Group 0 -> Group 1: `move_tables` is empty, so `move_lent` must enter
    //    `MoveStage::Importing` and submit a zero-page `Request::Import` referencing `from_owner`
    //    (NOT `Request::Detach`).
    fix.start_move_to_group(1, 1);
    let move_reqs = fix.flush_stamped_for(GroupId(0));
    let lend_id = move_reqs
        .iter()
        .find_map(|(pid, req)| match req {
            PoolRequest::Lend { owner, .. } if *owner == from_owner => Some(*pid),
            _ => None,
        })
        .expect("group migration submits Request::Lend");
    fix.push_completion(lend_id, Completion::Done);
    fix.sched.step();

    let after_lend = fix.flush_stamped_for(GroupId(1));
    assert!(
        !after_lend.iter().any(
            |(_, req)| matches!(req, PoolRequest::Detach { owner, .. } if *owner == from_owner)
        ),
        "zero-page move must return lend via Request::Import, never Detach a lent owner"
    );
    let (import_id, import_owner, import_tables, import_lender) = after_lend
        .iter()
        .find_map(|(pid, req)| match req {
            PoolRequest::Import {
                owner,
                tables,
                lender,
                follow: false,
                ..
            } => Some((*pid, *owner, tables.clone(), lender.owner)),
            _ => None,
        })
        .expect("zero-page move must submit Request::Import { tables: [], follow: false }");
    assert_eq!(import_owner, follower_owner);
    assert!(import_tables.is_empty());
    assert_eq!(import_lender, from_owner);

    // 4. Answer `Completion::Imported { pages: [] }` -> `move_imported` must advance past
    //    `MoveStage::Importing`, commit copied shared blocks, release Group 0 slot, and complete
    //    the migration without hanging!
    fix.push_completion(import_id, Completion::Imported { pages: Vec::new() });
    fix.sched.step();
    assert_eq!(
        fix.sched.groups[0].held, 0,
        "Group 0 source slot must be released after zero-page move lands"
    );
    let commits = fix.flush_stamped_for(GroupId(1));
    for (pid, req) in commits {
        if matches!(req, PoolRequest::Commit { .. }) {
            fix.push_completion(pid, Completion::Committed);
        }
    }
    fix.sched.step();
    assert!(
        !fix.sched.handoff.imports.contains_key(&follower_owner),
        "Moving entry must complete and leave HandoffState::imports"
    );
    assert!(
        !fix.sched
            .requests
            .get(&RequestId(1))
            .unwrap()
            .handoff
            .moving,
        "request must no longer be marked moving after zero-page intra-group migration completes"
    );
    assert_eq!(fix.sched.requests.homes.get(&RequestId(1)), Some(&1));
}

/// Regression for Issue 3 (`admit.rs::dispatch` busy-group `GroupId` compaction):
/// when Group 1 is busy executing a batch (`groups = [0]` offered to the schedule) while another
/// ready request is already homed on Group 1, `dispatch()` must preserve real `GroupId`s so the
/// built-in `Arrival` schedule keeps that request in `running` (skipped because Group 1 is busy)
/// instead of mistaking it for a waiting arrival (`group == None`) and spuriously migrating it
/// onto Group 0 (or falsely triggering `Fault::Stalled` while Group 1 is busy).
#[test]
fn busy_group_ready_requests_keep_real_group_id_and_do_not_spuriously_migrate() {
    let mut fix = TwoGroupFixture::new_attention_only(None);
    // Keep Group 0 at 1 slot (`slots = 1`) and Group 1 at 2 slots so any spurious migration onto
    // Group 0 would also collide with a full target group, matching the two-host replica failure.
    fix.sched.groups[0].capacity.slots = 1;
    fix.sched.groups[0].mapped_slots = 1;
    fix.sched.groups[1].capacity.slots = 2;
    fix.sched.groups[1].mapped_slots = 2;
    fix.sched.policy.config.starvation_timeout = Some(Duration::from_millis(10));

    // Submit 3 requests: R1 -> Group 0, R2 -> Group 1, R3 -> Group 1 (since Group 0 is full).
    for id in 1..=3 {
        fix.submit_request(id, (1..=16).map(|t| t + (id as u32) * 100).collect(), 8);
    }

    let mut group0_batch: Option<ScheduleOutput> = None;
    let mut group1_batch: Option<ScheduleOutput> = None;
    for _ in 0..16 {
        fix.sched.step();
        let reqs = fix.drain_pool_requests();
        for (pid, req) in reqs {
            match req {
                PoolRequest::Attach { group, .. } => {
                    let g = group.0 as usize;
                    let slot = fix.next_slot[g];
                    fix.next_slot[g] += 1;
                    fix.push_completion(pid, Completion::Attached { slot });
                }
                PoolRequest::Grow { items, .. } => {
                    for (o, reaches) in items {
                        let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                        fix.push_completion(
                            pid,
                            Completion::Place {
                                owner: o,
                                blocks: Vec::new(),
                                through,
                            },
                        );
                    }
                }
                PoolRequest::Commit { .. } => {
                    fix.push_completion(pid, Completion::Committed);
                }
                PoolRequest::Release { .. } => {
                    fix.push_completion(pid, Completion::Done);
                }
                PoolRequest::Lend { .. } => {
                    panic!("unexpected cross-group Lend during normal multi-group admission");
                }
                other => panic!("unexpected setup pool request: {other:?}"),
            }
        }
        for batch in fix.take_batches() {
            if batch.group == GroupId(0) {
                assert!(group0_batch.is_none());
                group0_batch = Some(batch);
            } else {
                assert!(group1_batch.is_none());
                group1_batch = Some(batch);
            }
        }
        if group0_batch.is_some() && group1_batch.is_some() {
            break;
        }
    }

    let b0 = group0_batch.expect("Group 0 launched a batch");
    let b1 = group1_batch.expect("Group 1 launched a batch");
    // Find the request homed on Group 1 that was NOT in `b1` (or complete `b1` for one request
    // only while keeping Group 1 busy). If both R2 and R3 batched together in `b1`, complete `b1`
    // once so R2 & R3 are ready on Group 1, then pause/re-launch only one on Group 1.
    let g1_reqs: Vec<RequestId> = fix
        .sched
        .requests
        .homes
        .iter()
        .filter_map(|(&id, &home)| (home == 1).then_some(id))
        .collect();
    assert_eq!(g1_reqs.len(), 2, "two requests must be homed on Group 1");
    assert_eq!(fix.sched.groups[0].held, 1);
    assert_eq!(fix.sched.groups[1].held, 2);

    // Complete Group 0's batch so Group 0 becomes idle (`groups = [0]`), while Group 1 stays busy
    // (`in_flight == call_window == 1`). Also mark one Group 1 request idle if both were in `b1`
    // by completing `b0` first, and if `b1` held both, finish `b1`, launch R2 alone on Group 1 by
    // limiting step request budget? Simpler: complete `b0` first; if any Group 1 request is ready
    // right now we can test directly; otherwise finish `b1` with a second arrival on Group 1.
    let complete_batch = |sched: &mut Scheduler, batch: ScheduleOutput| {
        let calls = batch
            .requests
            .iter()
            .enumerate()
            .map(|(i, _)| {
                let samples = batch.columns.rows.logits_rows.get(i).copied().unwrap_or(-1) >= 0;
                let span = batch
                    .columns
                    .rows
                    .query_offsets
                    .get(i + 1)
                    .zip(batch.columns.rows.query_offsets.get(i))
                    .map_or(1, |(&end, &start)| (end - start).max(1) as u32);
                CallOutput {
                    status: CallStatus::Ok,
                    error_code: None,
                    error_message: None,
                    tokens: if samples { vec![42] } else { Vec::new() },
                    committed: span,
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
    };

    // Complete `b0` so Group 0 is idle (`groups = [0]`) while `b1` keeps Group 1 busy.
    // Ensure a ready request sits on Group 1 by completing `b1` first, setting max_batch = 1
    // so the next step launches ONLY 1 request on Group 1 (leaving the 2nd Group 1 request ready
    // while Group 1 is busy!), and then completing Group 0's next batch so `groups = [0]`.
    fix.sched.policy.config.max_batch = std::num::NonZeroUsize::new(1).unwrap();
    complete_batch(&mut fix.sched, b0);
    complete_batch(&mut fix.sched, b1);

    let mut next_g0 = None;
    let mut next_g1 = None;
    for _ in 0..8 {
        fix.sched.step();
        for (pid, req) in fix.drain_pool_requests() {
            match req {
                PoolRequest::Grow { items, .. } => {
                    for (o, reaches) in items {
                        let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                        fix.push_completion(
                            pid,
                            Completion::Place {
                                owner: o,
                                blocks: Vec::new(),
                                through,
                            },
                        );
                    }
                }
                PoolRequest::Commit { .. } => fix.push_completion(pid, Completion::Committed),
                PoolRequest::Release { .. } => fix.push_completion(pid, Completion::Done),
                PoolRequest::Lend { .. } => {
                    panic!("spurious cross-group Lend emitted while Group 1 was busy");
                }
                other => panic!("unexpected pool request: {other:?}"),
            }
        }
        for batch in fix.take_batches() {
            if batch.group == GroupId(0) {
                next_g0 = Some(batch);
            } else {
                next_g1 = Some(batch);
            }
        }
        if next_g0.is_some() && next_g1.is_some() {
            break;
        }
    }
    let next_g0 = next_g0.expect("Group 0 ran a step");
    let _held_g1 = next_g1.expect("Group 1 holds one in-flight batch (call_window=1)");
    assert_eq!(fix.sched.groups[1].in_flight, 1);

    // Now finish Group 0's batch and advance the clock past `starvation_timeout` while Group 1
    // remains busy with the second Group 1 request sitting ready!
    complete_batch(&mut fix.sched, next_g0);
    fix.sched.clock.advance(Duration::from_millis(50));
    fix.sched.step();
    let pool_reqs = fix.drain_pool_requests();
    assert!(
        !pool_reqs
            .iter()
            .any(|(_, req)| matches!(req, PoolRequest::Lend { .. })),
        "ready request on busy Group 1 must NEVER trigger a cross-group Lend onto Group 0: {pool_reqs:?}"
    );
    for &id in &g1_reqs {
        assert_eq!(
            fix.sched.requests.homes.get(&id),
            Some(&1),
            "Group 1 request {id:?} must stay homed on Group 1 while Group 1 is busy"
        );
        assert!(
            !fix.sched.requests.passed_over.contains_key(&id),
            "ready request on busy Group 1 must not accumulate starvation time while Group 1 is not lent"
        );
    }
    assert!(
        fix.drain_outputs().iter().all(|out| !matches!(
            out,
            Output::Events(events)
                if events.iter().any(|(_, e)| matches!(e, Event::Error { .. }))
        )),
        "no request may fail with an error when another group is busy"
    );
}

/// Regression for Issue 3 (`MoveStage::WaitingSlot`): if `groups[to].mapped_slots` shrinks while
/// `Request::Lend` is in flight so `held >= mapped_slots` when `move_lent` runs, the migration
/// must park in `MoveStage::WaitingSlot` without overbooking `Request::Attach`, then attach and
/// complete once a slot on `to` opens (`flush_waiting_move_slots`).
#[test]
fn group_move_parks_in_waiting_slot_when_target_mapped_slots_full_then_resumes() {
    let mut fix = TwoGroupFixture::new_attention_only(Some(Duration::from_secs(30)));
    let (from_owner, _) = fix.land_prefill_on_group0(1, (1..=32).collect());

    // Start cross-group move Group 0 -> Group 1 (`MoveStage::Lending`).
    fix.start_move_to_group(1, 1);
    let move_reqs = fix.flush_stamped_for(GroupId(0));
    let lend_id = move_reqs
        .iter()
        .find_map(|(pid, req)| match req {
            PoolRequest::Lend { owner, .. } if *owner == from_owner => Some(*pid),
            _ => None,
        })
        .expect("group migration submits Request::Lend");

    // Simulate Group 1's mapped slot bound shrinking to 0 while `Lend` was in flight.
    fix.sched.groups[1].mapped_slots = 0;
    fix.push_completion(lend_id, Completion::Done);
    fix.sched.step();

    // Must NOT submit `Attach` or increment `groups[1].held` past `mapped_slots`!
    let after_lend = fix.flush_stamped_for(GroupId(1));
    assert!(
        !after_lend
            .iter()
            .any(|(_, req)| matches!(req, PoolRequest::Attach { .. })),
        "move_lent must park in WaitingSlot instead of overbooking Request::Attach: {after_lend:?}"
    );
    assert_eq!(fix.sched.groups[1].held, 0);
    assert_eq!(
        fix.sched.group_slot_demand(1),
        1,
        "WaitingSlot migration must keep reserving target slot demand"
    );
    assert!(fix.sched.handoff.has_waiting_move_slots());

    // Open 1 slot on Group 1 and wake via `flush_waiting_move_slots` (the exact path invoked by
    // `unhold` and `resized`).
    fix.sched.groups[1].mapped_slots = 1;
    fix.sched.flush_waiting_move_slots();
    fix.sched.step();

    let after_wake = fix.flush_stamped_for(GroupId(1));
    assert_eq!(fix.sched.groups[1].held, 1);
    assert!(!fix.sched.handoff.has_waiting_move_slots());
    let mut attached_owner = None;
    let mut import_id = None;
    for (pid, req) in after_wake {
        match req {
            PoolRequest::Attach { owner, group } => {
                assert_eq!(group, GroupId(1));
                attached_owner = Some(owner);
                fix.push_completion(pid, Completion::Attached { slot: 0 });
            }
            PoolRequest::Import { owner, lender, .. } => {
                assert_eq!(lender.owner, from_owner);
                assert_eq!(Some(owner), attached_owner);
                import_id = Some(pid);
            }
            other => panic!("unexpected pool request after WaitingSlot wake: {other:?}"),
        }
    }
    let import_id = import_id.expect("woken WaitingSlot move must submit Request::Import");
    fix.push_completion(import_id, Completion::Imported { pages: Vec::new() });
    fix.sched.step();
    assert_eq!(fix.sched.groups[0].held, 0);
    assert_eq!(fix.sched.requests.homes.get(&RequestId(1)), Some(&1));
}

/// Regression for Issue 3 (`Scheduler::attach_failed`): if `BufferPool` ever answers
/// `Request::Attach` during a move with `Completion::Shortage` (or `Refused`), the scheduler must
/// unwind `groups[to].held`, detach the lent source owner `from` on Group 0, fail the request
/// cleanly, and NEVER emit a doomed `Request::Detach { owner: new_owner }` that would fail with
/// `Cause::Owner`.
#[test]
fn attach_shortage_during_move_unwinds_held_without_doomed_detach() {
    let mut fix = TwoGroupFixture::new_attention_only(Some(Duration::from_secs(30)));
    let (from_owner, _) = fix.land_prefill_on_group0(1, (1..=32).collect());

    fix.start_move_to_group(1, 1);
    let move_reqs = fix.flush_stamped_for(GroupId(0));
    let lend_id = move_reqs
        .iter()
        .find_map(|(pid, req)| match req {
            PoolRequest::Lend { owner, .. } if *owner == from_owner => Some(*pid),
            _ => None,
        })
        .expect("group migration submits Request::Lend");
    fix.push_completion(lend_id, Completion::Done);
    fix.sched.step();

    let after_lend = fix.flush_stamped_for(GroupId(1));
    let (attach_id, new_owner) = after_lend
        .iter()
        .find_map(|(pid, req)| match req {
            PoolRequest::Attach { owner, group } if *group == GroupId(1) => Some((*pid, *owner)),
            _ => None,
        })
        .expect("move_lent submits Request::Attach on Group 1");
    let import_id = after_lend.iter().find_map(|(pid, req)| match req {
        PoolRequest::Import { owner, .. } if *owner == new_owner => Some(*pid),
        _ => None,
    });
    assert_eq!(fix.sched.groups[1].held, 1);

    // Pool refuses `Attach` with `Shortage` (and any pipelined `Import` with `Cause::Owner`).
    fix.push_completion(
        attach_id,
        Completion::Shortage {
            owner: Some(new_owner),
            rollback_pages: Vec::new(),
        },
    );
    if let Some(import_id) = import_id {
        fix.push_completion(
            import_id,
            Completion::Refused {
                cause: Cause::Owner,
            },
        );
    }
    fix.sched.step();

    let cleanup_reqs = fix.drain_pool_requests();
    assert!(
        !cleanup_reqs.iter().any(
            |(_, req)| matches!(req, PoolRequest::Detach { owner, .. } if *owner == new_owner)
        ),
        "failed Attach must NEVER submit a doomed Detach for the unattached new_owner: {cleanup_reqs:?}"
    );
    let detach_from_id = cleanup_reqs
        .iter()
        .find_map(|(pid, req)| match req {
            PoolRequest::Detach { owner, .. } if *owner == from_owner => Some(*pid),
            _ => None,
        })
        .expect("failed move Attach must still detach the lent source owner on Group 0");

    assert_eq!(
        fix.sched.groups[1].held, 0,
        "target group held count must unwind immediately when Attach fails"
    );
    fix.push_completion(detach_from_id, Completion::Done);
    fix.sched.step();
    assert_eq!(
        fix.sched.groups[0].held, 0,
        "source group held count must unwind when source Detach completes"
    );
    assert!(
        fix.drain_outputs().iter().any(|out| matches!(
            out,
            Output::Events(events)
                if events.iter().any(|(id, e)| *id == RequestId(1) && matches!(e, Event::Error { .. }))
        )),
        "request must receive a clean terminal Event::Error on Attach failure"
    );
}

/// Regression for P1 (`Scheduler::attach_failed` across `Handoff`, `Adopting`, and
/// `Returning { token: Some(_) }`): when `BufferPool` answers `Request::Attach` with `Shortage`
/// or `Refused` for a continuation in any of these phases, the scheduler must clear the entry from
/// `handoff.imports` (plus `adopted`/`adoptions_done`/`in_place`), settle `Serving` without
/// computing on an unattached owner, unwind `groups[home].held` cleanly, and NEVER emit a doomed
/// `Request::Detach`.
#[test]
fn attach_shortage_during_handoff_adopting_and_returning_clears_imports_and_held() {
    let make_cont = |id: u64, endpoint: Option<String>, root: [u8; 32]| {
        Request::Generation(Box::new(GenerationRequest {
            request_id: RequestId(id),
            prompt_token_ids: (100..133).collect(),
            multimodal_inputs: Default::default(),
            sampling: SamplingParams::default(),
            max_und_tokens: 8,
            priority: 0,
            cache: CachePolicy::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: Some(proto::request::Lend {
                endpoint,
                session: 99,
                owner: 700 + id,
                tokens: 32,
                root: Some(root),
            }),
            extras: Default::default(),
            trace: 0,
        }))
    };

    // 1. `ImportPhase::Handoff` (remote-endpoint lend, no in-place `Take`):
    {
        let mut fix = TwoGroupFixture::new_attention_only(Some(Duration::from_secs(30)));
        let root = fix.sched.lend_root_for_test(0);
        fix.sched.apply(Message::AddRequest(
            make_cont(10, Some("10.0.0.2:9000".to_owned()), root),
            std::num::NonZeroU32::new(64).expect("nonzero window"),
            Vec::new(),
        ));
        fix.sched.step();
        let reqs = fix.flush_stamped_for(GroupId(0));
        let (attach_id, owner) = reqs
            .iter()
            .find_map(|(pid, req)| match req {
                PoolRequest::Attach { owner, .. } => Some((*pid, *owner)),
                _ => None,
            })
            .expect("Handoff continuation submits Request::Attach");
        let import_id = reqs.iter().find_map(|(pid, req)| match req {
            PoolRequest::Import { owner: o, .. } if *o == owner => Some(*pid),
            _ => None,
        });
        assert!(matches!(
            fix.sched.handoff.imports.get(&owner).map(|e| &e.phase),
            Some(crate::scheduler::handoff::ImportPhase::Handoff { .. })
        ));
        assert_eq!(fix.sched.groups[0].held, 1);

        fix.push_completion(
            attach_id,
            Completion::Shortage {
                owner: Some(owner),
                rollback_pages: Vec::new(),
            },
        );
        if let Some(import_id) = import_id {
            fix.push_completion(
                import_id,
                Completion::Refused {
                    cause: Cause::Owner,
                },
            );
        }
        fix.sched.step();

        let follow_up = fix.drain_pool_requests();
        assert!(
            !follow_up
                .iter()
                .any(|(_, req)| matches!(req, PoolRequest::Detach { owner: o, .. } if *o == owner)),
            "failed Handoff Attach must never submit a doomed Detach: {follow_up:?}"
        );
        assert!(
            fix.sched.handoff.imports.is_empty(),
            "failed Handoff Attach must remove Handoff entry from handoff.imports"
        );
        assert!(!fix.sched.handoff.has_pending_transfers());
        assert_eq!(fix.sched.groups[0].held, 0);
        assert!(fix.drain_outputs().iter().any(|out| matches!(
            out,
            Output::Events(events)
                if events.iter().any(|(id, e)| *id == RequestId(10) && matches!(e, Event::Error { .. }))
        )));
    }

    // 2. `ImportPhase::Adopting` (same-pool lend, pipelined `Request::Take`):
    {
        let mut fix = TwoGroupFixture::new_attention_only(Some(Duration::from_secs(30)));
        let root = fix.sched.lend_root_for_test(0);
        fix.sched.apply(Message::AddRequest(
            make_cont(11, None, root),
            std::num::NonZeroU32::new(64).expect("nonzero window"),
            Vec::new(),
        ));
        fix.sched.step();
        let reqs = fix.flush_stamped_for(GroupId(0));
        let (attach_id, owner) = reqs
            .iter()
            .find_map(|(pid, req)| match req {
                PoolRequest::Attach { owner, .. } => Some((*pid, *owner)),
                _ => None,
            })
            .expect("Adopting continuation submits Request::Attach");
        let take_ids: Vec<_> = reqs
            .iter()
            .filter_map(|(pid, req)| match req {
                PoolRequest::Take { owner: o, .. } if *o == owner => Some(*pid),
                _ => None,
            })
            .collect();
        assert!(!take_ids.is_empty());
        assert!(matches!(
            fix.sched.handoff.imports.get(&owner).map(|e| &e.phase),
            Some(crate::scheduler::handoff::ImportPhase::Adopting { .. })
        ));
        assert_eq!(fix.sched.groups[0].held, 1);

        fix.push_completion(attach_id, Completion::Refused { cause: Cause::Size });
        for take_id in take_ids {
            fix.push_completion(
                take_id,
                Completion::Refused {
                    cause: Cause::Owner,
                },
            );
        }
        fix.sched.step();

        let follow_up = fix.drain_pool_requests();
        assert!(
            !follow_up
                .iter()
                .any(|(_, req)| matches!(req, PoolRequest::Detach { owner: o, .. } if *o == owner)),
            "failed Adopting Attach must never submit a doomed Detach: {follow_up:?}"
        );
        assert!(
            fix.sched.handoff.imports.is_empty(),
            "failed Adopting Attach must remove Adopting entry from handoff.imports"
        );
        assert!(fix.sched.handoff.adopted.is_empty());
        assert!(fix.sched.handoff.adoptions_done.is_empty());
        assert!(fix.sched.handoff.in_place.is_empty());
        assert_eq!(fix.sched.groups[0].held, 0);
        assert!(fix.drain_outputs().iter().any(|out| matches!(
            out,
            Output::Events(events)
                if events.iter().any(|(id, e)| *id == RequestId(11) && matches!(e, Event::Error { .. }))
        )));
    }

    // 3. `ImportPhase::Returning` of a request (unsubmitted `Handoff` transitioned to
    // zero-page return before its `Request::Attach` reply arrived):
    {
        let mut fix = TwoGroupFixture::new_attention_only(Some(Duration::from_secs(30)));
        let root = fix.sched.lend_root_for_test(0);
        fix.sched.apply(Message::AddRequest(
            make_cont(12, Some("10.0.0.2:9000".to_owned()), root),
            std::num::NonZeroU32::new(64).expect("nonzero window"),
            Vec::new(),
        ));
        fix.sched.step();
        let reqs = fix.flush_stamped_for(GroupId(0));
        let (attach_id, owner) = reqs
            .iter()
            .find_map(|(pid, req)| match req {
                PoolRequest::Attach { owner, .. } => Some((*pid, *owner)),
                _ => None,
            })
            .expect("continuation submits Request::Attach");
        let import_id = reqs.iter().find_map(|(pid, req)| match req {
            PoolRequest::Import { owner: o, .. } if *o == owner => Some(*pid),
            _ => None,
        });
        // Transition the pending `Handoff` entry into `ImportPhase::Returning` of a request
        // as `return_failed_handoff` does before `Attach` replies.
        let pending = fix
            .sched
            .handoff
            .imports
            .remove(&owner)
            .expect("Handoff entry exists");
        let crate::scheduler::handoff::ImportPhase::Handoff { token, .. } = pending.phase else {
            panic!("expected ImportPhase::Handoff");
        };
        fix.sched.handoff.imports.insert(
            owner,
            crate::scheduler::handoff::PendingImport {
                owner: pending.owner,
                home: pending.home,
                lender: pending.lender,
                held: pending.held,
                phase: crate::scheduler::handoff::ImportPhase::Returning {
                    then: crate::scheduler::handoff::AfterReturn::Fail(token),
                },
            },
        );

        fix.push_completion(
            attach_id,
            Completion::Shortage {
                owner: Some(owner),
                rollback_pages: Vec::new(),
            },
        );
        if let Some(import_id) = import_id {
            fix.push_completion(
                import_id,
                Completion::Refused {
                    cause: Cause::Owner,
                },
            );
        }
        fix.sched.step();

        let follow_up = fix.drain_pool_requests();
        assert!(
            !follow_up.iter().any(|(_, req)| match req {
                PoolRequest::Detach { owner: o, .. } | PoolRequest::Pin { owner: o, .. } => {
                    *o == owner
                }
                PoolRequest::Grow { .. } => true,
                _ => false,
            }),
            "failed Returning(Some) Attach must refuse cleanly without Detach/Grow/Pin: {follow_up:?}"
        );
        assert!(
            fix.sched.handoff.imports.is_empty(),
            "failed Returning(Some) Attach must remove Returning entry from handoff.imports"
        );
        assert_eq!(fix.sched.groups[0].held, 0);
        assert!(fix.take_batches().is_empty());
        assert!(fix.drain_outputs().iter().any(|out| matches!(
            out,
            Output::Events(events)
                if events.iter().any(|(id, e)| *id == RequestId(12) && matches!(e, Event::Error { .. }))
        )));
    }
}

#[test]
fn returning_for_group_isolates_dp_groups_and_ignores_streaming_follows() {
    let mut fix = TwoGroupFixture::new(None);
    assert!(!fix.sched.returning_for_group(0));
    assert!(!fix.sched.returning_for_group(1));

    // 1. Active in-flight batch + pending carrier on group 1 must NOT make group 0 report
    // `returning_for_group(0) == true`.
    fix.sched.groups[1].in_flight = 1;
    fix.sched
        .control
        .take(hlse_core::serving::ControlInput::MarkCarrier {
            group: 1,
            urgent: true,
        });
    assert!(
        !fix.sched.returning_for_group(0),
        "group 1 in-flight batch/carrier must not mask a shortage stall on group 0"
    );
    assert!(fix.sched.returning_for_group(1));
    fix.sched.groups[1].in_flight = 0;
    fix.sched
        .control
        .take(hlse_core::serving::ControlInput::ClearCarrier { group: 1 });

    // 2. Group-1-only eviction must NOT mark group 0 as returning.
    let key_g1 = storage::Key([0x77; 32]);
    fix.sched.blocks.evicts.record_group(key_g1, 1);
    fix.sched.blocks.evicts.pending_evicts.push(key_g1);
    assert!(
        !fix.sched.returning_for_group(0),
        "group 1 pending eviction must not mark group 0 as returning"
    );
    assert!(fix.sched.returning_for_group(1));
    fix.sched.blocks.evicts.clear_retry_key(&key_g1);
    assert!(!fix.sched.returning_for_group(1));

    // 3. An outstanding `Grow` on group 1 must NOT mark group 0 as returning, while an open
    // streaming `Import { follow: true }` on group 0 must ALSO leave
    // `returning_for_group(0) == false` because a passive streaming follow never returns room.
    let owner_g1 = OwnerId(901);
    fix.sched.pair.submit(PoolRequest::Attach {
        owner: owner_g1,
        group: GroupId(1),
    });
    fix.sched
        .pair
        .submit_grows(GroupId(1), 0, vec![(owner_g1, vec![(0, 16)])]);
    fix.sched.pair.post().expect("post group 1 grow");
    assert!(
        !fix.sched.returning_for_group(0),
        "group 1 outstanding Grow must not mark group 0 as returning"
    );
    assert!(fix.sched.returning_for_group(1));

    let owner_g0 = OwnerId(902);
    fix.sched.pair.submit(PoolRequest::Attach {
        owner: owner_g0,
        group: GroupId(0),
    });
    fix.sched.pair.post().expect("post group 0 attach");
    let reqs = fix.drain_pool_requests();
    for (pid, req) in reqs {
        if let PoolRequest::Attach { owner, .. } = req
            && owner == owner_g0
        {
            fix.push_completion(pid, Completion::Attached { slot: 0 });
        }
    }
    fix.sched.step();
    assert!(!fix.sched.returning_for_group(0));

    fix.sched.pair.submit(PoolRequest::Import {
        owner: owner_g0,
        lender: storage::runtime::Lender {
            endpoint: None,
            session: 1,
            owner: OwnerId(1),
        },
        tables: vec![(0, 0, 1)],
        follow: true,
        transport: storage::runtime::TransportCode(0),
        trace: 0,
    });
    fix.sched
        .pair
        .post()
        .expect("post group 0 streaming follow");
    assert!(
        !fix.sched.returning_for_group(0),
        "long-lived streaming Import {{ follow: true }} on group 0 must not block preemption"
    );
}

/// Regression for M4 cross-layout `Request::Seal` storm: when a non-publishing cross-layout
/// continuation (`same_root = false`) lands `Import` for full blocks `0..3` plus partial tail
/// tokens (`56` tokens with `block_size = 16`, i.e. 3 full blocks + 8 tail tokens),
/// `BufferPool::imported` already mounts those imported full blocks with `Block::committed = true`.
/// `complete_import` must therefore suppress redundant `Request::Seal` traffic for blocks `0..3`
/// while still emitting `Request::Seal` once subsequent decode steps fill block `3` (`64` tokens).
#[test]
fn cross_layout_import_suppresses_redundant_seal_but_seals_newly_decoded_block() {
    let mut fix = TwoGroupFixture::new_attention_only(Some(Duration::from_secs(30)));
    fix.sched.handoff.can_seal = true;

    // Cross-layout lend (`root != Some(lend_root(0))`) -> `writes = false` -> `Output::Seal`.
    // 32 prompt + 24 prior generated = 56 tokens; 55 lent tokens = 3 full blocks (0..48) +
    // 7 tokens into block 3, leaving 1 token to decode immediately.
    fix.sched.apply(Message::AddRequest(
        Request::Generation(Box::new(GenerationRequest {
            request_id: RequestId(10),
            prompt_token_ids: (100..132).collect(),
            multimodal_inputs: Default::default(),
            sampling: SamplingParams::default(),
            max_und_tokens: 64,
            priority: 0,
            cache: CachePolicy::default(),
            generated_token_ids: (700..724).collect(),
            adapter: 0,
            transfer: false,
            lend: Some(proto::request::Lend {
                endpoint: Some("10.0.0.2:9000".to_owned()),
                session: 99,
                owner: 501,
                tokens: 55,
                root: Some([0xEE; 32]),
            }),
            extras: Default::default(),
            trace: 0,
        })),
        std::num::NonZeroU32::new(64).expect("nonzero window"),
        Vec::new(),
    ));

    let mut import_landed = false;
    let mut decode_steps = 0usize;
    let mut seals_before_decode: Vec<u32> = Vec::new();
    let mut seals_after_decode: Vec<u32> = Vec::new();

    for _ in 0..40 {
        fix.sched.step();
        let reqs = fix.drain_pool_requests();
        for (pid, req) in reqs {
            match req {
                PoolRequest::Attach { group, .. } => {
                    let g = group.0 as usize;
                    let slot = fix.next_slot[g];
                    fix.next_slot[g] += 1;
                    fix.push_completion(pid, Completion::Attached { slot });
                }
                PoolRequest::Import { .. } => {
                    fix.push_completion(pid, Completion::Imported { pages: Vec::new() });
                    import_landed = true;
                }
                PoolRequest::Grow { items, .. } => {
                    for (o, reaches) in items {
                        let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                        fix.push_completion(
                            pid,
                            Completion::Place {
                                owner: o,
                                blocks: Vec::new(),
                                through,
                            },
                        );
                    }
                }
                PoolRequest::Seal { at, .. } => {
                    if decode_steps == 0 {
                        seals_before_decode.push(at);
                    } else {
                        seals_after_decode.push(at);
                    }
                    fix.push_completion(pid, Completion::Done);
                }
                _ => {}
            }
        }

        // Run decode steps until position reaches 64 (filling block 3).
        for batch in fix.take_batches() {
            decode_steps += 1;
            let calls = batch
                .requests
                .iter()
                .map(|_| CallOutput {
                    status: CallStatus::Ok,
                    error_code: None,
                    error_message: None,
                    tokens: vec![903],
                    committed: 1,
                    token_logprobs: Vec::new(),
                    prompt_logprobs: Vec::new(),
                    media_output: None,
                })
                .collect();
            fix.sched.apply(Message::Output(
                batch,
                Ok(BatchOutput {
                    calls,
                    timing: TimingCounters::default(),
                    forward_stats: None,
                }),
            ));
        }
        if seals_after_decode.contains(&3) {
            break;
        }
    }

    assert!(import_landed, "cross-layout handoff import must complete");
    assert!(
        seals_before_decode.is_empty(),
        "already-imported full blocks 0..3 must not emit redundant Request::Seal, got {seals_before_decode:?}"
    );
    assert_eq!(
        seals_after_decode,
        vec![3],
        "newly decoded block 3 (reaching 64 tokens) must still emit Request::Seal without re-sealing 0..3"
    );
}

/// Regression for migrated decoding continuations starving behind multi-chunk fresh prefills:
/// `Scheduler::request_fields` must include `entry.input.generated_token_ids.len()` in
/// `Fields::generated` so `Fcfs` (`Role::of`) classifies a resumed decoding continuation as
/// `Decode` even before it emits its first token on the new epoch, interleaving its decode turn
/// instead of queuing it behind every chunk of an earlier prompt.
#[test]
fn migrated_decode_continuation_reports_prior_generated_and_interleaves_with_chunked_prefill() {
    let mut fix = TwoGroupFixture::new_attention_only(Some(Duration::from_secs(30)));
    let root = fix.sched.lend_root_for_test(0);

    let add_fresh_prompt = |fix: &mut TwoGroupFixture, id: u64, base: u32| {
        fix.sched.apply(Message::AddRequest(
            Request::Generation(Box::new(GenerationRequest {
                request_id: RequestId(id),
                prompt_token_ids: (base..base + 192).collect(),
                multimodal_inputs: Default::default(),
                sampling: SamplingParams::default(),
                max_und_tokens: 8,
                priority: 0,
                cache: CachePolicy::default(),
                generated_token_ids: Vec::new(),
                adapter: 0,
                transfer: false,
                lend: None,
                extras: Default::default(),
                trace: 0,
            })),
            std::num::NonZeroU32::new(64).expect("nonzero window"),
            Vec::new(),
        ));
    };

    // Enqueue two 192-token fresh prompts (one per group) plus one migrated decoding continuation
    // (prompt 32 + 3 prior generated tokens, 34 lent positions -> 1 pending decode token) that
    // lands on group 0 beside prompt 1. All three enter on the first step; answering their
    // `Attach` and `Import` completions together makes prompt 1 and continuation 3 runnable on
    // group 0 at the same step.
    add_fresh_prompt(&mut fix, 1, 100);
    add_fresh_prompt(&mut fix, 2, 400);
    fix.sched.apply(Message::AddRequest(
        Request::Generation(Box::new(GenerationRequest {
            request_id: RequestId(3),
            prompt_token_ids: (700..732).collect(),
            multimodal_inputs: Default::default(),
            sampling: SamplingParams::default(),
            max_und_tokens: 8,
            priority: 0,
            cache: CachePolicy::default(),
            generated_token_ids: vec![900, 901, 902],
            adapter: 0,
            transfer: false,
            lend: Some(proto::request::Lend {
                endpoint: Some("10.0.0.2:9000".to_owned()),
                session: 99,
                owner: 703,
                tokens: 34,
                root: Some(root),
            }),
            extras: Default::default(),
            trace: 0,
        })),
        std::num::NonZeroU32::new(64).expect("nonzero window"),
        Vec::new(),
    ));

    // Step once to submit Attach/Import for all three requests, then answer them together.
    fix.sched.step();
    for (pid, req) in fix.drain_pool_requests() {
        match req {
            PoolRequest::Attach { group, .. } => {
                let g = group.0 as usize;
                let slot = fix.next_slot[g];
                fix.next_slot[g] += 1;
                fix.push_completion(pid, Completion::Attached { slot });
            }
            PoolRequest::Import { .. } => {
                fix.push_completion(pid, Completion::Imported { pages: Vec::new() });
            }
            PoolRequest::Grow { items, .. } => {
                for (o, reaches) in items {
                    let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                    fix.push_completion(
                        pid,
                        Completion::Place {
                            owner: o,
                            blocks: Vec::new(),
                            through,
                        },
                    );
                }
            }
            _ => {}
        }
    }

    assert_eq!(fix.sched.requests.homes.get(&RequestId(1)), Some(&0));
    assert_eq!(fix.sched.requests.homes.get(&RequestId(3)), Some(&0));

    // Run at most two group-0 batches: Fcfs opens with one 64-token prefill chunk of request 1
    // (leaving 128 prompt tokens uncomputed) and must then immediately schedule request 3's
    // decode turn rather than running request 1's remaining two prefill chunks first.
    let mut g0_batches: Vec<(String, Vec<RequestId>)> = Vec::new();
    for _ in 0..16 {
        fix.sched.step();
        for (pid, req) in fix.drain_pool_requests() {
            if let PoolRequest::Grow { items, .. } = req {
                for (o, reaches) in items {
                    let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                    fix.push_completion(
                        pid,
                        Completion::Place {
                            owner: o,
                            blocks: Vec::new(),
                            through,
                        },
                    );
                }
            }
        }
        let submitted = fix.take_batches();
        for batch in submitted {
            let req_ids = batch.requests.clone();
            if batch.group == GroupId(0) {
                g0_batches.push((batch.function.to_string(), req_ids));
            }
            let calls = batch
                .requests
                .iter()
                .enumerate()
                .map(|(i, _)| {
                    let samples = batch.columns.rows.logits_rows.get(i).copied().unwrap_or(-1) >= 0;
                    let span = batch
                        .columns
                        .rows
                        .query_offsets
                        .get(i + 1)
                        .zip(batch.columns.rows.query_offsets.get(i))
                        .map_or(1, |(&end, &start)| (end - start).max(1) as u32);
                    CallOutput {
                        status: CallStatus::Ok,
                        error_code: None,
                        error_message: None,
                        tokens: if samples { vec![903] } else { Vec::new() },
                        committed: span,
                        token_logprobs: Vec::new(),
                        prompt_logprobs: Vec::new(),
                        media_output: None,
                    }
                })
                .collect();
            fix.sched.apply(Message::Output(
                batch,
                Ok(BatchOutput {
                    calls,
                    timing: TimingCounters::default(),
                    forward_stats: None,
                }),
            ));
        }
        if g0_batches.len() >= 2 {
            break;
        }
    }

    assert_eq!(
        g0_batches.len(),
        2,
        "expected two group-0 batches, got {g0_batches:?}"
    );
    assert_eq!(g0_batches[0].0, "prefill");
    assert_eq!(g0_batches[0].1, vec![RequestId(1)]);
    assert_eq!(
        g0_batches[1].0, "decode",
        "second group-0 batch must interleave migrated continuation decode instead of starving it behind chunked prefill: {g0_batches:?}"
    );
    assert_eq!(g0_batches[1].1, vec![RequestId(3)]);
}

/// Regression for coalesced `Request::Lend -> Completion::Done` bursts:
/// When multiple running requests sharing a published prefix have their `Request::Lend` answers
/// arrive in the same `Scheduler::step`, every `Event::Migratable` must be emitted immediately
/// across the burst while deferred `Output::Forget` cleanup runs at flush and releases the shared
/// prefix blocks back to the evictable catalogue exactly once.
#[test]
fn coalesced_lend_burst_delivers_all_migratables_and_releases_shared_prefix() {
    let mut fix = TwoGroupFixture::new_attention_only(Some(Duration::from_secs(30)));
    let shared_prefix: Vec<u32> = (1..=32).collect();

    let add_req = |fix: &mut TwoGroupFixture, id: u64, tail_base: u32| {
        let mut prompt = shared_prefix.clone();
        prompt.extend(tail_base..tail_base + 8);
        fix.sched.apply(Message::AddRequest(
            Request::Generation(Box::new(GenerationRequest {
                request_id: RequestId(id),
                prompt_token_ids: prompt,
                multimodal_inputs: Default::default(),
                sampling: SamplingParams::default(),
                max_und_tokens: 16,
                priority: 0,
                cache: CachePolicy::default(),
                generated_token_ids: Vec::new(),
                adapter: 0,
                transfer: false,
                lend: None,
                extras: Default::default(),
                trace: 0,
            })),
            std::num::NonZeroU32::new(64).expect("nonzero window"),
            Vec::new(),
        ));
    };

    // Admit and prefill Request 1 on group 0 first so the 2 shared prefix blocks are published,
    // then admit Request 2 (group 1) and Request 3 (group 0, hitting Request 1's shared prefix)
    // so group 0 has two running holders of the exact same published prefix blocks when the
    // coalesced `Request::Lend` burst fires.
    add_req(&mut fix, 1, 100);
    let mut committed_keys = Vec::new();
    let mut prefilled = std::collections::HashSet::new();
    let mut added_peers = false;
    for _ in 0..32 {
        fix.sched.step();
        for (pid, req) in fix.drain_pool_requests() {
            match req {
                PoolRequest::Attach { group, .. } => {
                    let g = group.0 as usize;
                    let slot = fix.next_slot[g];
                    fix.next_slot[g] += 1;
                    fix.push_completion(pid, Completion::Attached { slot });
                }
                PoolRequest::Grow { items, .. } => {
                    for (o, reaches) in items {
                        let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                        fix.push_completion(
                            pid,
                            Completion::Place {
                                owner: o,
                                blocks: Vec::new(),
                                through,
                            },
                        );
                    }
                }
                PoolRequest::Pin { keys, .. } => {
                    fix.push_completion(
                        pid,
                        Completion::Pinned {
                            blocks: vec![Vec::new(); keys.len()],
                            host: 0,
                        },
                    );
                }
                PoolRequest::Commit { key, .. } => {
                    committed_keys.push(key);
                    fix.push_completion(pid, Completion::Committed);
                }
                _ => {}
            }
        }
        for batch in fix.take_batches() {
            for &id in &batch.requests {
                prefilled.insert(id);
            }
            let calls = batch
                .requests
                .iter()
                .enumerate()
                .map(|(i, _)| {
                    let span = batch
                        .columns
                        .rows
                        .query_offsets
                        .get(i + 1)
                        .zip(batch.columns.rows.query_offsets.get(i))
                        .map_or(1, |(&end, &start)| (end - start).max(1) as u32);
                    CallOutput {
                        status: CallStatus::Ok,
                        error_code: None,
                        error_message: None,
                        tokens: vec![900 + i as u32],
                        committed: span,
                        token_logprobs: Vec::new(),
                        prompt_logprobs: Vec::new(),
                        media_output: None,
                    }
                })
                .collect();
            fix.sched.apply(Message::Output(
                batch,
                Ok(BatchOutput {
                    calls,
                    timing: TimingCounters::default(),
                    forward_stats: None,
                }),
            ));
        }
        if !added_peers
            && prefilled.contains(&RequestId(1))
            && committed_keys.len() >= 2
            && fix.sched.blocks.publishes.is_empty()
        {
            added_peers = true;
            add_req(&mut fix, 2, 200);
            add_req(&mut fix, 3, 300);
        }
        if added_peers
            && prefilled.len() == 3
            && fix.sched.blocks.publishes.is_empty()
            && fix.sched.groups.iter().all(|g| g.in_flight == 0)
        {
            break;
        }
    }
    assert_eq!(prefilled.len(), 3, "all three requests must finish prefill");
    assert!(
        committed_keys.len() >= 2,
        "expected at least 2 published shared blocks before drain, got {}",
        committed_keys.len()
    );
    while fix.out_rx.try_recv().is_ok() {}

    // Trigger a lending drain and answer ALL 3 `Request::Lend` completions in the same ring batch.
    let (reply_tx, _reply_rx) = crossbeam_channel::bounded(1);
    fix.sched.apply(Message::Drain(
        proto::request::MigrationCause::Drain,
        Some(std::time::Instant::now()),
        false,
        true,
        reply_tx,
    ));
    let mut lend_pids = Vec::new();
    for _ in 0..16 {
        fix.sched.step();
        for (pid, req) in fix.drain_pool_requests() {
            match req {
                PoolRequest::Lend { .. } => lend_pids.push(pid),
                PoolRequest::Grow { items, .. } => {
                    for (o, reaches) in items {
                        let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                        fix.push_completion(
                            pid,
                            Completion::Place {
                                owner: o,
                                blocks: Vec::new(),
                                through,
                            },
                        );
                    }
                }
                PoolRequest::Commit { .. } => {
                    fix.push_completion(pid, Completion::Committed);
                }
                _ => {}
            }
        }
        for batch in fix.take_batches() {
            let calls = batch
                .requests
                .iter()
                .enumerate()
                .map(|(i, _)| {
                    let span = batch
                        .columns
                        .rows
                        .query_offsets
                        .get(i + 1)
                        .zip(batch.columns.rows.query_offsets.get(i))
                        .map_or(1, |(&end, &start)| (end - start).max(1) as u32);
                    CallOutput {
                        status: CallStatus::Ok,
                        error_code: None,
                        error_message: None,
                        tokens: vec![950 + i as u32],
                        committed: span,
                        token_logprobs: Vec::new(),
                        prompt_logprobs: Vec::new(),
                        media_output: None,
                    }
                })
                .collect();
            fix.sched.apply(Message::Output(
                batch,
                Ok(BatchOutput {
                    calls,
                    timing: TimingCounters::default(),
                    forward_stats: None,
                }),
            ));
        }
        if lend_pids.len() == 3 {
            break;
        }
    }
    assert_eq!(
        lend_pids.len(),
        3,
        "drain must lend all three running requests"
    );

    // Push all 3 `Completion::Done` before stepping so `dispatch_or_coalesce` batches the burst.
    for pid in lend_pids {
        fix.push_completion(pid, Completion::Done);
    }
    fix.sched.step();

    let mut migrated = Vec::new();
    while let Ok(out) = fix.out_rx.try_recv() {
        if let Output::Events(events) = out {
            for (id, ev) in events {
                if let Event::Migratable { lend: Some(_), .. } = ev {
                    migrated.push(id);
                }
            }
        }
    }
    migrated.sort_by_key(|id| id.0);
    assert_eq!(
        migrated,
        vec![RequestId(1), RequestId(2), RequestId(3)],
        "coalesced Lend burst must emit Event::Migratable for every lent request"
    );
    assert!(
        fix.sched.requests.is_empty(),
        "deferred Forget cleanup must run at CoalescedCompletions::flush"
    );
    for key in &committed_keys {
        let id = fix
            .sched
            .blocks
            .catalogue
            .id_of(key)
            .expect("published block must remain in catalogue");
        assert!(
            !fix.sched.blocks.catalogue.is_held(id),
            "shared prefix block {id} must be unheld after all lent holders are forgotten"
        );
    }
}

/// Regression for mixed in-place + newly committed tail `Publish`:
/// When a migrated continuation takes a leading prefix in place via `Request::Take` and imports a
/// newly filled tail block via `Request::Import`, only the newly committed tail issues
/// `Request::Commit`, in-place blocks are tracked with `in_place = true` so host-tier offers skip
/// them, and all published blocks end up held in the catalogue after the tail commits.
#[test]
fn mixed_in_place_and_new_commit_publish_marks_in_place_and_commits_only_tail() {
    let mut fix = TwoGroupFixture::new_attention_only(Some(Duration::from_secs(30)));
    let root = fix.sched.lend_root_for_test(0);

    // 50 prompt tokens with 48 lent positions (= 3 full 16-token blocks: 0, 1, 2).
    // `endpoint: None` matches this scheduler's own local pool (`Request::Take` in-place adoption).
    fix.sched.apply(Message::AddRequest(
        Request::Generation(Box::new(GenerationRequest {
            request_id: RequestId(11),
            prompt_token_ids: (10..60).collect(),
            multimodal_inputs: Default::default(),
            sampling: SamplingParams::default(),
            max_und_tokens: 8,
            priority: 0,
            cache: CachePolicy::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: Some(proto::request::Lend {
                endpoint: None,
                session: 99,
                owner: 700,
                tokens: 48,
                root: Some(root),
            }),
            extras: Default::default(),
            trace: 0,
        })),
        std::num::NonZeroU32::new(64).expect("nonzero window"),
        Vec::new(),
    ));

    let mut commit_positions = Vec::new();
    let mut saw_take = false;
    let mut saw_import = false;
    let mut pending_commit: Option<PoolRequestId> = None;
    for _ in 0..16 {
        fix.sched.step();
        for (pid, req) in fix.drain_pool_requests() {
            match req {
                PoolRequest::Attach { group, .. } => {
                    let g = group.0 as usize;
                    let slot = fix.next_slot[g];
                    fix.next_slot[g] += 1;
                    fix.push_completion(pid, Completion::Attached { slot });
                }
                PoolRequest::Take { count, .. } => {
                    assert_eq!(count, 3, "three full blocks should be requested via Take");
                    saw_take = true;
                    // Only positions 0 and 1 are taken in place; position 2 falls back to Import.
                    fix.push_completion(
                        pid,
                        Completion::Taken {
                            blocks: vec![Vec::new(), Vec::new()],
                        },
                    );
                }
                PoolRequest::Import { tables, .. } => {
                    saw_import = true;
                    assert_eq!(
                        tables,
                        vec![(0, 2, 1)],
                        "Import must copy only the remaining position 2 not taken in place"
                    );
                    fix.push_completion(pid, Completion::Imported { pages: Vec::new() });
                }
                PoolRequest::Commit { at, .. } => {
                    commit_positions.push(at);
                    pending_commit = Some(pid);
                }
                _ => {}
            }
        }
        if pending_commit.is_some() {
            break;
        }
    }

    assert!(saw_take, "local-pool continuation must issue Request::Take");
    assert!(
        saw_import,
        "partial Take must follow up with Request::Import"
    );
    assert_eq!(
        commit_positions,
        vec![2],
        "only newly imported position 2 (not in-place positions 0..2) must submit Request::Commit"
    );

    // Complete the single tail commit and verify the mixed publish settles cleanly.
    fix.push_completion(
        pending_commit.expect("tail commit pending"),
        Completion::Committed,
    );
    fix.sched.step();
    assert!(
        fix.sched.blocks.publishes.is_empty(),
        "mixed in-place + tail Publish must complete once position 2 commits"
    );
    assert_eq!(
        fix.sched.blocks.catalogue.len(),
        3,
        "all 3 blocks (2 in-place + 1 newly committed) must be registered in the catalogue"
    );
    for id in 0..3 {
        assert!(
            fix.sched.blocks.catalogue.is_held(id),
            "published block {id} must be marked held in catalogue"
        );
    }
}

/// Regression for PD speculative handoff (`serving/mod.rs:521`):
/// On a speculating group (`drafts = 3`), a `P -> D` handoff continuation that arrives with all
/// prompt positions imported and only its last generated token uncomputed (`computed + 1 == prompt`)
/// MUST co-schedule directly into the active `"verify"` batch (`count = 1`, `NO_PROPOSAL` trailing
/// slots) alongside running decode streams (`count = 4`) rather than interrupting decode with a
/// solo 1-token `"forward"` prefill graph. On step 2 it immediately expands to full `count = 4`.
#[test]
fn resumed_handoff_on_speculating_group_co_schedules_in_verify_batch_without_solo_prefill() {
    let mut fix = TwoGroupFixture::new_speculating(3);
    let root = fix.sched.lend_root_for_test(0);

    let answer_pool = |fix: &mut TwoGroupFixture| {
        for (pid, req) in fix.drain_pool_requests() {
            match req {
                PoolRequest::Attach { group, .. } => {
                    let g = group.0 as usize;
                    let slot = fix.next_slot[g];
                    fix.next_slot[g] += 1;
                    fix.push_completion(pid, Completion::Attached { slot });
                }
                PoolRequest::Import { .. } => {
                    fix.push_completion(pid, Completion::Imported { pages: Vec::new() });
                }
                PoolRequest::Grow { items, .. } => {
                    for (o, reaches) in items {
                        // Real pool places whole 16-token blocks, so a grow reaching position 20
                        // places the entire block `16..32`.
                        let raw = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                        let through = raw.div_ceil(16) * 16;
                        fix.push_completion(
                            pid,
                            Completion::Place {
                                owner: o,
                                blocks: Vec::new(),
                                through,
                            },
                        );
                    }
                }
                _ => {}
            }
        }
    };

    // 1. Submit Request 1 (fresh prompt of 10 tokens inside 16-token block 0) on group 0 and
    //    finish its prefill so it enters `"verify"` with room inside block 0 (`10..16`).
    fix.sched.apply(Message::AddRequest(
        Request::Generation(Box::new(GenerationRequest {
            request_id: RequestId(1),
            prompt_token_ids: (10..20).collect(),
            multimodal_inputs: Default::default(),
            sampling: SamplingParams::default(),
            max_und_tokens: 16,
            priority: 0,
            cache: CachePolicy::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: None,
            extras: Default::default(),
            trace: 0,
        })),
        std::num::NonZeroU32::new(64).expect("nonzero window"),
        Vec::new(),
    ));
    let mut prefill_done = false;
    for _ in 0..8 {
        fix.sched.step();
        answer_pool(&mut fix);
        for batch in fix.take_batches() {
            assert_eq!(batch.function.as_ref(), "forward");
            assert_eq!(batch.shape.mode, StepMode::PREFILL_GREEDY);
            assert_eq!(batch.requests, vec![RequestId(1)]);
            fix.sched.apply(Message::Output(
                batch,
                Ok(BatchOutput {
                    calls: vec![CallOutput {
                        status: CallStatus::Ok,
                        tokens: vec![500],
                        token_logprobs: Vec::new(),
                        prompt_logprobs: Vec::new(),
                        committed: 10,
                        error_message: None,
                        error_code: None,
                        media_output: None,
                    }],
                    timing: TimingCounters::default(),
                    forward_stats: None,
                }),
            ));
            prefill_done = true;
        }
        if prefill_done {
            break;
        }
    }
    assert!(prefill_done, "fresh prompt must complete prefill first");
    assert_eq!(fix.sched.requests.homes.get(&RequestId(1)), Some(&0));

    // 2. Submit Request 2 as a P -> D handoff continuation directly onto group 0 (prompt=32,
    //    generated=[900], lent=32 -> `computed = 32, prompt = 33`, 1 token pending). Also submit
    //    a dummy on group 1 first if round-robin would pick group 1; here we pin via `home = 0`
    //    by routing Request 2 when group 1 already holds a request or letting round-robin land on
    //    group 0 after Request 1 (group 0) and Request 99 (group 1).
    fix.sched.apply(Message::AddRequest(
        Request::Generation(Box::new(GenerationRequest {
            request_id: RequestId(99),
            prompt_token_ids: (200..216).collect(),
            multimodal_inputs: Default::default(),
            sampling: SamplingParams::default(),
            max_und_tokens: 16,
            priority: 0,
            cache: CachePolicy::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: None,
            extras: Default::default(),
            trace: 0,
        })),
        std::num::NonZeroU32::new(64).expect("nonzero window"),
        Vec::new(),
    ));
    fix.sched.apply(Message::AddRequest(
        Request::Generation(Box::new(GenerationRequest {
            request_id: RequestId(2),
            prompt_token_ids: (100..132).collect(),
            multimodal_inputs: Default::default(),
            sampling: SamplingParams::default(),
            max_und_tokens: 16,
            priority: 0,
            cache: CachePolicy::default(),
            generated_token_ids: vec![900],
            adapter: 0,
            transfer: false,
            lend: Some(proto::request::Lend {
                endpoint: Some("10.0.0.2:9000".to_owned()),
                session: 99,
                owner: 702,
                tokens: 32,
                root: Some(root),
            }),
            extras: Default::default(),
            trace: 0,
        })),
        std::num::NonZeroU32::new(64).expect("nonzero window"),
        Vec::new(),
    ));

    // Let Request 1 launch one verify batch (`10..14`) and hold BOTH it in flight and Request 2's
    // `Import` completion until both are ready. Then land Request 1's batch (`committed = 1` ->
    // `computed = 11`) and Request 2's `Import` (`computed = 32, prompt = 33`) before the next
    // `step()` so BOTH Request 1 (4-token verify) and Request 2 (1-token resumed handoff) enter
    // the exact same scheduler `Decision` on group 0.
    let mut held_r1: Option<ScheduleOutput> = None;
    let mut r2_import_pid: Option<PoolRequestId> = None;
    for _ in 0..8 {
        fix.sched.step();
        for (pid, req) in fix.drain_pool_requests() {
            match req {
                PoolRequest::Attach { group, .. } => {
                    let g = group.0 as usize;
                    let slot = fix.next_slot[g];
                    fix.next_slot[g] += 1;
                    fix.push_completion(pid, Completion::Attached { slot });
                }
                PoolRequest::Import { .. } => {
                    assert!(
                        r2_import_pid.is_none(),
                        "expected single Import for Request 2"
                    );
                    r2_import_pid = Some(pid);
                }
                PoolRequest::Grow { items, .. } => {
                    for (o, reaches) in items {
                        let raw = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                        let through = raw.div_ceil(16) * 16;
                        fix.push_completion(
                            pid,
                            Completion::Place {
                                owner: o,
                                blocks: Vec::new(),
                                through,
                            },
                        );
                    }
                }
                _ => {}
            }
        }
        for batch in fix.take_batches() {
            if batch.group == GroupId(0) {
                assert_eq!(batch.function.as_ref(), "verify");
                if batch.requests == vec![RequestId(1)] && held_r1.is_none() {
                    held_r1 = Some(batch);
                } else {
                    panic!(
                        "unexpected group-0 batch before Request 2 import settled: {} {:?}",
                        batch.function, batch.requests
                    );
                }
            }
        }
        if r2_import_pid.is_some() && held_r1.is_some() {
            break;
        }
    }
    let r2_import_pid = r2_import_pid.expect("Request 2 Import must be submitted");
    let r1_batch = held_r1.expect("Request 1 must have a verify batch in flight");
    fix.sched.apply(Message::Output(
        r1_batch,
        Ok(BatchOutput {
            calls: vec![CallOutput {
                status: CallStatus::Ok,
                tokens: vec![501],
                token_logprobs: Vec::new(),
                prompt_logprobs: Vec::new(),
                committed: 1,
                error_message: None,
                error_code: None,
                media_output: None,
            }],
            timing: TimingCounters::default(),
            forward_stats: None,
        }),
    ));
    fix.push_completion(r2_import_pid, Completion::Imported { pages: Vec::new() });

    let mut g0_verify: Option<ScheduleOutput> = None;
    for _ in 0..8 {
        fix.sched.step();
        answer_pool(&mut fix);
        for batch in fix.take_batches() {
            if batch.group != GroupId(0) {
                continue;
            }
            assert_eq!(
                batch.function.as_ref(),
                "verify",
                "resumed handoff continuation on speculating group must NEVER emit a solo \
                 `forward` prefill batch; got {} ({:?}) for {:?}",
                batch.function,
                batch.shape.mode,
                batch.requests
            );
            assert_eq!(batch.shape.mode, StepMode::DECODE_GREEDY);
            g0_verify = Some(batch);
            break;
        }
        if g0_verify.is_some() {
            break;
        }
    }

    assert_eq!(fix.sched.requests.homes.get(&RequestId(2)), Some(&0));
    let batch = g0_verify.expect("Request 2 must join group 0's verify batch");
    batch.check().expect("mixed verify batch must pass check()");
    assert!(
        batch.requests.contains(&RequestId(1)) && batch.requests.contains(&RequestId(2)),
        "Request 1 (4-token verify) and Request 2 (1-token resumed handoff) must co-schedule in \
         one verify batch, got {:?}",
        batch.requests
    );

    let r1_idx = batch
        .requests
        .iter()
        .position(|&id| id == RequestId(1))
        .unwrap();
    let r2_idx = batch
        .requests
        .iter()
        .position(|&id| id == RequestId(2))
        .unwrap();
    let span_of = |row: usize| -> usize {
        let offsets = &batch.columns.rows.query_offsets;
        (offsets[row + 1] - offsets[row]) as usize
    };
    assert_eq!(
        span_of(r1_idx),
        4,
        "running decode row verifies 1 + 3 drafts"
    );
    assert_eq!(
        span_of(r2_idx),
        1,
        "resumed handoff row runs 1 token (`last_token`) inside the shared verify batch"
    );
    let r2_tok_idx = batch.columns.rows.query_offsets[r2_idx] as usize;
    assert_eq!(batch.columns.input_ids[r2_tok_idx], 900);
    assert_eq!(batch.columns.rows.positions[r2_tok_idx], 32);
    assert_eq!(batch.columns.rows.cache_positions[r2_tok_idx], 32);
    assert!(
        batch
            .new_slots
            .iter()
            .any(|ns| ns.slot == batch.columns.rows.calls[r2_idx].slot),
        "resumed handoff row must initialize its NewSlot on destination"
    );

    // Verify runner bucket matching accepts the mixed `[4, 1]` verify batch under a stride-4 bucket.
    let longest = batch
        .columns
        .rows
        .query_offsets
        .windows(2)
        .map(|span| u32::try_from(span[1] - span[0]).unwrap_or(0))
        .max()
        .unwrap_or(1);
    let eff = Shape::step(
        batch.shape.function.clone(),
        batch.shape.mode,
        batch.columns.calls() as u32,
        batch.columns.calls() as u32 * longest,
    );
    assert_eq!(eff.function.as_ref(), "verify");
    assert_eq!(eff.mode, StepMode::DECODE_GREEDY);
    assert_eq!(eff.rows, 2);
    assert_eq!(eff.tokens, 8);
    let bucket = crate::runner::buckets::Bucket::step("verify", StepMode::DECODE_GREEDY, 8, 32);
    assert!(
        bucket.holds(&eff),
        "stride-4 verify bucket must hold mixed [4, 1] verify batch"
    );

    // 3. Complete the mixed verify batch: Request 1 commits 3 tokens, Request 2 commits 1 token
    //    (and its drafter installs 3 proposals for Step 2). Confirm Step 2 promotes Request 2 to
    //    full `span = 4` (`1 + 3` drafts) inside `"verify"`!
    let mut calls = vec![
        CallOutput {
            status: CallStatus::Ok,
            tokens: Vec::new(),
            token_logprobs: Vec::new(),
            prompt_logprobs: Vec::new(),
            committed: 0,
            error_message: None,
            error_code: None,
            media_output: None,
        };
        2
    ];
    calls[r1_idx].tokens = vec![510, 511, 512];
    calls[r1_idx].committed = 3;
    calls[r2_idx].tokens = vec![901];
    calls[r2_idx].committed = 1;
    let verify_rows_before = fix
        .sched
        .obs
        .stats
        .worker_forward_stats
        .as_ref()
        .map_or(0, |s| s.spec_verify_rows);
    fix.sched.apply(Message::Output(
        batch,
        Ok(BatchOutput {
            calls,
            timing: TimingCounters::default(),
            forward_stats: None,
        }),
    ));
    let verify_rows_after = fix
        .sched
        .obs
        .stats
        .worker_forward_stats
        .as_ref()
        .map_or(0, |s| s.spec_verify_rows);
    assert_eq!(
        verify_rows_after - verify_rows_before,
        1,
        "count=1 resumed handoff row must not be counted as a 3-draft rejection in spec_verify_rows"
    );

    let mut step2_batch: Option<ScheduleOutput> = None;
    for _ in 0..8 {
        fix.sched.step();
        answer_pool(&mut fix);
        for next in fix.take_batches() {
            if next.group == GroupId(0) && next.requests.contains(&RequestId(2)) {
                step2_batch = Some(next);
                break;
            }
        }
        if step2_batch.is_some() {
            break;
        }
    }
    let step2 = step2_batch.expect("Request 2 must advance to Step 2 verify");
    assert_eq!(step2.function.as_ref(), "verify");
    let r2_step2 = step2
        .requests
        .iter()
        .position(|&id| id == RequestId(2))
        .unwrap();
    let r2_step2_span = (step2.columns.rows.query_offsets[r2_step2 + 1]
        - step2.columns.rows.query_offsets[r2_step2]) as usize;
    assert_eq!(
        r2_step2_span, 4,
        "on Step 2 after its first verify step proposed drafts, Request 2 must run full 1+3 verify"
    );
}

/// Partial-prefix continuation (`computed + 1 < prompt`) and fresh prompts (`generated == []`) on
/// a speculating group MUST still use the ingest function (`"forward"`), never `"verify"`.
#[test]
fn partial_prefix_continuation_on_speculating_group_still_uses_ingest() {
    let mut fix = TwoGroupFixture::new_speculating(3);
    let root = fix.sched.lend_root_for_test(0);

    // Partial lend: prompt=32, generated=[900], lent=16 -> `computed=16, prompt=33` (17 uncomputed).
    fix.sched.apply(Message::AddRequest(
        Request::Generation(Box::new(GenerationRequest {
            request_id: RequestId(1),
            prompt_token_ids: (100..132).collect(),
            multimodal_inputs: Default::default(),
            sampling: SamplingParams::default(),
            max_und_tokens: 16,
            priority: 0,
            cache: CachePolicy::default(),
            generated_token_ids: vec![900],
            adapter: 0,
            transfer: false,
            lend: Some(proto::request::Lend {
                endpoint: Some("10.0.0.2:9000".to_owned()),
                session: 99,
                owner: 701,
                tokens: 16,
                root: Some(root),
            }),
            extras: Default::default(),
            trace: 0,
        })),
        std::num::NonZeroU32::new(64).expect("nonzero window"),
        Vec::new(),
    ));

    let mut seen = None;
    for _ in 0..8 {
        fix.sched.step();
        for (pid, req) in fix.drain_pool_requests() {
            match req {
                PoolRequest::Attach { group, .. } => {
                    let g = group.0 as usize;
                    let slot = fix.next_slot[g];
                    fix.next_slot[g] += 1;
                    fix.push_completion(pid, Completion::Attached { slot });
                }
                PoolRequest::Import { .. } => {
                    fix.push_completion(pid, Completion::Imported { pages: Vec::new() });
                }
                PoolRequest::Grow { items, .. } => {
                    for (o, reaches) in items {
                        let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                        fix.push_completion(
                            pid,
                            Completion::Place {
                                owner: o,
                                blocks: Vec::new(),
                                through,
                            },
                        );
                    }
                }
                _ => {}
            }
        }
        if let Some(batch) = fix.take_batches().into_iter().next() {
            seen = Some(batch);
            break;
        }
    }
    let batch = seen.expect("partial-prefix continuation must emit an ingest batch");
    assert_eq!(batch.function.as_ref(), "forward");
    assert_eq!(batch.shape.mode, StepMode::PREFILL_GREEDY);
    assert_eq!(batch.columns.tokens(), 17);
}

/// Regression for `#1663`: when a P/D handoff's `Request::Lend` completes (`complete_lent_handoff`
/// emits `Event::Migratable { lend: Some(owner) }`, forgets the request from `self.requests`, and
/// leaves `owner` in `handoff.standing` under `lease == None`), a late `Message::Cancel(id)` MUST
/// detach `owner` via `Request::Detach` (deduplicated against repeat cancels), emit
/// `Output::LendEnded(id)` once detached, and unblock a subsequent shrinking drain (`shrink = true`)
/// so the idle epoch never hangs in `Draining` waiting on an orphaned lend.
#[test]
fn cancel_after_migratable_detaches_standing_lend_and_unblocks_shrinking_drain() {
    let mut fix = TwoGroupFixture::new(None);
    fix.sched.apply(Message::AddRequest(
        Request::Generation(Box::new(GenerationRequest {
            request_id: RequestId(1),
            prompt_token_ids: (10..26).collect(),
            multimodal_inputs: Default::default(),
            sampling: SamplingParams::default(),
            max_und_tokens: 16,
            priority: 0,
            cache: CachePolicy::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: true,
            lend: None,
            extras: Default::default(),
            trace: 0,
        })),
        std::num::NonZeroU32::new(64).expect("nonzero window"),
        Vec::new(),
    ));
    fix.sched.step();

    let mut lent_owner = None;
    let mut lend_pid = None;
    for _ in 0..16 {
        fix.sched.step();
        let reqs = fix.drain_pool_requests();
        for (pid, preq) in reqs {
            match preq {
                PoolRequest::Attach { group, .. } => {
                    let g = group.0 as usize;
                    let slot = fix.next_slot[g];
                    fix.next_slot[g] += 1;
                    fix.push_completion(pid, Completion::Attached { slot });
                }
                PoolRequest::Grow { items, .. } => {
                    for (owner, reaches) in items {
                        let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                        fix.push_completion(
                            pid,
                            Completion::Place {
                                owner,
                                blocks: Vec::new(),
                                through,
                            },
                        );
                    }
                }
                PoolRequest::Commit { .. } => {
                    fix.push_completion(pid, Completion::Committed);
                }
                PoolRequest::Lend { owner, .. } => {
                    lent_owner = Some(owner);
                    lend_pid = Some(pid);
                }
                _ => {}
            }
        }
        for batch in fix.take_batches() {
            let calls = batch
                .requests
                .iter()
                .enumerate()
                .map(|(i, _)| {
                    let span = batch
                        .columns
                        .rows
                        .query_offsets
                        .get(i + 1)
                        .zip(batch.columns.rows.query_offsets.get(i))
                        .map_or(1, |(&end, &start)| (end - start).max(1) as u32);
                    CallOutput {
                        status: CallStatus::Ok,
                        error_code: None,
                        error_message: None,
                        tokens: vec![99],
                        committed: span,
                        token_logprobs: Vec::new(),
                        prompt_logprobs: Vec::new(),
                        media_output: None,
                    }
                })
                .collect();
            fix.sched.apply(Message::Output(
                batch,
                Ok(BatchOutput {
                    calls,
                    timing: TimingCounters::default(),
                    forward_stats: None,
                }),
            ));
        }
        if lend_pid.is_some() {
            break;
        }
    }
    let owner = lent_owner.expect("handoff request must submit Request::Lend");
    let pid = lend_pid.unwrap();

    // Complete `Request::Lend`: request 1 emits `Event::Migratable`, leaves `self.requests`, and
    // enters `handoff.standing` with `drain = false`.
    fix.push_completion(pid, Completion::Done);
    fix.sched.step();
    assert!(
        fix.sched.requests.is_empty(),
        "request 1 must be forgotten once Event::Migratable is emitted"
    );
    assert!(
        fix.sched.handoff.standing.contains_key(&owner),
        "lent owner must stand in handoff.standing"
    );
    while fix.out_rx.try_recv().is_ok() {}
    let _ = fix.drain_pool_requests();

    // Late `Message::Cancel(1)` arrives after `Event::Migratable` (and a second duplicate cancel
    // must not emit a duplicate `Request::Detach`).
    fix.sched
        .apply(Message::Cancel(RequestId(1), FinishReason::Cancelled));
    fix.sched
        .apply(Message::Cancel(RequestId(1), FinishReason::Cancelled));
    fix.sched.step();

    let detaches: Vec<_> = fix
        .drain_pool_requests()
        .into_iter()
        .filter(|(_, preq)| matches!(preq, PoolRequest::Detach { owner: o, .. } if *o == owner))
        .collect();
    assert_eq!(
        detaches.len(),
        1,
        "late Cancel after Migratable must submit exactly one Request::Detach for the standing lend"
    );
    let detach_pid = detaches[0].0;

    // Start a shrinking drain while `Detach` is still in flight; once `Detach` completes and the
    // pool shrinks to 0, `Output::LendEnded(1)` is emitted and the drain completes cleanly.
    let (drain_tx, drain_rx) = crossbeam_channel::bounded(1);
    fix.sched.apply(Message::Drain(
        proto::request::MigrationCause::Drain,
        None,
        true,
        true,
        drain_tx,
    ));
    fix.sched.step();

    fix.push_completion(detach_pid, Completion::Done);
    fix.sched.step();

    let mut saw_lend_ended = false;
    while let Ok(out) = fix.out_rx.try_recv() {
        if matches!(out, Output::LendEnded(RequestId(1))) {
            saw_lend_ended = true;
        }
    }
    assert!(
        saw_lend_ended,
        "detaching the cancelled standing lend must emit Output::LendEnded(1)"
    );
    assert!(
        fix.sched.handoff.standing.is_empty(),
        "handoff.standing must be empty after Detach completes"
    );

    // Answer the shrinking drain's `SetTarget(_, 0)` with `Resized { bytes: 0 }` and verify drain
    // completes.
    for _ in 0..8 {
        for (pid, preq) in fix.drain_pool_requests() {
            match preq {
                PoolRequest::SetTarget { .. } => {
                    fix.push_completion(pid, Completion::Resized { bytes: 0 });
                }
                PoolRequest::Evict { .. } => {
                    fix.push_completion(pid, Completion::Done);
                }
                _ => {}
            }
        }
        fix.sched.step();
        if drain_rx.try_recv().is_ok() {
            return;
        }
    }
    panic!("shrinking drain must complete once the orphaned standing lend is detached");
}
