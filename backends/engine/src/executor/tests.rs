//! A scheduler's executor over workers with no device: a worker group of one or two ranks, each
//! a worker over a runner that holds no model. The tests read what reaches the
//! scheduler's channel.

use std::borrow::Cow;
use std::sync::Arc;

use crate::batch::{BatchId, BatchOutput, CallOutput, CallStatus, Columns, ScheduleOutput, Shape};
use crate::executor::Route;
use crate::runner::buckets::Bucket;
use crate::runner::graphs::Graphs;
use crate::runner::{Forward, Runner};
use crate::storage::pool::{BlockCopy, PageTable};
use crate::worker::Watermark;
use crate::worker::completion::Status;
use crossbeam_channel::Receiver;
use proto::request::RequestId;
use storage::Key;
use storage::runtime::{self, Completion, GroupId, Medium, OwnerId, Request};
use tensor::Tensor;

use super::WorkerExecutor;
use crate::executor::Executor as _;
use crate::scheduler::Message;
use platform::Background;
use testkit::LONG;

pub(crate) const GROUP: GroupId = GroupId(3);

/// The regions every rank maps: the KV units on the device and the host pool of their copies.
const DEVICE: u8 = 0;
const HOST: u8 = 1;

/// The page of `units` units of 64 bytes from unit `first` of `region`.
fn page((region, first, units): (u8, u32, u32)) -> runtime::Page {
    runtime::Page {
        arena: u32::from(region),
        offset: u64::from(first) * 64,
        bytes: u64::from(units) * 64,
    }
}

/// The batch the runners fail.
const FAILING: u64 = 13;

/// The batch whose work runs on beyond its runner's `start`, as a device step a worker issues and
/// does not wait for: it ends once its test calls the waker recorded in the runner's per-test
/// `held` vector.
const RUNNING: u64 = 17;

/// Shared per-test container for wakers held by a stub runner.
type HeldWakers = Arc<std::sync::Mutex<Vec<crate::error::Waker>>>;

/// A decode runner that holds no device and no model: every call of a batch samples the batch's
/// number, and a copy is issued with the batch.
struct Stub {
    functions: Vec<String>,
    graphs: Graphs,
    /// Optional `(batch_id, wakers)` hook for tests that park a specific in-flight batch without
    /// relying on process-global static state.
    hold: Option<(u64, HeldWakers)>,
    /// Optional synthetic host-tier copy time recorded inside a deferred copy closure on the
    /// copy lander thread (`worker-{rank}-copies`), paired with a counter of off-thread runs.
    deferred_copy: Option<(f64, Arc<std::sync::atomic::AtomicUsize>)>,
}

impl Forward for Stub {
    fn buckets(&self) -> Vec<Bucket> {
        Vec::new()
    }

    fn forward(&self, _: &Bucket) -> crate::worker::Result<Vec<Tensor>> {
        Err(crate::worker::Error::Unsupported(
            "the runner holds no model".to_owned(),
        ))
    }

    fn idle_inputs(&self, _: &Bucket, _: &mut [u8]) -> crate::worker::Result<()> {
        Ok(())
    }

    fn graphs(&self) -> &Graphs {
        &self.graphs
    }

    fn packages(&self) -> std::sync::Arc<dyn ops::Packages> {
        crate::runner::graphs::tests::packages()
    }
}

impl Runner for Stub {
    fn functions(&self) -> &[String] {
        &self.functions
    }

    fn capturer(&self, graphs: Graphs) -> crate::worker::Result<Box<dyn Forward>> {
        Ok(Box::new(crate::runner::HostForward::new(
            graphs,
            crate::runner::graphs::tests::packages(),
        )))
    }

    fn prepare_inputs(
        &mut self,
        batch: &ScheduleOutput,
        _: &PageTable,
    ) -> crate::worker::Result<Bucket> {
        Ok(Bucket::decode(
            batch.shape.rows,
            batch.shape.mode.is_greedy(),
        ))
    }

    /// The configured held batch's work runs on until its test ends it; every other batch's runs
    /// in `execute`.
    fn start(
        &mut self,
        batch: &Arc<ScheduleOutput>,
        _: &PageTable,
        resume: crate::error::Waker,
    ) -> crate::worker::Result<bool> {
        if let Some((held_id, wakers)) = &self.hold
            && batch.id.0 == *held_id
        {
            wakers.lock().unwrap().push(resume);
            return Ok(true);
        }
        Ok(false)
    }

    fn execute(
        &mut self,
        batch: &ScheduleOutput,
        _: &PageTable,
    ) -> crate::worker::Result<platform::Event<platform::Completed, BatchOutput>> {
        if batch.id.0 == FAILING {
            return Err(crate::worker::Error::Invalid(
                "the runner fails this batch".to_owned(),
            ));
        }

        // The runner holds no device and issues nothing: its work ends as it is made.
        let output = BatchOutput {
            calls: batch.requests.iter().map(|_| sampled(batch.id.0)).collect(),
            ..BatchOutput::default()
        };
        Ok(platform::Event::pending(output, Vec::new(), Vec::new()).wait()?)
    }

    fn copy(&mut self, _: &[BlockCopy]) -> crate::runner::CopyWork {
        let pending = platform::Event::pending(Ok(()), Vec::new(), Vec::new());
        let Some((ms, ran_on_lander)) = &self.deferred_copy else {
            return crate::runner::CopyWork::immediate(pending);
        };
        let ms = *ms;
        let ran_on_lander = Arc::clone(ran_on_lander);
        crate::runner::CopyWork {
            pending,
            deferred: vec![Box::new(move |timing, _timed| {
                let name = std::thread::current().name().unwrap_or("").to_owned();
                assert!(
                    name.ends_with("-copies"),
                    "deferred host copy must execute on worker-{{rank}}-copies, ran on {name:?}"
                );
                ran_on_lander.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                timing.add_ms(ms);
                Ok(platform::Event::empty())
            })],
        }
    }

    /// The test's runner holds the device and host regions every copy of these tests names.
    fn maps(&mut self, region: u8) -> bool {
        [DEVICE, HOST].contains(&region)
    }
}

/// A call's output that sampled `token`.
fn sampled(token: u64) -> CallOutput {
    CallOutput {
        status: CallStatus::Ok,
        error_code: None,
        error_message: None,
        tokens: vec![token as u32],
        committed: 1,
        token_logprobs: Vec::new(),
        prompt_logprobs: Vec::new(),
        media_output: None,
    }
}

/// A node's `ranks` ranks of `GROUP` serving generation 1, each a worker over one [`Stub`], and
/// the route over them.
pub(crate) fn node(
    background: &Background,
    ranks: usize,
) -> (Arc<Route>, Vec<Arc<crate::worker::Worker>>) {
    node_with_hold(background, ranks, None)
}

/// As [`node`], injecting a per-test `hold` hook into every stub runner.
fn node_with_hold(
    background: &Background,
    ranks: usize,
    hold: Option<(u64, HeldWakers)>,
) -> (Arc<Route>, Vec<Arc<crate::worker::Worker>>) {
    node_with_options(background, ranks, hold, None)
}

/// As [`node`], configuring optional held-batch and deferred-copy hooks on every stub runner.
fn node_with_options(
    background: &Background,
    ranks: usize,
    hold: Option<(u64, HeldWakers)>,
    deferred_copy: Option<(f64, Arc<std::sync::atomic::AtomicUsize>)>,
) -> (Arc<Route>, Vec<Arc<crate::worker::Worker>>) {
    let kernels = Arc::new(crate::modules::kernels::meta_generation(1));
    let watermark = Watermark::new(GROUP, ranks, Vec::new());

    let workers: Vec<Arc<crate::worker::Worker>> = (0..ranks)
        .map(|rank| {
            let runner = Stub {
                functions: vec!["decode".to_owned()],
                graphs: Graphs::meta(Arc::clone(&kernels), 0),
                hold: hold.as_ref().map(|(id, w)| (*id, Arc::clone(w))),
                deferred_copy: deferred_copy
                    .as_ref()
                    .map(|(ms, count)| (*ms, Arc::clone(count))),
            };
            let worker = crate::worker::Worker::spawn(
                background,
                None,
                vec![Box::new(runner)],
                Arc::clone(&kernels),
                // One unit of each region is 64 bytes: the tests move no bytes.
                PageTable::new(GROUP, &[(DEVICE, 64), (HOST, 64)], &[0; 2]),
                Arc::clone(&watermark),
                rank,
                crate::worker::WorkerTelemetry::default(),
            );
            Arc::new(worker.unwrap())
        })
        .collect();

    let route = Route::new(vec![watermark], workers.clone(), Vec::new()).unwrap();
    (Arc::new(route), workers)
}

/// The executor of a scheduler of `GROUP` over `route`, and the scheduler's channel.
fn groups(route: &Arc<Route>) -> (WorkerExecutor, Receiver<Message>) {
    let (inbox, messages) = crossbeam_channel::unbounded();
    let groups = WorkerExecutor::new(Arc::clone(route), &[GROUP], inbox).unwrap();
    (groups, messages)
}

/// The executor of a scheduler of `GROUP` over `ranks` new ranks, and the scheduler's channel.
fn served(background: &Background, ranks: usize) -> (WorkerExecutor, Receiver<Message>) {
    let (route, _) = node(background, ranks);
    groups(&route)
}

/// Everything the scheduler is ever sent: the executor is dropped, so its waiters have sent all
/// they will.
fn sent(groups: WorkerExecutor, messages: &Receiver<Message>) -> Vec<Message> {
    drop(groups);
    messages.try_iter().collect()
}

/// ScheduleOutput `id` of `GROUP`: a greedy decode of `rows` requests.
pub(crate) fn decode(id: u64, rows: u32) -> ScheduleOutput {
    ScheduleOutput {
        id: BatchId(id),
        group: GROUP,
        function: Cow::Borrowed("decode"),
        kernels: 1,
        schedule: 1,
        revision: 0,
        copy_budget: 0,
        shape: Shape::decode(rows, true),
        requests: (0..u64::from(rows))
            .map(|row| RequestId(100 * id + row))
            .collect(),
        columns: Columns::default(),
        media: Vec::new(),
        new_slots: Vec::new(),
    }
}

/// Decode batch `id` of one row whose call runs on `slot`: the batch reads the tables behind
/// the last table job that gave entries under the slot.
pub(crate) fn decode_on(id: u64, slot: u32) -> ScheduleOutput {
    let mut batch = decode(id, 1);
    batch.columns.rows.calls.push(crate::batch::Row {
        slot,
        function: Cow::Borrowed("decode"),
        cache_group: 0,
        rows: 0..1,
    });
    batch
}

/// Host batch `id` of `function` on `group`: one row of one request, which names no rank and reads
/// one result and writes another.
pub(crate) fn host_batch(
    id: u64,
    group: GroupId,
    function: &'static str,
    dealt: bool,
) -> ScheduleOutput {
    let row = crate::batch::MediaRow {
        request: RequestId(9),
        slot: 1,
        conditioning: Vec::new(),
        media: Vec::new(),
        step: 0,
        steps: 1,
        seed: 0,
        width: 16,
        height: 16,
        frames: 17,
        rounds: 0,
        unit: 0,
        rank: None,
        results: vec![0, 1],
        reads: 1,
        record: None,
        call: 0,
        calls: 0,
    };
    ScheduleOutput {
        id: BatchId(id),
        group,
        function: Cow::Borrowed(function),
        kernels: 1,
        schedule: 1,
        revision: 0,
        copy_budget: 0,
        shape: Shape::host(function, 1, dealt),
        requests: vec![row.request],
        columns: Columns::default(),
        media: vec![row],
        new_slots: Vec::new(),
    }
}

#[test]
fn every_batch_s_output_reaches_the_scheduler_once_as_output() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (groups, messages) = served(background, 2);

        let mut stray = decode(4, 1);
        stray.group = GroupId(9);
        let mut unserved = decode(2, 1);
        unserved.function = Cow::Borrowed("prefill");

        groups.submit(decode(1, 2));
        groups.submit(unserved);
        groups.submit(decode(FAILING, 1));
        groups.submit(stray);

        let sent = sent(groups, &messages);
        let [
            Message::Output(served, Ok(output)),
            Message::Output(refused, Err(refusal)),
            Message::Output(failed, Err(failure)),
            Message::Output(other, Err(foreign)),
        ] = sent.as_slice()
        else {
            panic!("one output per batch, and nothing else: {sent:?}");
        };

        // Both ranks of the group ran batch 1; the scheduler is given its output once, one call per
        // request.
        assert_eq!(served.id, BatchId(1));
        let tokens: Vec<&[u32]> = output.calls.iter().map(|call| &call.tokens[..]).collect();
        assert_eq!(tokens, [[1], [1]]);

        // A batch no rank serves, one the runners fail, and one of a group that is not the
        // scheduler's arrive as their errors.
        assert_eq!(refused.id, BatchId(2));
        assert!(refusal.to_string().contains("prefill"), "{refusal}");
        assert_eq!(failed.id, BatchId(FAILING));
        assert!(
            failure.to_string().contains("the runner fails this batch"),
            "{failure}"
        );
        assert_eq!(other.id, BatchId(4));
        assert!(
            foreign.to_string().contains("not one of this scheduler's"),
            "{foreign}"
        );
    })
}

#[test]
fn a_stamped_request_returns_as_submit_with_the_last_batch_its_group_launched() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (groups, messages) = served(background, 2);
        let release = |after| Request::Release {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            count: 1,
            after,
        };

        // Owner 1 in slot 2 with blocks at positions 0 and 1: maps send nothing.
        let attach = Request::Attach {
            owner: OwnerId(1),
            group: GROUP,
        };
        groups.map(
            GROUP,
            vec![crate::scheduler::Mapping {
                slot: 2,
                id: runtime::RequestId(1),
                request: Some(attach),
                completion: Completion::Attached { slot: 2 },
            }],
        );
        let grow = Request::Grow {
            group: GROUP,
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 2)])],
        };
        let place = Completion::Place {
            owner: OwnerId(1),
            through: 2,
            blocks: vec![
                (0, 0, vec![page((DEVICE, 7, 1))]),
                (0, 1, vec![page((DEVICE, 9, 1))]),
            ],
        };
        groups.map(
            GROUP,
            vec![crate::scheduler::Mapping {
                slot: 2,
                id: runtime::RequestId(2),
                request: Some(grow),
                completion: place,
            }],
        );

        groups.submit(decode(1, 1));
        groups.stamp(GROUP, vec![release(Vec::new())]);

        // The batch's output and the stamped release, which do not wait for each other.
        let sent = sent(groups, &messages);
        let outputs: Vec<BatchId> = sent
            .iter()
            .filter_map(|message| match message {
                Message::Output(batch, Ok(_)) => Some(batch.id),
                _ => None,
            })
            .collect();
        let stamped: Vec<&Vec<Request>> = sent
            .iter()
            .filter_map(|message| match message {
                Message::Submit(stamped) => Some(stamped),
                _ => None,
            })
            .collect();
        assert_eq!((outputs.len(), stamped.len()), (1, 1), "{sent:?}");
        assert_eq!(outputs[0], BatchId(1));

        // The group's first batch is number 1, and it was launched when the release was applied.
        assert_eq!(stamped[0], &[release(vec![(GROUP, 1)])]);
    })
}

/// A stamp returns once its group's ranks applied it, while a batch of the group passed before it
/// still runs on the device: it carries that batch's number, which the buffer pool waits for, so
/// its return waits for no output. A long prompt's next chunk, and a decode step after its
/// request's block boundary, are placed by a `Grow` that waits behind its owner's stamped `Commit`
/// (`scheduler::queue`), so a stamp held until the running batch's output idles the device.
#[test]
fn a_stamp_returns_while_a_batch_its_group_launched_before_it_still_runs() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let held: HeldWakers = Arc::default();
        let (route, _) = node_with_hold(background, 1, Some((RUNNING, Arc::clone(&held))));
        let (groups, messages) = groups(&route);
        let release = |after| Request::Release {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            count: 1,
            after,
        };

        // Owner 1 in slot 2 with a block at position 0.
        groups.map(
            GROUP,
            vec![
                crate::scheduler::Mapping {
                    slot: 2,
                    id: runtime::RequestId(1),
                    request: Some(Request::Attach {
                        owner: OwnerId(1),
                        group: GROUP,
                    }),
                    completion: Completion::Attached { slot: 2 },
                },
                crate::scheduler::Mapping {
                    slot: 2,
                    id: runtime::RequestId(2),
                    request: Some(Request::Grow {
                        group: GROUP,
                        stamp: 1,
                        items: vec![(OwnerId(1), vec![(0, 1)])],
                    }),
                    completion: Completion::Place {
                        owner: OwnerId(1),
                        through: 1,
                        blocks: vec![(0, 0, vec![page((DEVICE, 7, 1))])],
                    },
                },
            ],
        );

        // ScheduleOutput RUNNING is the group's first, and its work runs on.
        groups.submit(decode(RUNNING, 1));
        groups.stamp(GROUP, vec![release(Vec::new())]);

        let first = messages.recv_timeout(LONG);

        // The batch's work ends, whatever came first, so that the executor's waiters can end.
        for resume in held.lock().unwrap().drain(..) {
            resume();
        }
        let Ok(Message::Submit(stamped)) = &first else {
            panic!("the stamped release while the batch runs: {first:?}");
        };
        assert_eq!(stamped, &[release(vec![(GROUP, 1)])]);

        // The batch's output follows.
        let sent = sent(groups, &messages);
        let [Message::Output(batch, Ok(_))] = sent.as_slice() else {
            panic!("the running batch's output: {sent:?}");
        };
        assert_eq!(batch.id, BatchId(RUNNING));
    })
}

#[test]
fn a_copy_s_finish_arrives_apart_from_the_outputs_stamped_with_the_batch_that_started_it() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (groups, messages) = served(background, 2);

        // A store of a device block to the host, which every rank runs.
        let store = Request::Store {
            group: GROUP,
            keys: vec![Key([4; 32])],
            tier: Medium::Host,
            reservation: None,
        };
        let copy = Completion::Copy {
            group: GROUP,
            keys: vec![Key([4; 32])],
            from: vec![page((DEVICE, 7, 1))],
            to: vec![page((HOST, 3, 1))],
            encodings: None,
            parts: Vec::new(),
        };
        groups.map(
            GROUP,
            vec![crate::scheduler::Mapping {
                slot: 0,
                id: runtime::RequestId(10),
                request: Some(store),
                completion: copy,
            }],
        );
        groups.submit(decode(1, 1));
        groups.submit(decode(2, 1));

        // The batches' outputs arrive in their order; the copy's `Finish` arrives once the copy
        // ended on both ranks, in no fixed place among them.
        let sent = sent(groups, &messages);
        let outputs: Vec<BatchId> = sent
            .iter()
            .filter_map(|message| match message {
                Message::Output(batch, Ok(_)) => Some(batch.id),
                _ => None,
            })
            .collect();
        assert_eq!(outputs, [BatchId(1), BatchId(2)], "{sent:?}");
        let submitted: Vec<&Vec<Request>> = sent
            .iter()
            .filter_map(|message| match message {
                Message::Submit(requests) => Some(requests),
                _ => None,
            })
            .collect();

        // The copy started with batch 1 on both ranks, and batch 1 is the group's stamp of its
        // `Finish`.
        let finish = Request::Finish {
            copy: runtime::RequestId(10),
            ok: true,
            after: vec![(GROUP, 1)],
        };
        assert_eq!(submitted, [&vec![finish]], "{sent:?}");
        assert_eq!(sent.len(), 3, "{sent:?}");
    })
}

/// Regression test for cross-thread host-tier copy timing (`worker-{rank}-copies` ->
/// `worker-{rank}` -> `Wait::Ends` -> `Message::Observed`): a single copy-carrying batch with no
/// subsequent forward batch must still report `("copy", "busy")` microseconds once across the
/// group rather than leaving the copy stream counter at zero.
#[test]
fn deferred_host_copy_reports_copy_stream_time_on_stamp_without_follow_up_batch() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let ran_on_lander = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (route, _) = node_with_options(
            background,
            2,
            None,
            Some((1.750, Arc::clone(&ran_on_lander))),
        );
        let (groups, messages) = groups(&route);

        let store = Request::Store {
            group: GROUP,
            keys: vec![Key([9; 32])],
            tier: Medium::Host,
            reservation: None,
        };
        let copy = Completion::Copy {
            group: GROUP,
            keys: vec![Key([9; 32])],
            from: vec![page((DEVICE, 7, 1))],
            to: vec![page((HOST, 3, 1))],
            encodings: None,
            parts: Vec::new(),
        };
        groups.map(
            GROUP,
            vec![crate::scheduler::Mapping {
                slot: 0,
                id: runtime::RequestId(10),
                request: Some(store),
                completion: copy,
            }],
        );
        // Submit only a single empty copy-carrier batch and no follow-up batch.
        groups.submit(decode(1, 0));

        let sent = sent(groups, &messages);
        assert_eq!(
            ran_on_lander.load(std::sync::atomic::Ordering::Acquire),
            2,
            "both ranks must execute their deferred host copy on worker-{{rank}}-copies"
        );
        let copy_busy = proto::report::StreamTime {
            stream: "copy".to_owned(),
            state: "busy".to_owned(),
        };
        let observed_us: Vec<u64> = sent
            .iter()
            .filter_map(|message| match message {
                Message::Observed(forward) => forward.stream_us.get(&copy_busy).copied(),
                _ => None,
            })
            .collect();
        assert_eq!(
            observed_us,
            vec![1_750],
            "completed copy stamp must report single-group copy stream time without double-summing: {sent:?}"
        );
    })
}

#[test]
fn a_failed_map_reaches_the_scheduler_as_failed_in_its_place_among_the_groups_jobs() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (groups, messages) = served(background, 2);

        // An `Attached` mapped under another slot than the one it states, which the tables refuse.
        let attach = Request::Attach {
            owner: OwnerId(1),
            group: GROUP,
        };
        groups.submit(decode(1, 1));
        groups.map(
            GROUP,
            vec![crate::scheduler::Mapping {
                slot: 2,
                id: runtime::RequestId(7),
                request: Some(attach),
                completion: Completion::Attached { slot: 5 },
            }],
        );
        groups.submit(decode(2, 1));

        let sent = sent(groups, &messages);
        let [
            Message::Output(before, Ok(_)),
            Message::Failed(failure),
            Message::Output(after, _),
        ] = sent.as_slice()
        else {
            panic!("the batch before the map, the map's failure, the batch after it: {sent:?}");
        };
        assert_eq!((before.id, after.id), (BatchId(1), BatchId(2)));

        let failure = failure.to_string();
        assert!(
            failure.contains("request 7") && failure.contains("slot 5"),
            "{failure}"
        );
    })
}

/// A peer's process none of whose ranks serves a video encode round takes the round's number
/// and passes it: ranks of other processes decoded its units. Host work the scheduler node
/// passed it to run once is refused, as nothing here runs it.
#[test]
fn a_peer_passes_a_video_encode_its_ranks_do_not_serve_and_refuses_host_work_it_must_run() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (route, _) = node(background, 1);

        let encode = host_batch(1, GROUP, "video_encode", true);
        let submission = route.run(1, encode, false).unwrap();
        let Some(Status::Success((output, _))) = submission.wait_timeout(LONG) else {
            panic!("the encode was not passed");
        };
        assert!(output.calls.is_empty());
        assert_eq!(route.completed(GROUP).unwrap(), 1);

        let track = host_batch(2, GROUP, "audio_encode", false);
        assert!(route.run(2, track, false).is_err());
    })
}

/// Across a multi-node peer link (`Remote` <-> `Upstream`), a `Stamp` submitted after an
/// overlapping batch still executing on the peer's workers must return via `peer-tables` without
/// waiting for the running batch's output in `peer-responder`, matching `WorkerExecutor`'s
/// separate stamp waiter so post-commit `Grow`s never stall behind an active remote GPU step.
#[test]
fn a_remote_peer_returns_stamps_while_a_batch_still_runs() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use super::peers::{Liveness, Remote, accept, register};
        use super::upstream::Upstream;
        use service::{Endpoint, Listener};

        let held: HeldWakers = Arc::default();
        let (peer_route, _peer_workers) =
            node_with_hold(background, 1, Some((RUNNING, Arc::clone(&held))));

        let listener = Listener::bind(&Endpoint::Tcp {
            host: "127.0.0.1".into(),
            port: 0,
        })
        .expect("peer listener");
        let address = listener.endpoint().to_string();
        let peer_liveness = Liveness::new(Arc::new(|| {}));
        let head_liveness = Liveness::new(Arc::new(|| {}));

        let peer_addr = address.clone();
        let peer_route_bg = Arc::clone(&peer_route);
        let peer_handle = std::thread::spawn(move || {
            let channel = register(&peer_addr, 1, 9, LONG).expect("peer registers");
            Upstream::serve_jobs(channel, peer_route_bg, peer_liveness).expect("peer serves")
        });
        let (_, channel) = accept(&listener, 1, 9, LONG)
            .expect("accept peer")
            .pop()
            .expect("one peer");
        let upstream = peer_handle.join().expect("peer thread");
        let remote = Remote::spawn(1, channel, head_liveness).expect("remote link");

        let watermark = Watermark::new(GROUP, 1, Vec::new());
        let head_route = Arc::new(
            Route::new(
                vec![watermark],
                Vec::new(),
                vec![(vec![GROUP], Arc::clone(&remote))],
            )
            .expect("head route"),
        );
        let (inbox, messages) = crossbeam_channel::unbounded();
        let groups = WorkerExecutor::new(head_route, &[GROUP], inbox).expect("executor");

        let release = |after| Request::Release {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            count: 1,
            after,
        };
        groups.map(
            GROUP,
            vec![
                crate::scheduler::Mapping {
                    slot: 2,
                    id: runtime::RequestId(1),
                    request: Some(Request::Attach {
                        owner: OwnerId(1),
                        group: GROUP,
                    }),
                    completion: Completion::Attached { slot: 2 },
                },
                crate::scheduler::Mapping {
                    slot: 2,
                    id: runtime::RequestId(2),
                    request: Some(Request::Grow {
                        group: GROUP,
                        stamp: 1,
                        items: vec![(OwnerId(1), vec![(0, 1)])],
                    }),
                    completion: Completion::Place {
                        owner: OwnerId(1),
                        through: 1,
                        blocks: vec![(0, 0, vec![page((DEVICE, 7, 1))])],
                    },
                },
            ],
        );

        // Launch an overlapping batch that parks on the peer, then immediately submit a `Stamp`.
        groups.submit(decode(RUNNING, 1));
        groups.stamp(GROUP, vec![release(Vec::new())]);

        let first = messages.recv_timeout(LONG);

        // Release the held batch on the peer before asserting so threads always clean up cleanly.
        for resume in held.lock().unwrap().drain(..) {
            resume();
        }
        let Ok(Message::Submit(stamped)) = &first else {
            panic!("expected peer stamp to return while remote batch is in flight: {first:?}");
        };
        assert_eq!(stamped, &[release(vec![(GROUP, 1)])]);

        let sent = sent(groups, &messages);
        let [Message::Output(batch, Ok(_))] = sent.as_slice() else {
            panic!("expected running remote batch output after stamp: {sent:?}");
        };
        assert_eq!(batch.id, BatchId(RUNNING));

        remote.close();
        upstream.close();
    })
}

/// Test runner simulating a collective GPU rank across hosts: counts collective `execute`
/// entries, `prepare_batch` / `abort_prepared` calls, and optionally injects a single
/// pre-collective `write_tables` failure, a single `prepare_batch` failure, or a synchronization
/// hook inside `prepare_batch`.
struct PrepareProbeRunner {
    functions: Vec<String>,
    graphs: Graphs,
    collective_entries: Arc<std::sync::atomic::AtomicUsize>,
    aborted_count: Arc<std::sync::atomic::AtomicUsize>,
    fail_tables_once: Arc<std::sync::atomic::AtomicBool>,
    fail_prepare_once: Arc<std::sync::atomic::AtomicBool>,
    fail_prepare_fatal_once: Arc<std::sync::atomic::AtomicBool>,
    on_prepared_hook: Option<Arc<dyn Fn() + Send + Sync>>,
    on_abort_hook: Option<Arc<dyn Fn() + Send + Sync>>,
}

impl Forward for PrepareProbeRunner {
    fn buckets(&self) -> Vec<Bucket> {
        Vec::new()
    }

    fn forward(&self, _: &Bucket) -> crate::worker::Result<Vec<Tensor>> {
        Err(crate::worker::Error::Unsupported(
            "probe runner holds no model".to_owned(),
        ))
    }

    fn idle_inputs(&self, _: &Bucket, _: &mut [u8]) -> crate::worker::Result<()> {
        Ok(())
    }

    fn graphs(&self) -> &Graphs {
        &self.graphs
    }

    fn packages(&self) -> std::sync::Arc<dyn ops::Packages> {
        crate::runner::graphs::tests::packages()
    }
}

impl Runner for PrepareProbeRunner {
    fn functions(&self) -> &[String] {
        &self.functions
    }

    fn capturer(&self, graphs: Graphs) -> crate::worker::Result<Box<dyn Forward>> {
        Ok(Box::new(crate::runner::HostForward::new(
            graphs,
            crate::runner::graphs::tests::packages(),
        )))
    }

    fn prepare_inputs(
        &mut self,
        batch: &ScheduleOutput,
        _: &PageTable,
    ) -> crate::worker::Result<Bucket> {
        Ok(Bucket::decode(
            batch.shape.rows,
            batch.shape.mode.is_greedy(),
        ))
    }

    fn prepare_batch(
        &mut self,
        _batch: &ScheduleOutput,
        _tables: &PageTable,
    ) -> crate::worker::Result<()> {
        if let Some(hook) = &self.on_prepared_hook {
            hook();
        }
        if self
            .fail_prepare_fatal_once
            .swap(false, std::sync::atomic::Ordering::AcqRel)
        {
            return Err(crate::worker::Error::Invariant(
                "injected fatal prepare_batch invariant violation".to_owned(),
            ));
        }
        if self
            .fail_prepare_once
            .swap(false, std::sync::atomic::Ordering::AcqRel)
        {
            return Err(crate::worker::Error::Invalid(
                "injected runner prepare_batch input/quota failure".to_owned(),
            ));
        }
        Ok(())
    }

    fn abort_prepared(&mut self, _batch: BatchId) {
        self.aborted_count
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        if let Some(hook) = &self.on_abort_hook {
            hook();
        }
    }

    fn write_tables(
        &mut self,
        tables: &PageTable,
    ) -> crate::worker::Result<platform::Event<platform::Pending>> {
        if tables.has_pending()
            && self
                .fail_tables_once
                .swap(false, std::sync::atomic::Ordering::AcqRel)
        {
            return Err(crate::worker::Error::Invalid(
                "injected pre-collective page-table write failure".to_owned(),
            ));
        }
        Ok(platform::Event::empty())
    }

    fn execute(
        &mut self,
        batch: &ScheduleOutput,
        _: &PageTable,
    ) -> crate::worker::Result<platform::Event<platform::Completed, BatchOutput>> {
        self.collective_entries
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        let output = BatchOutput {
            calls: batch.requests.iter().map(|_| sampled(batch.id.0)).collect(),
            ..BatchOutput::default()
        };
        Ok(platform::Event::pending(output, Vec::new(), Vec::new()).wait()?)
    }

    fn copy(&mut self, _: &[BlockCopy]) -> crate::runner::CopyWork {
        crate::runner::CopyWork::immediate(platform::Event::pending(Ok(()), Vec::new(), Vec::new()))
    }

    fn maps(&mut self, region: u8) -> bool {
        [DEVICE, HOST].contains(&region)
    }
}

#[derive(Default)]
struct ProbeCounters {
    collective_entries: Arc<std::sync::atomic::AtomicUsize>,
    aborted_count: Arc<std::sync::atomic::AtomicUsize>,
    fail_tables_once: Arc<std::sync::atomic::AtomicBool>,
    fail_prepare_once: Arc<std::sync::atomic::AtomicBool>,
    fail_prepare_fatal_once: Arc<std::sync::atomic::AtomicBool>,
    on_prepared_hook: Option<Arc<dyn Fn() + Send + Sync>>,
    on_abort_hook: Option<Arc<dyn Fn() + Send + Sync>>,
}

fn spawn_probe_worker_with_global_rank(
    background: &Background,
    watermark: Arc<Watermark>,
    rank: usize,
    global_rank: u32,
    counters: &ProbeCounters,
) -> Arc<crate::worker::Worker> {
    let kernels = Arc::new(crate::modules::kernels::meta_generation(1));
    let runner = PrepareProbeRunner {
        functions: vec!["decode".to_owned()],
        graphs: Graphs::meta(Arc::clone(&kernels), 0),
        collective_entries: Arc::clone(&counters.collective_entries),
        aborted_count: Arc::clone(&counters.aborted_count),
        fail_tables_once: Arc::clone(&counters.fail_tables_once),
        fail_prepare_once: Arc::clone(&counters.fail_prepare_once),
        fail_prepare_fatal_once: Arc::clone(&counters.fail_prepare_fatal_once),
        on_prepared_hook: counters.on_prepared_hook.clone(),
        on_abort_hook: counters.on_abort_hook.clone(),
    };
    Arc::new(
        crate::worker::Worker::spawn(
            background,
            None,
            vec![Box::new(runner)],
            Arc::clone(&kernels),
            PageTable::new(GROUP, &[(DEVICE, 64), (HOST, 64)], &[0; 2]),
            watermark,
            rank,
            crate::worker::WorkerTelemetry::default(),
        )
        .expect("probe worker")
        .with_global_rank(global_rank),
    )
}

fn spawn_probe_worker_with(
    background: &Background,
    watermark: Arc<Watermark>,
    rank: usize,
    counters: &ProbeCounters,
) -> Arc<crate::worker::Worker> {
    spawn_probe_worker_with_global_rank(
        background,
        watermark,
        rank,
        u32::try_from(rank).unwrap_or(u32::MAX),
        counters,
    )
}

fn spawn_probe_worker(
    background: &Background,
    watermark: Arc<Watermark>,
    rank: usize,
    collective_entries: Arc<std::sync::atomic::AtomicUsize>,
    fail_tables_once: Arc<std::sync::atomic::AtomicBool>,
) -> Arc<crate::worker::Worker> {
    let counters = ProbeCounters {
        collective_entries,
        fail_tables_once,
        ..ProbeCounters::default()
    };
    spawn_probe_worker_with(background, watermark, rank, &counters)
}

fn map_pending_block(groups: &WorkerExecutor) {
    groups.map(
        GROUP,
        vec![crate::scheduler::Mapping {
            slot: 1,
            id: runtime::RequestId(1),
            request: Some(Request::Attach {
                owner: OwnerId(1),
                group: GROUP,
            }),
            completion: Completion::Attached { slot: 1 },
        }],
    );
    groups.map(
        GROUP,
        vec![crate::scheduler::Mapping {
            slot: 1,
            id: runtime::RequestId(2),
            request: Some(Request::Grow {
                group: GROUP,
                stamp: 1,
                items: vec![(OwnerId(1), vec![(0, 1)])],
            }),
            completion: Completion::Place {
                owner: OwnerId(1),
                through: 1,
                blocks: vec![(0, 0, vec![page((DEVICE, 3, 1))])],
            },
        }],
    );
}

/// Reproduces HANDOFF.md:219-226 (local rank fails preparation while peer host is healthy):
/// without a cross-host two-phase prepare/release barrier, the remote host enters collective
/// `execute` and would hang forever in NCCL.
#[test]
fn cross_host_local_table_prepare_failure_aborts_remote_peer_before_collective() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        use super::peers::{Liveness, Remote, accept, register};
        use super::upstream::Upstream;
        use service::{Endpoint, Listener};

        let local_entries = Arc::new(AtomicUsize::new(0));
        let peer_entries = Arc::new(AtomicUsize::new(0));
        let local_fail = Arc::new(AtomicBool::new(true));
        let peer_fail = Arc::new(AtomicBool::new(false));

        let peer_wm = Watermark::new(GROUP, 1, Vec::new());
        let peer_worker = spawn_probe_worker(
            background,
            Arc::clone(&peer_wm),
            0,
            Arc::clone(&peer_entries),
            Arc::clone(&peer_fail),
        );
        let peer_route =
            Arc::new(Route::new(vec![peer_wm], vec![peer_worker], Vec::new()).expect("peer route"));

        let listener = Listener::bind(&Endpoint::Tcp {
            host: "127.0.0.1".into(),
            port: 0,
        })
        .expect("peer listener");
        let address = listener.endpoint().to_string();
        let peer_liveness = Liveness::new(Arc::new(|| {}));
        let head_liveness = Liveness::new(Arc::new(|| {}));

        let peer_addr = address.clone();
        let peer_route_bg = Arc::clone(&peer_route);
        let peer_handle = std::thread::spawn(move || {
            let channel = register(&peer_addr, 1, 11, LONG).expect("peer registers");
            Upstream::serve_jobs(channel, peer_route_bg, peer_liveness).expect("peer serves")
        });
        let (_, channel) = accept(&listener, 1, 11, LONG)
            .expect("accept peer")
            .pop()
            .expect("one peer");
        let upstream = peer_handle.join().expect("peer thread");
        let remote = Remote::spawn(1, channel, head_liveness).expect("remote link");

        let head_wm = Watermark::new(GROUP, 2, Vec::new());
        let local_worker = spawn_probe_worker(
            background,
            Arc::clone(&head_wm),
            0,
            Arc::clone(&local_entries),
            Arc::clone(&local_fail),
        );
        let head_route = Arc::new(
            Route::new(
                vec![head_wm],
                vec![local_worker],
                vec![(vec![GROUP], Arc::clone(&remote))],
            )
            .expect("head route"),
        );

        let (inbox, messages) = crossbeam_channel::unbounded();
        let groups =
            WorkerExecutor::new(Arc::clone(&head_route), &[GROUP], inbox).expect("executor");
        map_pending_block(&groups);

        // Batch 1, whose row runs on the mapped slot, fails `write_tables` on local rank 0; remote
        // peer MUST abort before entering collective `execute`.
        groups.submit(decode_on(1, 1));
        let first = messages
            .recv_timeout(LONG)
            .expect("batch 1 outcome must arrive without hanging");
        assert!(
            matches!(&first, Message::Output(batch, Err(_)) if batch.id == BatchId(1)),
            "expected batch 1 failure, got {first:?}"
        );
        assert_eq!(
            local_entries.load(Ordering::Acquire),
            0,
            "local rank must not enter collective execute after prepare failure"
        );
        assert_eq!(
            peer_entries.load(Ordering::Acquire),
            0,
            "remote peer must abort at prepare barrier and never enter collective execute"
        );

        // A subsequent healthy batch must still succeed across both hosts with aligned watermarks.
        groups.submit(decode(2, 1));
        let second = messages
            .recv_timeout(LONG)
            .expect("batch 2 outcome must arrive");
        assert!(
            matches!(&second, Message::Output(batch, Ok(_)) if batch.id == BatchId(2)),
            "expected batch 2 success, got {second:?}"
        );
        assert_eq!(local_entries.load(Ordering::Acquire), 1);
        assert_eq!(peer_entries.load(Ordering::Acquire), 1);
        assert_eq!(head_route.completed(GROUP).unwrap(), 2);

        drop(groups);
        remote.close();
        upstream.close();
    })
}

/// Symmetric case: remote peer host fails preparation while local rank is healthy; local rank
/// must abort at the cross-host prepare barrier and never enter collective `execute`.
#[test]
fn cross_host_remote_table_prepare_failure_aborts_local_rank_before_collective() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        use super::peers::{Liveness, Remote, accept, register};
        use super::upstream::Upstream;
        use service::{Endpoint, Listener};

        let local_entries = Arc::new(AtomicUsize::new(0));
        let peer_entries = Arc::new(AtomicUsize::new(0));
        let local_fail = Arc::new(AtomicBool::new(false));
        let peer_fail = Arc::new(AtomicBool::new(true));

        let peer_wm = Watermark::new(GROUP, 1, Vec::new());
        let peer_worker = spawn_probe_worker(
            background,
            Arc::clone(&peer_wm),
            0,
            Arc::clone(&peer_entries),
            Arc::clone(&peer_fail),
        );
        let peer_route =
            Arc::new(Route::new(vec![peer_wm], vec![peer_worker], Vec::new()).expect("peer route"));

        let listener = Listener::bind(&Endpoint::Tcp {
            host: "127.0.0.1".into(),
            port: 0,
        })
        .expect("peer listener");
        let address = listener.endpoint().to_string();
        let peer_liveness = Liveness::new(Arc::new(|| {}));
        let head_liveness = Liveness::new(Arc::new(|| {}));

        let peer_addr = address.clone();
        let peer_route_bg = Arc::clone(&peer_route);
        let peer_handle = std::thread::spawn(move || {
            let channel = register(&peer_addr, 1, 12, LONG).expect("peer registers");
            Upstream::serve_jobs(channel, peer_route_bg, peer_liveness).expect("peer serves")
        });
        let (_, channel) = accept(&listener, 1, 12, LONG)
            .expect("accept peer")
            .pop()
            .expect("one peer");
        let upstream = peer_handle.join().expect("peer thread");
        let remote = Remote::spawn(1, channel, head_liveness).expect("remote link");

        let head_wm = Watermark::new(GROUP, 2, Vec::new());
        let local_worker = spawn_probe_worker(
            background,
            Arc::clone(&head_wm),
            0,
            Arc::clone(&local_entries),
            Arc::clone(&local_fail),
        );
        let head_route = Arc::new(
            Route::new(
                vec![head_wm],
                vec![local_worker],
                vec![(vec![GROUP], Arc::clone(&remote))],
            )
            .expect("head route"),
        );

        let (inbox, messages) = crossbeam_channel::unbounded();
        let groups =
            WorkerExecutor::new(Arc::clone(&head_route), &[GROUP], inbox).expect("executor");
        map_pending_block(&groups);

        groups.submit(decode_on(1, 1));
        let first = messages
            .recv_timeout(LONG)
            .expect("batch 1 outcome must arrive without hanging");
        assert!(
            matches!(&first, Message::Output(batch, Err(_)) if batch.id == BatchId(1)),
            "expected batch 1 failure, got {first:?}"
        );
        assert_eq!(
            local_entries.load(Ordering::Acquire),
            0,
            "local rank must abort at prepare barrier when remote peer fails prepare"
        );
        assert_eq!(
            peer_entries.load(Ordering::Acquire),
            0,
            "remote peer must not enter collective execute after prepare failure"
        );

        groups.submit(decode(2, 1));
        let second = messages
            .recv_timeout(LONG)
            .expect("batch 2 outcome must arrive");
        assert!(
            matches!(&second, Message::Output(batch, Ok(_)) if batch.id == BatchId(2)),
            "expected batch 2 success, got {second:?}"
        );
        assert_eq!(local_entries.load(Ordering::Acquire), 1);
        assert_eq!(peer_entries.load(Ordering::Acquire), 1);
        assert_eq!(head_route.completed(GROUP).unwrap(), 2);

        drop(groups);
        remote.close();
        upstream.close();
    })
}

/// Helper connecting a peer host (`peer_workers`) to a TCP loopback `Upstream` + `Remote`.
fn connect_peer(
    rank: u32,
    epoch: u64,
    peer_wm: Arc<Watermark>,
    peer_workers: Vec<Arc<crate::worker::Worker>>,
) -> (
    Arc<super::peers::Remote>,
    super::upstream::Upstream,
    Arc<Route>,
) {
    use super::peers::{Liveness, Remote, accept, register};
    use super::upstream::Upstream;
    use service::{Endpoint, Listener};

    let peer_route =
        Arc::new(Route::new(vec![peer_wm], peer_workers, Vec::new()).expect("peer route"));
    let listener = Listener::bind(&Endpoint::Tcp {
        host: "127.0.0.1".into(),
        port: 0,
    })
    .expect("peer listener");
    let address = listener.endpoint().to_string();
    let peer_liveness = Liveness::new(Arc::new(|| {}));
    let head_liveness = Liveness::new(Arc::new(|| {}));
    let peer_route_bg = Arc::clone(&peer_route);
    let peer_handle = std::thread::spawn(move || {
        let channel = register(&address, rank, epoch, LONG).expect("peer registers");
        Upstream::serve_jobs(channel, peer_route_bg, peer_liveness).expect("peer serves")
    });
    let (_, channel) = accept(&listener, 1, epoch, LONG)
        .expect("accept peer")
        .pop()
        .expect("one peer");
    let upstream = peer_handle.join().expect("peer thread");
    let remote = Remote::spawn(rank, channel, head_liveness).expect("remote link");
    (remote, upstream, peer_route)
}

/// A runner-level `prepare_batch` failure (input/bucket/quota validation) on one host aborts the
/// remote peer via `abort_prepared`, never enters collective `execute`, and leaves queued copies
/// intact symmetrically across both hosts until the next healthy batch executes them.
#[test]
fn cross_host_runner_prepare_failure_aborts_peer_clears_staged_and_preserves_copies() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::sync::atomic::Ordering;

        let (peer_aborted_tx, peer_aborted_rx) = crossbeam_channel::bounded::<()>(1);
        let local = ProbeCounters::default();
        local.fail_prepare_once.store(true, Ordering::Release);
        let peer = ProbeCounters {
            on_abort_hook: Some(Arc::new(move || {
                let _ = peer_aborted_tx.send(());
            })),
            ..ProbeCounters::default()
        };

        let peer_wm = Watermark::new(GROUP, 1, Vec::new());
        let peer_worker = spawn_probe_worker_with(background, Arc::clone(&peer_wm), 0, &peer);
        let (remote, upstream, _peer_route) = connect_peer(1, 21, peer_wm, vec![peer_worker]);

        let head_wm = Watermark::new(GROUP, 2, Vec::new());
        let local_worker = spawn_probe_worker_with(background, Arc::clone(&head_wm), 0, &local);
        let head_route = Arc::new(
            Route::new(
                vec![head_wm],
                vec![local_worker],
                vec![(vec![GROUP], Arc::clone(&remote))],
            )
            .expect("head route"),
        );

        let (inbox, messages) = crossbeam_channel::unbounded();
        let groups =
            WorkerExecutor::new(Arc::clone(&head_route), &[GROUP], inbox).expect("executor");

        // Queue a copy before batch 1; because batch 1 aborts at the prepare barrier before
        // `start_copies`, neither host pops the copy on batch 1 and both finish it cleanly on batch 2.
        let store = Request::Store {
            group: GROUP,
            keys: vec![Key([7; 32])],
            tier: Medium::Host,
            reservation: None,
        };
        let copy = Completion::Copy {
            group: GROUP,
            keys: vec![Key([7; 32])],
            from: vec![page((DEVICE, 5, 1))],
            to: vec![page((HOST, 2, 1))],
            encodings: None,
            parts: Vec::new(),
        };
        groups.map(
            GROUP,
            vec![crate::scheduler::Mapping {
                slot: 0,
                id: runtime::RequestId(10),
                request: Some(store),
                completion: copy,
            }],
        );

        groups.submit(decode(1, 1));
        let first = messages.recv_timeout(LONG).expect("batch 1 outcome");
        assert!(
            matches!(&first, Message::Output(batch, Err(_)) if batch.id == BatchId(1)),
            "expected batch 1 prepare failure, got {first:?}"
        );
        assert_eq!(local.collective_entries.load(Ordering::Acquire), 0);
        peer_aborted_rx
            .recv_timeout(LONG)
            .expect("peer runner must receive ReleaseBatch abort and call abort_prepared");
        assert_eq!(peer.collective_entries.load(Ordering::Acquire), 0);
        assert_eq!(
            peer.aborted_count.load(Ordering::Acquire),
            1,
            "peer runner must observe abort_prepared when local runner fails prepare_batch"
        );

        // Healthy batch 2 executes on both hosts and completes the still-queued copy symmetrically.
        groups.submit(decode(2, 1));
        let mut saw_finish = false;
        let mut saw_batch2 = false;
        for _ in 0..2 {
            match messages.recv_timeout(LONG).expect("batch 2 message") {
                Message::Submit(reqs) => {
                    assert_eq!(
                        reqs,
                        vec![Request::Finish {
                            copy: runtime::RequestId(10),
                            ok: true,
                            after: vec![(GROUP, 2)],
                        }]
                    );
                    saw_finish = true;
                }
                Message::Output(batch, Ok(_)) if batch.id == BatchId(2) => {
                    saw_batch2 = true;
                }
                other => panic!("unexpected message: {other:?}"),
            }
        }
        assert!(saw_finish && saw_batch2);
        assert_eq!(local.collective_entries.load(Ordering::Acquire), 1);
        assert_eq!(peer.collective_entries.load(Ordering::Acquire), 1);

        drop(groups);
        remote.close();
        upstream.close();
    })
}

/// Remote-only multi-node group (`workers.is_empty() && remotes.len() == 2`): if peer 1 fails
/// preparation, the scheduler node aborts peer 2 before peer 2 enters collective `execute`.
#[test]
fn cross_host_remote_only_two_peers_prepare_failure_aborts_sibling_peer() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::sync::atomic::Ordering;

        let (peer2_aborted_tx, peer2_aborted_rx) = crossbeam_channel::bounded::<()>(1);
        let peer1 = ProbeCounters::default();
        peer1.fail_prepare_once.store(true, Ordering::Release);
        let peer2 = ProbeCounters {
            on_abort_hook: Some(Arc::new(move || {
                let _ = peer2_aborted_tx.send(());
            })),
            ..ProbeCounters::default()
        };

        let wm1 = Watermark::new(GROUP, 1, Vec::new());
        let w1 = spawn_probe_worker_with(background, Arc::clone(&wm1), 0, &peer1);
        let (remote1, upstream1, _) = connect_peer(0, 22, wm1, vec![w1]);

        let wm2 = Watermark::new(GROUP, 1, Vec::new());
        let w2 = spawn_probe_worker_with(background, Arc::clone(&wm2), 0, &peer2);
        let (remote2, upstream2, _) = connect_peer(1, 23, wm2, vec![w2]);

        let head_wm = Watermark::new(GROUP, 2, Vec::new());
        let head_route = Arc::new(
            Route::new(
                vec![head_wm],
                Vec::new(),
                vec![
                    (vec![GROUP], Arc::clone(&remote1)),
                    (vec![GROUP], Arc::clone(&remote2)),
                ],
            )
            .expect("remote-only multi-peer route"),
        );

        let (inbox, messages) = crossbeam_channel::unbounded();
        let groups =
            WorkerExecutor::new(Arc::clone(&head_route), &[GROUP], inbox).expect("executor");

        groups.submit(decode(1, 1));
        let first = messages.recv_timeout(LONG).expect("batch 1 outcome");
        assert!(
            matches!(&first, Message::Output(batch, Err(_)) if batch.id == BatchId(1)),
            "expected batch 1 failure, got {first:?}"
        );
        assert_eq!(peer1.collective_entries.load(Ordering::Acquire), 0);
        peer2_aborted_rx
            .recv_timeout(LONG)
            .expect("sibling peer 2 must receive ReleaseBatch abort and call abort_prepared");
        assert_eq!(peer2.collective_entries.load(Ordering::Acquire), 0);
        assert_eq!(peer2.aborted_count.load(Ordering::Acquire), 1);

        // Follow-up healthy batch succeeds across both remote peers.
        groups.submit(decode(2, 1));
        let second = messages.recv_timeout(LONG).expect("batch 2 outcome");
        assert!(
            matches!(&second, Message::Output(batch, Ok(_)) if batch.id == BatchId(2)),
            "expected batch 2 success, got {second:?}"
        );
        assert_eq!(peer1.collective_entries.load(Ordering::Acquire), 1);
        assert_eq!(peer2.collective_entries.load(Ordering::Acquire), 1);

        drop(groups);
        remote1.close();
        remote2.close();
        upstream1.close();
        upstream2.close();
    })
}

/// Abrupt peer disconnect while the local rank is waiting at the prepare barrier wakes the local
/// rank promptly and calls `abort_prepared` without hanging or entering collective `execute`.
#[test]
fn cross_host_peer_disconnect_during_prepare_wakes_local_rank_without_hanging() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::sync::atomic::Ordering;

        let (peer_entered_tx, peer_entered_rx) = crossbeam_channel::bounded::<()>(1);
        let (peer_release_tx, peer_release_rx) = crossbeam_channel::bounded::<()>(1);

        let local = ProbeCounters::default();
        let peer = ProbeCounters {
            on_prepared_hook: Some(Arc::new(move || {
                let _ = peer_entered_tx.send(());
                let _ = peer_release_rx.recv();
            })),
            ..ProbeCounters::default()
        };

        let peer_wm = Watermark::new(GROUP, 1, Vec::new());
        let peer_worker = spawn_probe_worker_with(background, Arc::clone(&peer_wm), 0, &peer);
        let (remote, upstream, _) = connect_peer(1, 24, peer_wm, vec![peer_worker]);

        let head_wm = Watermark::new(GROUP, 2, Vec::new());
        let local_worker = spawn_probe_worker_with(background, Arc::clone(&head_wm), 0, &local);
        let head_route = Arc::new(
            Route::new(
                vec![head_wm],
                vec![local_worker],
                vec![(vec![GROUP], Arc::clone(&remote))],
            )
            .expect("head route"),
        );

        let submission = head_route.submit(decode(1, 1)).expect("submit batch 1");
        peer_entered_rx
            .recv_timeout(LONG)
            .expect("peer entered prepare_batch");

        // Abruptly sever the remote link while local rank is blocked waiting on the peer's
        // `BatchPrepared` and the peer is still inside `prepare_batch`.
        remote.end_epoch(std::time::Duration::ZERO);
        let status = submission
            .wait_timeout(LONG)
            .expect("submission must fail promptly on peer close");
        assert!(matches!(status, Status::Failed(_)), "got {status:?}");
        assert_eq!(local.collective_entries.load(Ordering::Acquire), 0);
        assert_eq!(local.aborted_count.load(Ordering::Acquire), 1);

        // Unblock the peer's test hook; peer must also abort cleanly on its closed upstream link and
        // never enter collective `execute`.
        let _ = peer_release_tx.send(());
        remote.close();
        upstream.close();
        assert_eq!(peer.collective_entries.load(Ordering::Acquire), 0);
    })
}

/// Mid-fan-out dispatch failure (a local worker's queue is already closed when `Route::submit`
/// runs after sending `Submit { coordinated: true }` to a remote peer) immediately sends
/// `ReleaseBatch { proceed: false }` so the peer aborts cleanly without entering collectives.
#[test]
fn cross_host_mid_fanout_dispatch_failure_aborts_already_dispatched_peer() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::sync::atomic::Ordering;

        let (aborted_tx, aborted_rx) = crossbeam_channel::bounded::<()>(1);
        let peer = ProbeCounters {
            on_abort_hook: Some(Arc::new(move || {
                let _ = aborted_tx.send(());
            })),
            ..ProbeCounters::default()
        };
        let local = ProbeCounters::default();

        let peer_wm = Watermark::new(GROUP, 1, Vec::new());
        let peer_worker = spawn_probe_worker_with(background, Arc::clone(&peer_wm), 0, &peer);
        let (remote, upstream, _peer_route) = connect_peer(1, 25, peer_wm, vec![peer_worker]);

        let head_wm = Watermark::new(GROUP, 2, Vec::new());
        let local_worker = spawn_probe_worker_with(background, Arc::clone(&head_wm), 0, &local);
        let head_route = Arc::new(
            Route::new(
                vec![head_wm],
                vec![Arc::clone(&local_worker)],
                vec![(vec![GROUP], Arc::clone(&remote))],
            )
            .expect("head route"),
        );

        // Close the local worker's queue BEFORE submitting: `Group::hand` sends `Submit` to the peer
        // first, then fails submitting to the local worker, and must immediately send `ReleaseBatch`
        // abort to the peer so it never hangs or enters collective `execute`.
        local_worker.close_queue();
        assert!(head_route.submit(decode(1, 1)).is_err());

        aborted_rx
            .recv_timeout(LONG)
            .expect("peer must abort via ReleaseBatch after head dispatch failure");
        assert_eq!(peer.collective_entries.load(Ordering::Acquire), 0);
        assert_eq!(peer.aborted_count.load(Ordering::Acquire), 1);

        remote.close();
        upstream.close();
    })
}

/// Closing a worker's queue while its thread is blocked inside the cross-host prepare barrier
/// wakes it immediately instead of deadlocking `Worker::close`.
#[test]
fn worker_begin_close_wakes_worker_blocked_in_prepare_barrier() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::sync::atomic::Ordering;

        let (prepared_tx, prepared_rx) = crossbeam_channel::bounded::<()>(1);
        let counters = ProbeCounters::default();
        let wm = Watermark::new(GROUP, 1, Vec::new());
        let worker = spawn_probe_worker_with(background, wm, 0, &counters);

        let gate = crate::worker::PrepareGate::new();
        let ticket = crate::worker::PrepareTicket::new(Arc::clone(&gate), move |res| {
            assert!(res.is_ok());
            let _ = prepared_tx.send(());
        });
        let sub = worker
            .submit_prepared((1, 0), decode(1, 1), None, Some(ticket))
            .expect("submit prepared");
        prepared_rx
            .recv_timeout(LONG)
            .expect("worker completed prepare_batch and entered barrier wait");
        worker.wait_until_waiting_prepare();

        // `begin_close_queue` must immediately abort the active prepare gate so the worker wakes,
        // calls `abort_prepared`, and finishes without deadlocking.
        let report = worker.begin_close_queue();
        assert!(report.in_flight);
        let status = sub
            .wait_timeout(LONG)
            .expect("submission must settle after begin_close_queue");
        assert!(matches!(status, Status::Failed(_)), "got {status:?}");
        assert_eq!(counters.collective_entries.load(Ordering::Acquire), 0);
        assert_eq!(counters.aborted_count.load(Ordering::Acquire), 1);

        worker.finish_close_queue();
    })
}

/// Regression for scheduler-node split-brain: if a local worker already reported `prepare_batch`
/// success and entered `Queue::wait_prepare` on `BatchBarrier.gate`, and then `begin_close_queue`
/// aborts the local worker before the remote peer finishes `prepare_batch`, `BatchBarrier` must
/// propagate `ReleaseBatch { proceed: false }` so the peer never enters collective `execute` solo.
#[test]
fn cross_host_begin_close_after_local_report_prepared_aborts_remote_peer_never_proceeds() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::sync::atomic::Ordering;

        let (peer_in_prepare_tx, peer_in_prepare_rx) = crossbeam_channel::bounded::<()>(1);
        let (peer_release_tx, peer_release_rx) = crossbeam_channel::bounded::<()>(1);
        let (local_aborted_tx, local_aborted_rx) = crossbeam_channel::bounded::<()>(1);
        let (peer_aborted_tx, peer_aborted_rx) = crossbeam_channel::bounded::<()>(1);

        let local = ProbeCounters {
            on_abort_hook: Some(Arc::new(move || {
                let _ = local_aborted_tx.send(());
            })),
            ..ProbeCounters::default()
        };
        let peer = ProbeCounters {
            on_prepared_hook: Some(Arc::new(move || {
                let _ = peer_in_prepare_tx.send(());
                let _ = peer_release_rx.recv();
            })),
            on_abort_hook: Some(Arc::new(move || {
                let _ = peer_aborted_tx.send(());
            })),
            ..ProbeCounters::default()
        };

        let peer_wm = Watermark::new(GROUP, 1, Vec::new());
        let peer_worker = spawn_probe_worker_with(background, Arc::clone(&peer_wm), 0, &peer);
        let (remote, upstream, _peer_route) = connect_peer(1, 26, peer_wm, vec![peer_worker]);

        let head_wm = Watermark::new(GROUP, 2, Vec::new());
        let local_worker = spawn_probe_worker_with(background, Arc::clone(&head_wm), 0, &local);
        let head_route = Arc::new(
            Route::new(
                vec![head_wm],
                vec![Arc::clone(&local_worker)],
                vec![(vec![GROUP], Arc::clone(&remote))],
            )
            .expect("head route"),
        );

        let submission = head_route.submit(decode(1, 1)).expect("submit batch 1");
        peer_in_prepare_rx
            .recv_timeout(LONG)
            .expect("peer entered prepare_batch");
        local_worker.wait_until_waiting_prepare();

        // Abort the local worker's gate after it already reported prepared; `BatchBarrier` must
        // linearize `Abort` and transmit `ReleaseBatch { proceed: false }` to the peer instead of
        // releasing the peer when its `BatchPrepared { ok: true }` arrives afterwards.
        let report = local_worker.begin_close_queue();
        assert!(report.in_flight);
        local_aborted_rx
            .recv_timeout(LONG)
            .expect("local worker aborted after begin_close_queue");

        let _ = peer_release_tx.send(());
        peer_aborted_rx
            .recv_timeout(LONG)
            .expect("remote peer must abort via ReleaseBatch instead of entering collective solo");

        let status = submission
            .wait_timeout(LONG)
            .expect("submission must fail after prepare gate abort");
        assert!(matches!(status, Status::Failed(_)), "got {status:?}");
        assert_eq!(local.collective_entries.load(Ordering::Acquire), 0);
        assert_eq!(local.aborted_count.load(Ordering::Acquire), 1);
        assert_eq!(peer.collective_entries.load(Ordering::Acquire), 0);
        assert_eq!(peer.aborted_count.load(Ordering::Acquire), 1);

        local_worker.finish_close_queue();
        remote.close();
        upstream.close();
    })
}

/// Regression for peer-host multi-rank split-brain: if peer rank 0 already finished `prepare_batch`
/// and entered `Queue::wait_prepare` on `HostPrepare.gate`, and then `begin_close_queue` aborts
/// peer rank 0 before peer rank 1 finishes `prepare_batch`, `HostPrepare` must immediately report
/// `BatchPrepared { ok: false }` to the scheduler node so neither the head host nor peer rank 1
/// ever enters collective `execute`.
#[test]
fn cross_host_peer_multi_rank_begin_close_after_rank0_prepared_aborts_head_never_proceeds() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::sync::atomic::Ordering;

        let (peer_r1_in_prepare_tx, peer_r1_in_prepare_rx) = crossbeam_channel::bounded::<()>(1);
        let (peer_r1_release_tx, peer_r1_release_rx) = crossbeam_channel::bounded::<()>(1);
        let (head_aborted_tx, head_aborted_rx) = crossbeam_channel::bounded::<()>(1);
        let (peer_r0_aborted_tx, peer_r0_aborted_rx) = crossbeam_channel::bounded::<()>(1);
        let (peer_r1_aborted_tx, peer_r1_aborted_rx) = crossbeam_channel::bounded::<()>(1);

        let head = ProbeCounters {
            on_abort_hook: Some(Arc::new(move || {
                let _ = head_aborted_tx.send(());
            })),
            ..ProbeCounters::default()
        };
        let peer_r0 = ProbeCounters {
            on_abort_hook: Some(Arc::new(move || {
                let _ = peer_r0_aborted_tx.send(());
            })),
            ..ProbeCounters::default()
        };
        let peer_r1 = ProbeCounters {
            on_prepared_hook: Some(Arc::new(move || {
                let _ = peer_r1_in_prepare_tx.send(());
                let _ = peer_r1_release_rx.recv();
            })),
            on_abort_hook: Some(Arc::new(move || {
                let _ = peer_r1_aborted_tx.send(());
            })),
            ..ProbeCounters::default()
        };

        let peer_wm = Watermark::new(GROUP, 2, Vec::new());
        let peer_worker_0 = spawn_probe_worker_with(background, Arc::clone(&peer_wm), 0, &peer_r0);
        let peer_worker_1 = spawn_probe_worker_with(background, Arc::clone(&peer_wm), 1, &peer_r1);
        let (remote, upstream, _peer_route) = connect_peer(
            1,
            27,
            peer_wm,
            vec![Arc::clone(&peer_worker_0), Arc::clone(&peer_worker_1)],
        );

        let head_wm = Watermark::new(GROUP, 2, Vec::new());
        let head_worker = spawn_probe_worker_with(background, Arc::clone(&head_wm), 0, &head);
        let head_route = Arc::new(
            Route::new(
                vec![head_wm],
                vec![Arc::clone(&head_worker)],
                vec![(vec![GROUP], Arc::clone(&remote))],
            )
            .expect("head route"),
        );

        let submission = head_route.submit(decode(1, 1)).expect("submit batch 1");
        peer_r1_in_prepare_rx
            .recv_timeout(LONG)
            .expect("peer rank 1 entered prepare_batch");
        head_worker.wait_until_waiting_prepare();
        peer_worker_0.wait_until_waiting_prepare();

        // Abort peer rank 0 after it already reported prepared to `HostPrepare`; `HostPrepare` must
        // report `BatchPrepared { ok: false }` immediately and abort the scheduler host + peer rank 1.
        let report = peer_worker_0.begin_close_queue();
        assert!(report.in_flight);
        peer_r0_aborted_rx
            .recv_timeout(LONG)
            .expect("peer rank 0 aborted after begin_close_queue");
        head_aborted_rx
            .recv_timeout(LONG)
            .expect("scheduler host must abort via BatchPrepared { ok: false }");

        let _ = peer_r1_release_tx.send(());
        peer_r1_aborted_rx
            .recv_timeout(LONG)
            .expect("peer rank 1 must also abort at the shared HostPrepare gate");

        let status = submission
            .wait_timeout(LONG)
            .expect("submission must fail after peer prepare abort");
        assert!(matches!(status, Status::Failed(_)), "got {status:?}");
        assert_eq!(head.collective_entries.load(Ordering::Acquire), 0);
        assert_eq!(head.aborted_count.load(Ordering::Acquire), 1);
        assert_eq!(peer_r0.collective_entries.load(Ordering::Acquire), 0);
        assert_eq!(peer_r0.aborted_count.load(Ordering::Acquire), 1);
        assert_eq!(peer_r1.collective_entries.load(Ordering::Acquire), 0);
        assert_eq!(peer_r1.aborted_count.load(Ordering::Acquire), 1);

        peer_worker_0.finish_close_queue();
        remote.close();
        upstream.close();
    })
}

fn spawn_probe_worker_in_group(
    background: &Background,
    group: GroupId,
    watermark: Arc<Watermark>,
    rank: usize,
    counters: &ProbeCounters,
) -> Arc<crate::worker::Worker> {
    let kernels = Arc::new(crate::modules::kernels::meta_generation(1));
    let runner = PrepareProbeRunner {
        functions: vec!["decode".to_owned()],
        graphs: Graphs::meta(Arc::clone(&kernels), 0),
        collective_entries: Arc::clone(&counters.collective_entries),
        aborted_count: Arc::clone(&counters.aborted_count),
        fail_tables_once: Arc::clone(&counters.fail_tables_once),
        fail_prepare_once: Arc::clone(&counters.fail_prepare_once),
        fail_prepare_fatal_once: Arc::clone(&counters.fail_prepare_fatal_once),
        on_prepared_hook: counters.on_prepared_hook.clone(),
        on_abort_hook: counters.on_abort_hook.clone(),
    };
    Arc::new(
        crate::worker::Worker::spawn(
            background,
            None,
            vec![Box::new(runner)],
            Arc::clone(&kernels),
            PageTable::new(group, &[(DEVICE, 64), (HOST, 64)], &[0; 2]),
            watermark,
            rank,
            crate::worker::WorkerTelemetry::default(),
        )
        .expect("probe worker"),
    )
}

/// Verifies single-group and multi-group (`TP2xDP2 -> TP4` spanning 2 `GroupId`s in 1 `Route`)
/// `SanitizerSlot` FIFO interleaving against active serving batches, zero host wait on sanitizer
/// CPU work, and clean `RouteDispatchLease` drop preserving unique `Arc::into_inner(worker)`.
#[test]
fn sanitizer_slot_multi_group_fifo_interleaves_and_releases_worker_ownership() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::collections::{BTreeMap, BTreeSet};
        use std::sync::atomic::{AtomicUsize, Ordering};

        use platform::DeviceId;
        use platform::driver_gate::GroupMode;

        use crate::process::control::host::{
            ActiveEpochs, EpochContext, PrefixCompatibility, overlapping_serving_routes,
        };
        use crate::process::control::sanitizer_slot::{
            SanitizerSlotAction, SanitizerSlotRegistry, SlotWaitOutcome,
        };

        const GROUP_A: GroupId = GroupId(10);
        const GROUP_B: GroupId = GroupId(11);

        let active_epochs = Arc::new(ActiveEpochs::default());
        let slots = Arc::new(SanitizerSlotRegistry::default());
        let mut ctx = EpochContext::default();
        ctx.active_epochs = Some(Arc::clone(&active_epochs));
        ctx.sanitizer_slots = Some(Arc::clone(&slots));
        let _entered = ctx.enter();

        let counters_a = ProbeCounters::default();
        let counters_b = ProbeCounters::default();
        let wm_a = Watermark::new(GROUP_A, 2, Vec::new());
        let wm_b = Watermark::new(GROUP_B, 2, Vec::new());
        let w0 =
            spawn_probe_worker_in_group(background, GROUP_A, Arc::clone(&wm_a), 0, &counters_a);
        let w1 =
            spawn_probe_worker_in_group(background, GROUP_A, Arc::clone(&wm_a), 1, &counters_a);
        let w2 =
            spawn_probe_worker_in_group(background, GROUP_B, Arc::clone(&wm_b), 0, &counters_b);
        let w3 =
            spawn_probe_worker_in_group(background, GROUP_B, Arc::clone(&wm_b), 1, &counters_b);
        let devices = [DeviceId(20), DeviceId(21), DeviceId(22), DeviceId(23)];
        for (w, dev) in [&w0, &w1, &w2, &w3].into_iter().zip(devices) {
            w.set_slot_device(dev);
        }

        let route = Arc::new(
            Route::new(
                vec![wm_a, wm_b],
                vec![
                    Arc::clone(&w0),
                    Arc::clone(&w1),
                    Arc::clone(&w2),
                    Arc::clone(&w3),
                ],
                Vec::new(),
            )
            .expect("multi-group route"),
        );

        let key = ("multi-group".to_owned(), 1_u64, 1_u64);
        active_epochs.register(
            key.clone(),
            PrefixCompatibility::of(&testkit::serving::launch().engine_config),
        );
        active_epochs.publish_route(
            &key,
            &route,
            None,
            BTreeMap::from([
                (DeviceId(20), GROUP_A),
                (DeviceId(21), GROUP_A),
                (DeviceId(22), GROUP_B),
                (DeviceId(23), GROUP_B),
            ]),
            BTreeSet::new(),
        );

        // Interleave serving batch 1 -> SanitizerSlot token -> serving batch 2 in strict FIFO order.
        let mut b1_a = decode(1, 1);
        b1_a.group = GROUP_A;
        let mut b1_b = decode(1, 1);
        b1_b.group = GROUP_B;
        let sub1_a = route.submit(b1_a).expect("serving batch 1a");
        let sub1_b = route.submit(b1_b).expect("serving batch 1b");

        let token = slots.next_token();
        let executed = Arc::new(AtomicUsize::new(0));
        let snap = overlapping_serving_routes(&devices, &[]);
        assert_eq!(snap.scheduler_routes.len(), 1);
        assert_eq!(snap.scheduler_routes[0].1, vec![GROUP_A, GROUP_B]);

        for &dev in &devices {
            let count = Arc::clone(&executed);
            let expected = snap.expected_routes.get(&dev).cloned().unwrap_or_default();
            slots.register(
                dev,
                token,
                expected,
                SanitizerSlotAction::new(None, GroupMode::GraphSubmit, move || {
                    count.fetch_add(1, Ordering::AcqRel);
                    Ok(())
                }),
            );
        }

        let prepared = snap.scheduler_routes[0]
            .0
            .route()
            .prepare_sanitizer_slot(&snap.scheduler_routes[0].1, token)
            .expect("prepare multi-group sanitizer slot");
        slots.mark_committed(&devices, token);
        prepared.proceed();
        drop(snap);

        let mut b2_a = decode(2, 1);
        b2_a.group = GROUP_A;
        let mut b2_b = decode(2, 1);
        b2_b.group = GROUP_B;
        let sub2_a = route.submit(b2_a).expect("serving batch 2a");
        let sub2_b = route.submit(b2_b).expect("serving batch 2b");

        for sub in [sub1_a, sub1_b, sub2_a, sub2_b] {
            assert!(matches!(sub.wait_timeout(LONG), Some(Status::Success(_))));
        }
        for &dev in &devices {
            assert!(matches!(
                slots.wait_or_take(dev, token),
                SlotWaitOutcome::Completed(Ok(()))
            ));
        }
        assert_eq!(executed.load(Ordering::Acquire), 4);
        assert_eq!(counters_a.collective_entries.load(Ordering::Acquire), 4);
        assert_eq!(counters_b.collective_entries.load(Ordering::Acquire), 4);

        // Dropping `route` after `clear_route` leaves unique `Arc<Worker>` ownership (`Arc::into_inner`
        // succeeds with zero leaked dispatch leases).
        let closed_id = active_epochs.clear_route(&key).unwrap();
        slots.note_serving_route_closed(closed_id);
        drop(route);
        for worker in [w0, w1, w2, w3] {
            let owned = Arc::into_inner(worker).expect("worker must have unique Arc ownership");
            owned.close().expect("worker closes cleanly");
        }
    })
}

/// Verifies 2-host (`Route` + `Remote` + `Upstream` + peer `Route`) `SanitizerSlot` commit over
/// loopback TCP, Phase-1 abort when a peer host's slot for `token` cannot be launched by its
/// route, and a peer host the sanitizer does not span (no slot registered, such as host B of a
/// `TP8` serving group under a `TP4` sanitizer on host A) parking in lockstep without action.
#[test]
fn sanitizer_slot_cross_host_commits_parks_bystander_hosts_and_aborts_unready_peers() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::collections::BTreeSet;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use platform::DeviceId;
        use platform::driver_gate::GroupMode;

        use crate::process::control::host::EpochContext;
        use crate::process::control::sanitizer_slot::{
            SanitizerSlotAction, SanitizerSlotRegistry, SlotWaitOutcome,
        };

        use super::peers::{Liveness, Remote, accept, register};
        use super::upstream::Upstream;
        use service::{Endpoint, Listener};

        let head_slots = Arc::new(SanitizerSlotRegistry::default());
        let peer_slots = Arc::new(SanitizerSlotRegistry::default());
        let mut head_ctx = EpochContext::default();
        head_ctx.sanitizer_slots = Some(Arc::clone(&head_slots));
        let mut peer_ctx = EpochContext::default();
        peer_ctx.sanitizer_slots = Some(Arc::clone(&peer_slots));

        let peer_counters = ProbeCounters::default();
        let peer_wm = Watermark::new(GROUP, 1, Vec::new());
        let peer_worker =
            spawn_probe_worker_with(background, Arc::clone(&peer_wm), 0, &peer_counters);
        peer_worker.set_slot_device(DeviceId(31));
        let peer_route = Arc::new(
            Route::new(vec![peer_wm], vec![Arc::clone(&peer_worker)], Vec::new()).unwrap(),
        );

        let listener = Listener::bind(&Endpoint::Tcp {
            host: "127.0.0.1".into(),
            port: 0,
        })
        .expect("peer listener");
        let address = listener.endpoint().to_string();
        let peer_liveness = Liveness::new(Arc::new(|| {}));
        let head_liveness = Liveness::new(Arc::new(|| {}));
        let peer_route_bg = Arc::clone(&peer_route);
        let peer_ctx_bg = peer_ctx.clone();
        let peer_handle = std::thread::spawn(move || {
            let _entered = peer_ctx_bg.enter();
            let channel = register(&address, 1, 91, LONG).expect("peer registers");
            Upstream::serve_jobs(channel, peer_route_bg, peer_liveness).expect("peer serves")
        });
        let (_, channel) = accept(&listener, 1, 91, LONG)
            .expect("accept peer")
            .pop()
            .expect("one peer");
        let upstream = peer_handle.join().expect("peer thread");
        let remote = Remote::spawn(1, channel, head_liveness).expect("remote link");

        let _head_entered = head_ctx.enter();
        let head_counters = ProbeCounters::default();
        let head_wm = Watermark::new(GROUP, 2, Vec::new());
        let head_worker =
            spawn_probe_worker_with(background, Arc::clone(&head_wm), 0, &head_counters);
        head_worker.set_slot_device(DeviceId(30));
        let head_route = Arc::new(
            Route::new(
                vec![head_wm],
                vec![Arc::clone(&head_worker)],
                vec![(vec![GROUP], Arc::clone(&remote))],
            )
            .expect("head route"),
        );

        // 1. Happy path: both hosts register `token` -> Phase-1 succeeds -> both hosts launch via
        //    `Job::SanitizerSlot`.
        let token_ok = head_slots.next_token();
        let launched = Arc::new(AtomicUsize::new(0));
        {
            let c = Arc::clone(&launched);
            head_slots.register(
                DeviceId(30),
                token_ok,
                BTreeSet::from([head_route.id()]),
                SanitizerSlotAction::new(None, GroupMode::GraphSubmit, move || {
                    c.fetch_add(1, Ordering::AcqRel);
                    Ok(())
                }),
            );
        }
        {
            let c = Arc::clone(&launched);
            peer_slots.register(
                DeviceId(31),
                token_ok,
                BTreeSet::from([peer_route.id()]),
                SanitizerSlotAction::new(None, GroupMode::GraphSubmit, move || {
                    c.fetch_add(1, Ordering::AcqRel);
                    Ok(())
                }),
            );
        }

        let (_cancel_tx, cancel_rx) = crossbeam_channel::bounded::<()>(1);
        let mut prepared = head_route
            .prepare_sanitizer_slot(&[GROUP], token_ok)
            .expect("enqueue token_ok");
        prepared
            .wait_phase1(&cancel_rx)
            .expect("both hosts must report Phase-1 ready for token_ok");
        head_slots.mark_committed(&[DeviceId(30)], token_ok);
        peer_slots.mark_committed(&[DeviceId(31)], token_ok);
        prepared.proceed();
        assert!(matches!(
            head_slots.wait_or_take(DeviceId(30), token_ok),
            SlotWaitOutcome::Completed(Ok(()))
        ));
        assert!(matches!(
            peer_slots.wait_or_take(DeviceId(31), token_ok),
            SlotWaitOutcome::Completed(Ok(()))
        ));
        assert_eq!(launched.load(Ordering::Acquire), 2);

        // 2. Phase-1 abort: both hosts register `token_unready`, but the peer's slot expects another
        //    serving route than the peer's -> `wait_phase1` returns `Err`, head recovers its
        //    unlaunched action via `abort_before_commit`, and normal serving continues cleanly.
        let token_miss = head_slots.next_token();
        head_slots.register(
            DeviceId(30),
            token_miss,
            BTreeSet::from([head_route.id()]),
            SanitizerSlotAction::new(None, GroupMode::GraphSubmit, || Ok(())),
        );
        peer_slots.register(
            DeviceId(31),
            token_miss,
            BTreeSet::from([peer_route.id() + 1_000]),
            SanitizerSlotAction::new(None, GroupMode::GraphSubmit, || Ok(())),
        );
        let mut prepared_miss = head_route
            .prepare_sanitizer_slot(&[GROUP], token_miss)
            .expect("enqueue token_miss");
        let abort_reason = prepared_miss
            .wait_phase1(&cancel_rx)
            .expect_err("an unready peer slot must abort Phase-1");
        assert!(
            abort_reason.contains("not ready") || abort_reason.contains("aborted"),
            "unexpected Phase-1 abort reason: {abort_reason}"
        );
        head_slots.abort_before_commit(DeviceId(30), token_miss, abort_reason);
        assert!(matches!(
            head_slots.wait_or_take(DeviceId(30), token_miss),
            SlotWaitOutcome::Aborted(_, _)
        ));
        peer_slots.remove_if_unclaimed(DeviceId(31), token_miss);
        assert_eq!(launched.load(Ordering::Acquire), 2);

        let sub = head_route
            .submit(decode(1, 1))
            .expect("serving stays healthy");
        assert!(matches!(sub.wait_timeout(LONG), Some(Status::Success(_))));

        // 3. A peer host the sanitizer does not span registers nothing for `token_partial`: its
        //    worker parks at the slot's place, Phase 1 succeeds, the head launches alone, and both
        //    hosts serve on.
        let token_partial = head_slots.next_token();
        {
            let c = Arc::clone(&launched);
            head_slots.register(
                DeviceId(30),
                token_partial,
                BTreeSet::from([head_route.id()]),
                SanitizerSlotAction::new(None, GroupMode::GraphSubmit, move || {
                    c.fetch_add(1, Ordering::AcqRel);
                    Ok(())
                }),
            );
        }
        let mut prepared_partial = head_route
            .prepare_sanitizer_slot(&[GROUP], token_partial)
            .expect("enqueue token_partial");
        prepared_partial
            .wait_phase1(&cancel_rx)
            .expect("a host the sanitizer does not span must not abort Phase-1");
        head_slots.mark_committed(&[DeviceId(30)], token_partial);
        prepared_partial.proceed();
        assert!(matches!(
            head_slots.wait_or_take(DeviceId(30), token_partial),
            SlotWaitOutcome::Completed(Ok(()))
        ));
        assert_eq!(launched.load(Ordering::Acquire), 3);
        let sub = head_route
            .submit(decode(2, 1))
            .expect("serving continues past a partial-overlap slot");
        assert!(matches!(sub.wait_timeout(LONG), Some(Status::Success(_))));

        remote.close();
        upstream.close();
    })
}

/// A sanitizer whose every rank is on this host withdraws its committed step when it is
/// cancelled before a serving worker claimed a launch of it: each rank gets its launch back
/// unlaunched, and a worker that reaches the slot afterwards passes it. A step a worker already
/// launched part of is not withdrawn, so its other launches still run.
#[test]
fn a_cancelled_sanitizer_withdraws_a_committed_slot_no_worker_claimed() {
    use std::collections::BTreeSet;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use platform::DeviceId;
    use platform::driver_gate::GroupMode;

    use crate::process::control::sanitizer_slot::{
        SanitizerSlotAction, SanitizerSlotRegistry, SlotWaitOutcome,
    };

    let slots = SanitizerSlotRegistry::default();
    let route_id = 9;
    let devices = [DeviceId(60), DeviceId(61)];
    let launched = Arc::new(AtomicUsize::new(0));
    let commit = |token: u64| {
        for device in devices {
            let launched = Arc::clone(&launched);
            slots.register(
                device,
                token,
                BTreeSet::from([route_id]),
                SanitizerSlotAction::new(None, GroupMode::GraphSubmit, move || {
                    launched.fetch_add(1, Ordering::AcqRel);
                    Ok(())
                }),
            );
        }
        slots.mark_committed(&devices, token);
    };

    let unclaimed = slots.next_token();
    commit(unclaimed);
    assert!(slots.withdraw_unclaimed(unclaimed, "sanitizer replay cancelled"));
    for device in devices {
        assert!(matches!(
            slots.wait_or_take(device, unclaimed),
            SlotWaitOutcome::Aborted(_, reason) if reason == "sanitizer replay cancelled"
        ));
        slots
            .execute_on_serving_worker(device, unclaimed, route_id, &[])
            .expect("a worker passes a withdrawn slot");
    }
    assert_eq!(launched.load(Ordering::Acquire), 0);

    let claimed = slots.next_token();
    commit(claimed);
    slots
        .execute_on_serving_worker(devices[0], claimed, route_id, &[])
        .expect("the first worker launches its rank's step");
    assert!(!slots.withdraw_unclaimed(claimed, "sanitizer replay cancelled"));
    slots
        .execute_on_serving_worker(devices[1], claimed, route_id, &[])
        .expect("the second worker still launches its rank's step");
    for device in devices {
        assert!(matches!(
            slots.wait_or_take(device, claimed),
            SlotWaitOutcome::Completed(Ok(()))
        ));
    }
    assert_eq!(launched.load(Ordering::Acquire), 2);
}

/// A serving group wider than the sanitizer on one host (`TP4` serving on GPUs `0..3` under a
/// `TP2` sanitizer on GPUs `0, 1`): only the overlapping workers' devices hold slots, the others
/// park in lockstep without action, Phase 1 succeeds on the first attempt, the sanitizer launches
/// once per target device, and serving batches before and after the slot all complete.
#[test]
fn sanitizer_slot_on_a_group_wider_than_the_sanitizer_parks_non_overlapping_ranks() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::collections::BTreeSet;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use platform::DeviceId;
        use platform::driver_gate::GroupMode;

        use crate::process::control::host::EpochContext;
        use crate::process::control::sanitizer_slot::{
            SanitizerSlotAction, SanitizerSlotRegistry, SlotWaitOutcome,
        };

        let slots = Arc::new(SanitizerSlotRegistry::default());
        let mut ctx = EpochContext::default();
        ctx.sanitizer_slots = Some(Arc::clone(&slots));
        let _entered = ctx.enter();

        let counters = ProbeCounters::default();
        let watermark = Watermark::new(GROUP, 4, Vec::new());
        let devices = [DeviceId(50), DeviceId(51), DeviceId(52), DeviceId(53)];
        let workers: Vec<_> = devices
            .iter()
            .enumerate()
            .map(|(rank, &device)| {
                let worker =
                    spawn_probe_worker_with(background, Arc::clone(&watermark), rank, &counters);
                worker.set_slot_device(device);
                worker
            })
            .collect();
        let route = Route::new(vec![watermark], workers.clone(), Vec::new()).expect("TP4 route");

        let before = route.submit(decode(1, 1)).expect("serving batch before");
        let token = slots.next_token();
        let launched = Arc::new(AtomicUsize::new(0));
        let targets = [devices[0], devices[1]];
        for &device in &targets {
            let count = Arc::clone(&launched);
            slots.register(
                device,
                token,
                BTreeSet::from([route.id()]),
                SanitizerSlotAction::new(None, GroupMode::GraphSubmit, move || {
                    count.fetch_add(1, Ordering::AcqRel);
                    Ok(())
                }),
            );
        }

        let (_cancel_tx, cancel_rx) = crossbeam_channel::bounded::<()>(1);
        let mut prepared = route
            .prepare_sanitizer_slot(&[GROUP], token)
            .expect("enqueue the slot on all four ranks");
        prepared
            .wait_phase1(&cancel_rx)
            .expect("non-overlapping ranks must not fail Phase 1");
        slots.mark_committed(&targets, token);
        prepared.proceed();
        for &device in &targets {
            assert!(matches!(
                slots.wait_or_take(device, token),
                SlotWaitOutcome::Completed(Ok(()))
            ));
        }
        assert_eq!(launched.load(Ordering::Acquire), targets.len());

        let after = route.submit(decode(2, 1)).expect("serving batch after");
        for submission in [before, after] {
            assert!(matches!(
                submission.wait_timeout(LONG),
                Some(Status::Success(_))
            ));
        }

        drop(route);
        for worker in workers {
            Arc::into_inner(worker)
                .expect("worker must have unique Arc ownership")
                .close()
                .expect("worker closes cleanly");
        }
    })
}

/// A peer host's response to a `SanitizerSlot` waits for the cluster-wide release, but a
/// `Stamp` of another group sent while the slot is parked is answered at once: the slot never
/// holds the peer's table responses behind its barrier.
#[test]
fn a_parked_sanitizer_slot_on_a_peer_never_holds_back_another_group_s_stamp() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::collections::BTreeSet;

        use platform::DeviceId;
        use platform::driver_gate::GroupMode;

        use crate::process::control::host::EpochContext;
        use crate::process::control::sanitizer_slot::{
            SanitizerSlotAction, SanitizerSlotRegistry, SlotWaitOutcome,
        };

        use super::peers::{Liveness, Remote, accept, register};
        use super::upstream::Upstream;
        use service::{Endpoint, Listener};

        const OTHER: GroupId = GroupId(4);

        let head_slots = Arc::new(SanitizerSlotRegistry::default());
        let mut head_ctx = EpochContext::default();
        head_ctx.sanitizer_slots = Some(Arc::clone(&head_slots));
        let mut peer_ctx = EpochContext::default();
        peer_ctx.sanitizer_slots = Some(Arc::new(SanitizerSlotRegistry::default()));

        let peer_counters = ProbeCounters::default();
        let peer_wm = Watermark::new(GROUP, 1, Vec::new());
        let peer_other_wm = Watermark::new(OTHER, 1, Vec::new());
        let peer_worker =
            spawn_probe_worker_in_group(background, GROUP, Arc::clone(&peer_wm), 0, &peer_counters);
        peer_worker.set_slot_device(DeviceId(61));
        let peer_other = spawn_probe_worker_in_group(
            background,
            OTHER,
            Arc::clone(&peer_other_wm),
            0,
            &peer_counters,
        );
        peer_other.set_slot_device(DeviceId(62));
        let peer_route = Arc::new(
            Route::new(
                vec![peer_wm, peer_other_wm],
                vec![Arc::clone(&peer_worker), Arc::clone(&peer_other)],
                Vec::new(),
            )
            .unwrap(),
        );

        let listener = Listener::bind(&Endpoint::Tcp {
            host: "127.0.0.1".into(),
            port: 0,
        })
        .expect("peer listener");
        let address = listener.endpoint().to_string();
        let peer_route_bg = Arc::clone(&peer_route);
        let peer_handle = std::thread::spawn(move || {
            let _entered = peer_ctx.enter();
            let channel = register(&address, 1, 92, LONG).expect("peer registers");
            Upstream::serve_jobs(channel, peer_route_bg, Liveness::new(Arc::new(|| {})))
                .expect("peer serves")
        });
        let (_, channel) = accept(&listener, 1, 92, LONG)
            .expect("accept peer")
            .pop()
            .expect("one peer");
        let upstream = peer_handle.join().expect("peer thread");
        let remote =
            Remote::spawn(1, channel, Liveness::new(Arc::new(|| {}))).expect("remote link");

        let _head_entered = head_ctx.enter();
        let head_counters = ProbeCounters::default();
        let head_wm = Watermark::new(GROUP, 2, Vec::new());
        let head_other_wm = Watermark::new(OTHER, 2, Vec::new());
        let head_worker =
            spawn_probe_worker_in_group(background, GROUP, Arc::clone(&head_wm), 0, &head_counters);
        head_worker.set_slot_device(DeviceId(60));
        let head_other = spawn_probe_worker_in_group(
            background,
            OTHER,
            Arc::clone(&head_other_wm),
            0,
            &head_counters,
        );
        head_other.set_slot_device(DeviceId(63));
        let head_route = Arc::new(
            Route::new(
                vec![head_wm, head_other_wm],
                vec![Arc::clone(&head_worker), Arc::clone(&head_other)],
                vec![(vec![GROUP, OTHER], Arc::clone(&remote))],
            )
            .expect("head route"),
        );

        let token = head_slots.next_token();
        head_slots.register(
            DeviceId(60),
            token,
            BTreeSet::from([head_route.id()]),
            SanitizerSlotAction::new(None, GroupMode::GraphSubmit, || Ok(())),
        );
        let (_cancel_tx, cancel_rx) = crossbeam_channel::bounded::<()>(1);
        let mut prepared = head_route
            .prepare_sanitizer_slot(&[GROUP], token)
            .expect("enqueue the slot on GROUP");
        prepared
            .wait_phase1(&cancel_rx)
            .expect("both hosts report Phase-1 ready");

        // The slot is parked on both hosts until `proceed`: a stamp of OTHER still completes.
        let stamped = head_route
            .stamp(OTHER, Vec::new())
            .expect("stamp OTHER while the slot is parked");
        assert!(
            matches!(stamped.wait_timeout(LONG), Some(Status::Success(_))),
            "the peer's stamp response must not wait behind the parked sanitizer slot"
        );

        head_slots.mark_committed(&[DeviceId(60)], token);
        prepared.proceed();
        assert!(matches!(
            head_slots.wait_or_take(DeviceId(60), token),
            SlotWaitOutcome::Completed(Ok(()))
        ));
        let sub = head_route
            .submit(decode(1, 1))
            .expect("serving continues after the slot");
        assert!(matches!(sub.wait_timeout(LONG), Some(Status::Success(_))));

        remote.close();
        upstream.close();
    })
}

/// Verifies co-resident 2-route fencing on the same GPU (`expected_routes` idempotency +
/// `pending_post_fencers`), mid-switch partial close letting the surviving route launch, and
/// sole-route post-commit close handing off directly to `SlotWaitOutcome::RunDirect`.
#[test]
fn sanitizer_slot_co_resident_two_routes_fence_and_mid_switch_close_hands_off() {
    use std::collections::BTreeSet;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use platform::DeviceId;
    use platform::driver_gate::GroupMode;

    use crate::process::control::sanitizer_slot::{
        SanitizerSlotAction, SanitizerSlotRegistry, SlotWaitOutcome,
    };

    let registry = Arc::new(SanitizerSlotRegistry::default());
    let dev = DeviceId(40);

    // 1. Two co-resident serving routes (101 and 102) on the same GPU: route 101 arrives first and
    //    waits for route 102; when route 102 arrives, route 102 claims and runs `action` ONCE,
    //    then wakes route 101 so both finish cleanly.
    let t1 = registry.next_token();
    let runs = Arc::new(AtomicUsize::new(0));
    {
        let r = Arc::clone(&runs);
        registry.register(
            dev,
            t1,
            BTreeSet::from([101_u64, 102_u64]),
            SanitizerSlotAction::new(None, GroupMode::GraphSubmit, move || {
                r.fetch_add(1, Ordering::AcqRel);
                Ok(())
            }),
        );
    }
    registry.mark_committed(&[dev], t1);
    let (r101_done_tx, r101_done_rx) = crossbeam_channel::bounded::<()>(1);
    let reg_bg = Arc::clone(&registry);
    let t_r101 = std::thread::spawn(move || {
        reg_bg
            .execute_on_serving_worker(dev, t1, 101, &[])
            .expect("route 101 fencer");
        let _ = r101_done_tx.send(());
    });
    // Route 101 must wait until route 102 arrives before launching.
    assert!(
        r101_done_rx
            .recv_timeout(std::time::Duration::from_millis(40))
            .is_err(),
        "route 101 must wait for co-resident route 102 before claiming action"
    );
    assert_eq!(runs.load(Ordering::Acquire), 0);

    registry
        .execute_on_serving_worker(dev, t1, 102, &[])
        .expect("route 102 claims and executes");
    t_r101.join().expect("route 101 joins");
    assert_eq!(runs.load(Ordering::Acquire), 1);
    assert!(matches!(
        registry.wait_or_take(dev, t1),
        SlotWaitOutcome::Completed(Ok(()))
    ));

    // 2. Mid-switch partial close: route 201 arrived and is waiting on route 202, then route 202
    //    closes (`note_serving_route_closed(202)`) -> surviving route 201 wakes, claims, and runs
    //    `action` ONCE (never prematurely handing off while route 201 is live!).
    let t2 = registry.next_token();
    let runs2 = Arc::new(AtomicUsize::new(0));
    {
        let r = Arc::clone(&runs2);
        registry.register(
            dev,
            t2,
            BTreeSet::from([201_u64, 202_u64]),
            SanitizerSlotAction::new(None, GroupMode::GraphSubmit, move || {
                r.fetch_add(1, Ordering::AcqRel);
                Ok(())
            }),
        );
    }
    registry.mark_committed(&[dev], t2);
    let reg_bg2 = Arc::clone(&registry);
    let t_r201 = std::thread::spawn(move || {
        reg_bg2
            .execute_on_serving_worker(dev, t2, 201, &[])
            .expect("surviving route 201 claims after 202 closes");
    });
    std::thread::sleep(std::time::Duration::from_millis(20));
    registry.note_serving_route_closed(202);
    t_r201.join().expect("route 201 joins");
    assert_eq!(runs2.load(Ordering::Acquire), 1);
    assert!(matches!(
        registry.wait_or_take(dev, t2),
        SlotWaitOutcome::Completed(Ok(()))
    ));

    // 3. Sole serving route 301 closes after commit -> sanitizer thread wakes immediately with
    //    `SlotWaitOutcome::RunDirect` and executes the action cleanly.
    let t3 = registry.next_token();
    let runs3 = Arc::new(AtomicUsize::new(0));
    {
        let r = Arc::clone(&runs3);
        registry.register(
            dev,
            t3,
            BTreeSet::from([301_u64]),
            SanitizerSlotAction::new(None, GroupMode::GraphSubmit, move || {
                r.fetch_add(1, Ordering::AcqRel);
                Ok(())
            }),
        );
    }
    registry.mark_committed(&[dev], t3);
    registry.note_serving_route_closed(301);
    match registry.wait_or_take(dev, t3) {
        SlotWaitOutcome::RunDirect(action, hold) => {
            action.execute_direct_under(hold).expect("direct launch");
        }
        SlotWaitOutcome::Completed(res) => {
            panic!("expected RunDirect after sole route closed, got Completed({res:?})")
        }
        SlotWaitOutcome::Aborted(_, reason) => {
            panic!("expected RunDirect after sole route closed, got Aborted({reason})")
        }
    }
    assert_eq!(runs3.load(Ordering::Acquire), 1);
}

/// Test `Runner` backed by a real expert-union [`Member`] (`HostGroup::local`) so `Route` and
/// `Worker` threads exercise the exact production `Job::SanitizerSlot -> Runner::quiesce_union ->
/// Member::agree_barrier` rendezvous on pure CPU without CUDA hardware.
struct UnionProbeRunner {
    functions: Vec<String>,
    graphs: Graphs,
    member: crate::runner::step::plan::experts::Member,
    /// Optional one-shot `(enter_tx, release_rx)` hook fired right before `Member::enter` on the
    /// first real batch so tests can deterministically land `Job::SanitizerSlot` ahead of
    /// `expert_join` on an idle peer.
    enter_gate: Option<(
        crossbeam_channel::Sender<()>,
        crossbeam_channel::Receiver<()>,
    )>,
    /// Optional signal fired the instant `quiesce_union` begins on this worker.
    quiesce_started: Option<crossbeam_channel::Sender<()>>,
    /// Counter of pre-slot union rounds drained inside `quiesce_union`.
    quiesce_joins: Arc<std::sync::atomic::AtomicUsize>,
}

impl Forward for UnionProbeRunner {
    fn buckets(&self) -> Vec<Bucket> {
        Vec::new()
    }

    fn forward(&self, _: &Bucket) -> crate::worker::Result<Vec<Tensor>> {
        Err(crate::worker::Error::Unsupported(
            "union probe runner holds no model".to_owned(),
        ))
    }

    fn idle_inputs(&self, _: &Bucket, _: &mut [u8]) -> crate::worker::Result<()> {
        Ok(())
    }

    fn graphs(&self) -> &Graphs {
        &self.graphs
    }

    fn packages(&self) -> std::sync::Arc<dyn ops::Packages> {
        crate::runner::graphs::tests::packages()
    }
}

impl Runner for UnionProbeRunner {
    fn functions(&self) -> &[String] {
        &self.functions
    }

    fn capturer(&self, graphs: Graphs) -> crate::worker::Result<Box<dyn Forward>> {
        Ok(Box::new(crate::runner::HostForward::new(
            graphs,
            crate::runner::graphs::tests::packages(),
        )))
    }

    fn prepare_inputs(
        &mut self,
        batch: &ScheduleOutput,
        _: &PageTable,
    ) -> crate::worker::Result<Bucket> {
        Ok(Bucket::decode(
            batch.shape.rows,
            batch.shape.mode.is_greedy(),
        ))
    }

    fn execute(
        &mut self,
        batch: &ScheduleOutput,
        _: &PageTable,
    ) -> crate::worker::Result<platform::Event<platform::Completed, BatchOutput>> {
        if batch.shape.is_expert_join() {
            let _ = self.member.join(batch)?;
            return Ok(
                platform::Event::pending(BatchOutput::default(), Vec::new(), Vec::new()).wait()?,
            );
        }
        if let Some((entered, release)) = self.enter_gate.take() {
            let _ = entered.send(());
            let _ = release.recv();
        }
        let tokens = u32::try_from(batch.requests.len().max(1)).unwrap_or(1);
        let _agreed = self.member.enter(tokens, 1, false, 1, batch)?;
        let output = BatchOutput {
            calls: batch.requests.iter().map(|_| sampled(batch.id.0)).collect(),
            ..BatchOutput::default()
        };
        Ok(platform::Event::pending(output, Vec::new(), Vec::new()).wait()?)
    }

    fn quiesce_union(&mut self) -> crate::worker::Result<()> {
        if let Some(tx) = self.quiesce_started.take() {
            let _ = tx.send(());
        }
        while let Some(_agreed) = self.member.agree_barrier()? {
            self.quiesce_joins
                .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        }
        Ok(())
    }

    fn copy(&mut self, _: &[BlockCopy]) -> crate::runner::CopyWork {
        crate::runner::CopyWork::immediate(platform::Event::pending(Ok(()), Vec::new(), Vec::new()))
    }

    fn maps(&mut self, region: u8) -> bool {
        [DEVICE, HOST].contains(&region)
    }
}

/// One-shot test gate `(entered_tx, release_rx)` synchronizing a worker thread before `Member::enter`.
type UnionGate = (
    crossbeam_channel::Sender<()>,
    crossbeam_channel::Receiver<()>,
);

/// Handles for a spawned 4-group DEP4 expert-union test route.
struct Dep4UnionFixture {
    route: Arc<Route>,
    workers: Vec<Arc<crate::worker::Worker>>,
    host_groups: Vec<Arc<crate::parallel::HostGroup>>,
    quiesce_joins: Vec<Arc<std::sync::atomic::AtomicUsize>>,
}

/// Spawns 4 independent DP groups (`GroupId(0..4)`) coupled via one real 4-rank `HostGroup`
/// expert union (`Member` + `worker.join` hook).
fn spawn_dep4_union_route(
    background: &Background,
    mut enter_gates: Vec<Option<UnionGate>>,
    mut quiesce_signals: Vec<Option<crossbeam_channel::Sender<()>>>,
    base_device: i32,
) -> Dep4UnionFixture {
    use std::collections::BTreeSet;
    use std::sync::{OnceLock, Weak};

    use platform::DeviceId;

    use crate::parallel::HostGroup;
    use crate::runner::step::plan::experts::{JoinHook, Member};

    let host_groups: Vec<Arc<HostGroup>> = HostGroup::local(4)
        .expect("local 4-rank HostGroup")
        .into_iter()
        .map(Arc::new)
        .collect();
    let targets: Arc<OnceLock<Vec<Weak<crate::worker::Worker>>>> = Arc::default();

    let mut watermarks = Vec::with_capacity(4);
    let mut workers = Vec::with_capacity(4);
    let mut quiesce_joins = Vec::with_capacity(4);
    for (rank, host_group) in host_groups.iter().enumerate() {
        let group_id = GroupId(rank as u8);
        let wm = Watermark::new(group_id, 1, Vec::new());
        let hook_group = Arc::clone(host_group);
        let hook_targets = Arc::clone(&targets);
        let hook: JoinHook = Arc::new(move |batch: ScheduleOutput| {
            let members = hook_targets
                .get()
                .ok_or(crate::worker::Error::State("union workers unset"))?;
            let round = batch.id.0;
            for (peer, weak) in members.iter().enumerate() {
                if peer == rank || !hook_group.claim_peer_join(peer, round) {
                    continue;
                }
                let worker = weak
                    .upgrade()
                    .ok_or(crate::worker::Error::State("union worker closed"))?;
                let mut join = batch.clone();
                join.group = worker.group();
                worker.join(join)?;
            }
            Ok(())
        });
        let shape = ops::moe::exchange::TransportShape {
            ranks: 4,
            rank: rank as u32,
            experts: 4,
            hidden: 16,
            max_tokens: 32,
            top: 2,
            dtype: tensor::DType::BF16,
            device: base_device + rank as i32,
            multiprocessors: 8,
            attention_ranks: 0,
        };
        let member = Member::new(Arc::clone(host_group), shape, hook, 2).expect("union member");
        let joins = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let kernels = Arc::new(ops::Generation::new(1));
        let runner = UnionProbeRunner {
            functions: vec!["decode".to_owned()],
            graphs: Graphs::meta(Arc::clone(&kernels), 0),
            member,
            enter_gate: enter_gates[rank].take(),
            quiesce_started: quiesce_signals[rank].take(),
            quiesce_joins: Arc::clone(&joins),
        };
        let worker = Arc::new(
            crate::worker::Worker::spawn(
                background,
                None,
                vec![Box::new(runner)],
                kernels,
                PageTable::new(group_id, &[(DEVICE, 64), (HOST, 64)], &[1]),
                Arc::clone(&wm),
                0,
                crate::worker::WorkerTelemetry::default(),
            )
            .expect("spawn DEP4 worker"),
        );
        worker.set_slot_device(DeviceId(base_device + rank as i32));
        watermarks.push(wm);
        workers.push(worker);
        quiesce_joins.push(joins);
    }

    targets
        .set(workers.iter().map(Arc::downgrade).collect())
        .expect("set union targets");

    let mut route = Route::new(watermarks, workers.clone(), Vec::new()).expect("DEP4 route");
    route.add_coupled_groups((0..4).map(GroupId).collect::<BTreeSet<_>>());
    Dep4UnionFixture {
        route: Arc::new(route),
        workers,
        host_groups,
        quiesce_joins,
    }
}

/// Regression for `#2387` (`topo-03-evidence` DEP4 150s watchdog deadlock):
/// When 4 independent DP groups share one expert union and `DeviceId(3)` dequeues
/// `Job::SanitizerSlot` ahead of its peers' pre-slot decode batches (`3906`, etc.) and ahead of
/// `expert_join`, `Thread::sanitizer_slot` MUST drain all pre-slot union rounds via
/// `Runner::quiesce_union` (`Member::agree_barrier`) before entering Phase-1 `wait_prepare`,
/// eliminating the AB-BA deadlock while preserving full post-slot serving and idle-peer wakeups.
#[test]
fn dep4_sanitizer_slot_quiesces_asymmetric_expert_union_without_abba_deadlock() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::collections::BTreeSet;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use platform::DeviceId;
        use platform::driver_gate::GroupMode;

        use crate::process::control::host::EpochContext;
        use crate::process::control::sanitizer_slot::{
            SanitizerSlotAction, SanitizerSlotRegistry, SlotWaitOutcome,
        };

        let slots = Arc::new(SanitizerSlotRegistry::default());
        let mut ctx = EpochContext::default();
        ctx.sanitizer_slots = Some(Arc::clone(&slots));
        let _entered = ctx.enter();

        let (g0_entered_tx, g0_entered_rx) = crossbeam_channel::bounded(1);
        let (g0_release_tx, g0_release_rx) = crossbeam_channel::bounded(1);
        let (g1_entered_tx, g1_entered_rx) = crossbeam_channel::bounded(1);
        let (g1_release_tx, g1_release_rx) = crossbeam_channel::bounded(1);
        let (g2_entered_tx, g2_entered_rx) = crossbeam_channel::bounded(1);
        let (g2_release_tx, g2_release_rx) = crossbeam_channel::bounded(1);
        let (g3_quiesce_tx, g3_quiesce_rx) = crossbeam_channel::bounded(1);

        let base_dev = 700;
        let Dep4UnionFixture {
            route,
            workers: _workers,
            host_groups: _host_groups,
            quiesce_joins,
        } = spawn_dep4_union_route(
            background,
            vec![
                Some((g0_entered_tx, g0_release_rx)),
                Some((g1_entered_tx, g1_release_rx)),
                Some((g2_entered_tx, g2_release_rx)),
                None,
            ],
            vec![None, None, None, Some(g3_quiesce_tx)],
            base_dev,
        );

        let decode_in_group = |group: u8, id: u64, rows: u32| {
            let mut batch = decode(id, rows);
            batch.group = GroupId(group);
            batch
        };

        // Enqueue asymmetric pre-slot serving batches: G0 has 2 batches, G1 has 1, G2 has 1, G3 has 0.
        let sub_g0_1 = route.submit(decode_in_group(0, 10, 2)).expect("g0 batch 1");
        let sub_g0_2 = route.submit(decode_in_group(0, 11, 1)).expect("g0 batch 2");
        let sub_g1_1 = route.submit(decode_in_group(1, 20, 3)).expect("g1 batch 1");
        let sub_g2_1 = route.submit(decode_in_group(2, 30, 1)).expect("g2 batch 1");

        // Wait until G0, G1, G2 are all executing their first pre-slot batch (just before `Member::enter`).
        g0_entered_rx.recv_timeout(LONG).expect("g0 entered");
        g1_entered_rx.recv_timeout(LONG).expect("g1 entered");
        g2_entered_rx.recv_timeout(LONG).expect("g2 entered");

        // Register sanitizer actions on all 4 devices and dispatch `Job::SanitizerSlot`.
        let token = slots.next_token();
        let executed = Arc::new(AtomicUsize::new(0));
        let devices: Vec<DeviceId> = (0..4).map(|i| DeviceId(base_dev + i)).collect();
        for &dev in &devices {
            let count = Arc::clone(&executed);
            slots.register(
                dev,
                token,
                BTreeSet::from([route.id()]),
                SanitizerSlotAction::new(None, GroupMode::GraphSubmit, move || {
                    count.fetch_add(1, Ordering::AcqRel);
                    Ok(())
                }),
            );
        }

        let mut prepared = route
            .prepare_sanitizer_slot(&[GroupId(0), GroupId(1), GroupId(2), GroupId(3)], token)
            .expect("prepare sanitizer slot");

        // Confirm G3 (which had 0 pre-slot batches) dequeued `Job::SanitizerSlot` FIRST and entered
        // `quiesce_union` BEFORE G0/G1/G2 entered `Member::enter` — the exact ordering that previously
        // deadlocked G3 inside `wait_prepare` while G0/G1/G2 blocked in `all_gather_fixed`.
        g3_quiesce_rx
            .recv_timeout(LONG)
            .expect("g3 entered quiesce_union ahead of peers' pre-slot batches");

        // Queue a post-slot serving batch on G3 behind `Job::SanitizerSlot`, then release G0/G1/G2.
        let sub_g3_post = route
            .submit(decode_in_group(3, 40, 1))
            .expect("g3 post-slot batch");
        let _ = g0_release_tx.send(());
        let _ = g1_release_tx.send(());
        let _ = g2_release_tx.send(());

        // All pre-slot batches drain cleanly through `quiesce_union`, and Phase-1 reaches consensus.
        let (_cancel_tx, cancel_rx) = crossbeam_channel::bounded::<()>(1);
        prepared
            .wait_phase1(&cancel_rx)
            .expect("DEP4 sanitizer slot Phase-1 must complete without AB-BA deadlock");

        assert!(matches!(
            sub_g0_1.wait_timeout(LONG),
            Some(Status::Success(_))
        ));
        assert!(matches!(
            sub_g0_2.wait_timeout(LONG),
            Some(Status::Success(_))
        ));
        assert!(matches!(
            sub_g1_1.wait_timeout(LONG),
            Some(Status::Success(_))
        ));
        assert!(matches!(
            sub_g2_1.wait_timeout(LONG),
            Some(Status::Success(_))
        ));
        assert_eq!(
            quiesce_joins[3].load(Ordering::Acquire),
            2,
            "G3 must have drained both pre-slot rounds inside quiesce_union"
        );
        assert_eq!(quiesce_joins[1].load(Ordering::Acquire), 1);
        assert_eq!(quiesce_joins[2].load(Ordering::Acquire), 1);
        assert_eq!(quiesce_joins[0].load(Ordering::Acquire), 0);

        // Commit and release Phase-2: every device runs its sanitizer action once.
        slots.mark_committed(&devices, token);
        prepared.proceed();
        for &dev in &devices {
            assert!(matches!(
                slots.wait_or_take(dev, token),
                SlotWaitOutcome::Completed(Ok(()))
            ));
        }
        assert_eq!(executed.load(Ordering::Acquire), 4);

        // Post-slot serving on G3 (which wakes idle G0..G2) and a subsequent solo batch on G0 (which
        // wakes idle G1..G3) must both complete cleanly with aligned union rounds.
        assert!(matches!(
            sub_g3_post.wait_timeout(LONG),
            Some(Status::Success(_))
        ));
        let sub_g0_post = route
            .submit(decode_in_group(0, 50, 2))
            .expect("g0 post-slot solo batch");
        assert!(matches!(
            sub_g0_post.wait_timeout(LONG),
            Some(Status::Success(_))
        ));
    })
}

/// Regression for partial-GPU overlap over an expert union (e.g., TP2 sanitizer overlapping GPUs
/// 0..1 of a 4-GPU DEP4 route): `Route::prepare_sanitizer_slot(&[GroupId(0), GroupId(1)], token)`
/// must expand via `coupled_groups` to include non-overlapping sibling groups `GroupId(2..3)` as
/// `SlotRole::Bystander` so an active pre-slot batch on `GroupId(3)` drains cleanly through
/// `quiesce_union` instead of stranding the union.
#[test]
fn dep4_partial_overlap_sanitizer_slot_closes_over_coupled_expert_union() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::collections::BTreeSet;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use platform::DeviceId;
        use platform::driver_gate::GroupMode;

        use crate::process::control::host::EpochContext;
        use crate::process::control::sanitizer_slot::{
            SanitizerSlotAction, SanitizerSlotRegistry, SlotWaitOutcome,
        };

        let slots = Arc::new(SanitizerSlotRegistry::default());
        let mut ctx = EpochContext::default();
        ctx.sanitizer_slots = Some(Arc::clone(&slots));
        let _entered = ctx.enter();

        let (g3_entered_tx, g3_entered_rx) = crossbeam_channel::bounded(1);
        let (g3_release_tx, g3_release_rx) = crossbeam_channel::bounded(1);
        let (g0_quiesce_tx, g0_quiesce_rx) = crossbeam_channel::bounded(1);

        let base_dev = 710;
        let Dep4UnionFixture {
            route,
            workers: _workers,
            host_groups: _host_groups,
            quiesce_joins,
        } = spawn_dep4_union_route(
            background,
            vec![None, None, None, Some((g3_entered_tx, g3_release_rx))],
            vec![Some(g0_quiesce_tx), None, None, None],
            base_dev,
        );

        // Start a pre-slot batch ONLY on non-overlapping Group 3.
        let mut batch_g3 = decode(101, 2);
        batch_g3.group = GroupId(3);
        let sub_g3 = route.submit(batch_g3).expect("g3 pre-slot batch");
        g3_entered_rx.recv_timeout(LONG).expect("g3 entered");

        // Sanitizer only overlaps GPUs 0 and 1 (`GroupId(0)` and `GroupId(1)`).
        let token = slots.next_token();
        let executed = Arc::new(AtomicUsize::new(0));
        let overlap_devices = [DeviceId(base_dev), DeviceId(base_dev + 1)];
        for &dev in &overlap_devices {
            let count = Arc::clone(&executed);
            slots.register(
                dev,
                token,
                BTreeSet::from([route.id()]),
                SanitizerSlotAction::new(None, GroupMode::GraphSubmit, move || {
                    count.fetch_add(1, Ordering::AcqRel);
                    Ok(())
                }),
            );
        }

        // Call `prepare_sanitizer_slot` with ONLY the two overlapping groups `[G0, G1]`.
        let mut prepared = route
            .prepare_sanitizer_slot(&[GroupId(0), GroupId(1)], token)
            .expect("prepare partial-overlap sanitizer slot");
        g0_quiesce_rx
            .recv_timeout(LONG)
            .expect("g0 entered quiesce_union");
        let _ = g3_release_tx.send(());

        let (_cancel_tx, cancel_rx) = crossbeam_channel::bounded::<()>(1);
        prepared
            .wait_phase1(&cancel_rx)
            .expect("coupled union closure lets bystander G3 drain and reach Phase-1");
        assert!(matches!(
            sub_g3.wait_timeout(LONG),
            Some(Status::Success(_))
        ));
        assert_eq!(quiesce_joins[0].load(Ordering::Acquire), 1);
        assert_eq!(quiesce_joins[1].load(Ordering::Acquire), 1);
        assert_eq!(quiesce_joins[2].load(Ordering::Acquire), 1);
        assert_eq!(quiesce_joins[3].load(Ordering::Acquire), 0);

        slots.mark_committed(&overlap_devices, token);
        prepared.proceed();
        for &dev in &overlap_devices {
            assert!(matches!(
                slots.wait_or_take(dev, token),
                SlotWaitOutcome::Completed(Ok(()))
            ));
        }
        assert_eq!(executed.load(Ordering::Acquire), 2);

        // Serving continues cleanly across all 4 groups after partial-overlap slot.
        let mut after = decode(102, 1);
        after.group = GroupId(2);
        let sub_after = route.submit(after).expect("post-slot batch on G2");
        assert!(matches!(
            sub_after.wait_timeout(LONG),
            Some(Status::Success(_))
        ));
    })
}

/// Verifies that aborting the expert-union `HostGroup` during shutdown while a member is blocked
/// inside `Thread::sanitizer_slot -> Runner::quiesce_union` immediately fails Phase-1 and unblocks
/// both the sanitizer caller and every worker thread without hanging.
#[test]
fn dep4_sanitizer_slot_quiesce_aborts_cleanly_on_host_group_shutdown() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::collections::BTreeSet;

        use platform::DeviceId;
        use platform::driver_gate::GroupMode;

        use crate::process::control::host::EpochContext;
        use crate::process::control::sanitizer_slot::{SanitizerSlotAction, SanitizerSlotRegistry};

        let slots = Arc::new(SanitizerSlotRegistry::default());
        let mut ctx = EpochContext::default();
        ctx.sanitizer_slots = Some(Arc::clone(&slots));
        let _entered = ctx.enter();

        let (g0_entered_tx, g0_entered_rx) = crossbeam_channel::bounded(1);
        let (g0_release_tx, g0_release_rx) = crossbeam_channel::bounded(1);
        let (g3_quiesce_tx, g3_quiesce_rx) = crossbeam_channel::bounded(1);

        let base_dev = 720;
        let Dep4UnionFixture {
            route,
            workers,
            host_groups,
            quiesce_joins: _joins,
        } = spawn_dep4_union_route(
            background,
            vec![Some((g0_entered_tx, g0_release_rx)), None, None, None],
            vec![None, None, None, Some(g3_quiesce_tx)],
            base_dev,
        );

        let mut batch_g0 = decode(201, 1);
        batch_g0.group = GroupId(0);
        let _sub_g0 = route.submit(batch_g0).expect("g0 held batch");
        g0_entered_rx.recv_timeout(LONG).expect("g0 entered");

        let token = slots.next_token();
        for i in 0..4 {
            slots.register(
                DeviceId(base_dev + i),
                token,
                BTreeSet::from([route.id()]),
                SanitizerSlotAction::new(None, GroupMode::GraphSubmit, || Ok(())),
            );
        }
        let mut prepared = route
            .prepare_sanitizer_slot(&[GroupId(0), GroupId(1), GroupId(2), GroupId(3)], token)
            .expect("prepare sanitizer slot");
        g3_quiesce_rx
            .recv_timeout(LONG)
            .expect("g3 blocked inside quiesce_union");

        // Simulate orderly epoch shutdown: abort `HostGroup`, release G0's test gate, and close queues.
        for hg in &host_groups {
            hg.abort();
        }
        let _ = g0_release_tx.send(());
        for worker in &workers {
            let _ = worker.begin_close_queue();
        }

        let (_cancel_tx, cancel_rx) = crossbeam_channel::bounded::<()>(1);
        let err = prepared
            .wait_phase1(&cancel_rx)
            .expect_err("aborted host group must fail sanitizer Phase-1 promptly");
        assert!(
            err.contains("expert-union quiesce failed") || err.contains("closed"),
            "unexpected Phase-1 abort reason: {err}"
        );
        prepared.abort(err);

        for worker in &workers {
            worker.finish_close_queue();
        }
        drop(route);
        drop(workers);
    })
}

/// Peer refusals identify the global rank and distinguish a rejected batch from a fatal error.
#[test]
fn cross_host_remote_prepare_failure_preserves_rank_code_and_fatality() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::sync::atomic::Ordering;

        use crate::batch::ErrorCode;
        use crate::scheduler::{Error as SchedError, FailureSource};

        let local = ProbeCounters::default();
        let peer = ProbeCounters::default();

        // Spawn the peer worker with local watermark slot 0 and global rank 5 on peer node 1 to verify
        // exact offending global worker rank attribution travels across the peer wire protocol rather
        // than colliding with head rank 0 or collapsing to peer base rank 1.
        let peer_wm = Watermark::new(GROUP, 1, Vec::new());
        let peer_worker =
            spawn_probe_worker_with_global_rank(background, Arc::clone(&peer_wm), 0, 5, &peer);
        let (remote, upstream, _peer_route) = connect_peer(1, 29, peer_wm, vec![peer_worker]);

        let head_wm = Watermark::new(GROUP, 2, Vec::new());
        let local_worker = spawn_probe_worker_with(background, Arc::clone(&head_wm), 0, &local);
        let head_route = Arc::new(
            Route::new(
                vec![head_wm],
                vec![local_worker],
                vec![(vec![GROUP], Arc::clone(&remote))],
            )
            .expect("head route"),
        );

        let (inbox, messages) = crossbeam_channel::unbounded();
        let groups =
            WorkerExecutor::new(Arc::clone(&head_route), &[GROUP], inbox).expect("executor");

        // 1. Remote non-fatal `Error::Invalid` on peer rank 5.
        peer.fail_prepare_once.store(true, Ordering::Release);
        groups.submit(decode(1, 1));
        let first = messages.recv_timeout(LONG).expect("batch 1 outcome");
        match first {
            Message::Output(batch, Err(SchedError::Batch(failure))) => {
                assert_eq!(batch.id, BatchId(1));
                assert_eq!(failure.source, FailureSource::Rank(5));
                assert_eq!(failure.code, ErrorCode::InputError);
                assert!(
                    !failure.fatal,
                    "recoverable prepare refusal must not be fatal"
                );
            }
            other => {
                panic!("expected structured non-fatal BatchFailure from rank 5, got {other:?}")
            }
        }
        assert_eq!(local.collective_entries.load(Ordering::Acquire), 0);
        assert_eq!(peer.collective_entries.load(Ordering::Acquire), 0);

        // Next healthy batch still executes cleanly across both hosts.
        groups.submit(decode(2, 1));
        let second = messages.recv_timeout(LONG).expect("batch 2 outcome");
        assert!(
            matches!(&second, Message::Output(batch, Ok(_)) if batch.id == BatchId(2)),
            "expected batch 2 success, got {second:?}"
        );
        assert_eq!(local.collective_entries.load(Ordering::Acquire), 1);
        assert_eq!(peer.collective_entries.load(Ordering::Acquire), 1);

        // 2. Remote fatal `Error::Invariant` on peer rank 5.
        peer.fail_prepare_fatal_once.store(true, Ordering::Release);
        groups.submit(decode(3, 1));
        let third = messages.recv_timeout(LONG).expect("batch 3 outcome");
        match third {
            Message::Output(batch, Err(SchedError::Batch(failure))) => {
                assert_eq!(batch.id, BatchId(3));
                assert_eq!(failure.source, FailureSource::Rank(5));
                assert_eq!(failure.code, ErrorCode::InvariantViolation);
                assert!(failure.fatal, "remote invariant violation must stay fatal");
            }
            other => panic!("expected structured fatal BatchFailure from rank 5, got {other:?}"),
        }

        drop(groups);
        remote.close();
        upstream.close();
    })
}
