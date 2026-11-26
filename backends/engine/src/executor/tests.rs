//! A scheduler's executor over workers with no device: a worker group of one or two ranks, each
//! a worker over a runner that holds no model. The tests read what reaches the
//! scheduler's channel.

use std::borrow::Cow;
use std::sync::{Arc, Mutex};

use crate::batch::{Batch, BatchId, BatchOutput, CallOutput, CallStatus, Columns, Shape};
use crate::executor::Route;
use crate::memory::tables::{BlockCopy, BlockTables};
use crate::runner::buckets::Bucket;
use crate::runner::graphs::Graphs;
use crate::runner::step::Scratch;
use crate::runner::{Forward, Runner};
use crate::worker::Sequences;
use crate::worker::completion::Status;
use crossbeam_channel::{Receiver, Sender, TryRecvError};
use proto::request::RequestId;
use service::lock;
use storage::Key;
use storage::runtime::{self, Completion, GroupId, Medium, OwnerId, Request};
use tensor::Tensor;

use super::{Shadow, WorkerExecutor};
use crate::executor::Executor as _;
use crate::scheduler::Message;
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

/// A decode runner that holds no device and no model: every call of a batch samples the batch's
/// number, a copy is issued with the batch, and the batches it prepares paired forwards for are
/// recorded, with its rank. It refuses the paired forward of a batch of the rows its `behaviour`
/// names, and forms its `behaviour`'s synthetic sequences.
struct Stub {
    functions: Vec<String>,
    graphs: Graphs,
    rank: usize,
    shadowed: Arc<Mutex<Vec<u64>>>,
    behaviour: Behaviour,
}

/// What a rank's [`Stub`] does beside serving: the rows of the batches whose paired forward it
/// refuses.
#[derive(Clone, Default)]
pub(crate) struct Behaviour {
    pub(crate) refused_rows: Option<u32>,
    /// What the rank's paired forwards may take of a scratch page set, when it was lent one.
    pub(crate) scratch: Option<Scratch>,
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
}

impl Runner for Stub {
    fn functions(&self) -> &[String] {
        &self.functions
    }

    fn capturer(&self, graphs: Graphs) -> crate::worker::Result<Box<dyn Forward>> {
        Ok(Box::new(crate::runner::HostForward::new(graphs)))
    }

    fn prepare_inputs(&mut self, batch: &Batch, _: &BlockTables) -> crate::worker::Result<Bucket> {
        Ok(Bucket::decode(batch.shape.rows, batch.shape.mode.greedy))
    }

    fn scratch(&self) -> Option<Scratch> {
        self.behaviour.scratch
    }

    fn snapshot_shadow(
        &mut self,
        batch: &Batch,
        _: &BlockTables,
    ) -> crate::worker::Result<crate::runner::Snapshot> {
        if self.behaviour.refused_rows == Some(batch.shape.rows) {
            return Err(crate::worker::Error::Unsupported(format!(
                "rank {} computes no paired forward of {} rows",
                self.rank, batch.shape.rows
            )));
        }
        lock(&self.shadowed).push(batch.id.0);
        // A stub holds no device to compute a paired forward on: its snapshot computes none of
        // the batch's calls.
        Ok(crate::runner::Snapshot::Unpaired {
            bucket: Bucket::decode(batch.shape.rows, batch.shape.mode.greedy),
            reason: "a stub computes no paired forward".to_owned(),
        })
    }

    fn execute(&mut self, batch: &Batch, _: &BlockTables) -> crate::worker::Result<BatchOutput> {
        if batch.id.0 == FAILING {
            return Err(crate::worker::Error::Invalid(
                "the runner fails this batch".to_owned(),
            ));
        }

        Ok(BatchOutput {
            calls: batch.requests.iter().map(|_| sampled(batch.id.0)).collect(),
            ..BatchOutput::default()
        })
    }

    fn copy(&mut self, _: &[BlockCopy]) -> crate::worker::Result<()> {
        Ok(())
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

/// A node's `ranks` ranks of `GROUP` serving generation 1, each a worker over one
/// [`Responding`] that records the batches it prepares paired forwards for into `shadowed`, and
/// the route over them.
pub(crate) fn node(
    ranks: usize,
    shadowed: &Arc<Mutex<Vec<u64>>>,
) -> (Arc<Route>, Vec<Arc<crate::worker::Worker>>) {
    behaving(ranks, shadowed, |_| Behaviour::default())
}

/// [`node`], each rank's runner doing what `behaviour` gives for its rank.
pub(crate) fn behaving(
    ranks: usize,
    shadowed: &Arc<Mutex<Vec<u64>>>,
    behaviour: impl Fn(usize) -> Behaviour,
) -> (Arc<Route>, Vec<Arc<crate::worker::Worker>>) {
    let kernels = Arc::new(crate::modules::kernels::generation(1));
    let sequences = Sequences::new(GROUP, ranks, Vec::new());

    let workers: Vec<Arc<crate::worker::Worker>> = (0..ranks)
        .map(|rank| {
            let runner = Stub {
                functions: vec!["decode".to_owned()],
                graphs: Graphs::meta(Arc::clone(&kernels), 0),
                rank,
                shadowed: Arc::clone(shadowed),
                behaviour: behaviour(rank),
            };
            let worker = crate::worker::Worker::spawn(
                None,
                vec![Box::new(runner)],
                Arc::clone(&kernels),
                // One unit of each region is 64 bytes: the tests move no bytes.
                BlockTables::new(GROUP, &[(DEVICE, 64), (HOST, 64)], &[0; 2]),
                Arc::clone(&sequences),
                rank,
            );
            Arc::new(worker.unwrap())
        })
        .collect();

    let route = Route::new(vec![sequences], workers.clone(), Vec::new()).unwrap();
    (Arc::new(route), workers)
}

/// The executor of a scheduler of `GROUP` over `route`, with the shadow pass `shadow`,
/// and the scheduler's channel.
fn groups(route: &Arc<Route>, shadow: &Arc<Mutex<Shadow>>) -> (WorkerExecutor, Receiver<Message>) {
    let (inbox, messages) = crossbeam_channel::unbounded();
    let groups =
        WorkerExecutor::new(Arc::clone(route), &[GROUP], inbox, Arc::clone(shadow)).unwrap();
    (groups, messages)
}

/// The executor of a scheduler of `GROUP` over `ranks` new ranks, with no shadow pass
/// open, and the scheduler's channel.
fn served(ranks: usize) -> (WorkerExecutor, Receiver<Message>) {
    let (route, _) = node(ranks, &Arc::default());
    groups(&route, &Arc::default())
}

/// Everything the scheduler is ever sent: the executor is dropped, so its waiters have sent all
/// they will.
fn sent(groups: WorkerExecutor, messages: &Receiver<Message>) -> Vec<Message> {
    drop(groups);
    messages.try_iter().collect()
}

/// Batch `id` of `GROUP`: a greedy decode of `rows` requests.
pub(crate) fn decode(id: u64, rows: u32) -> Batch {
    Batch {
        id: BatchId(id),
        group: GROUP,
        function: Cow::Borrowed("decode"),
        kernels: 1,
        schedule: 1,
        revision: 0,
        copy_budget: proto::config::DEFAULT_COPY_BUDGET,
        shape: Shape::decode(rows, true),
        requests: (0..u64::from(rows))
            .map(|row| RequestId(100 * id + row))
            .collect(),
        columns: Columns::default(),
        media: Vec::new(),
        new_slots: Vec::new(),
    }
}

/// Batch `id` of `GROUP`: a greedy decode of a request per entry of `keys`, row `r` on slot `r`
/// reading `keys[r]` keys of pages of 16 tokens.
fn decode_reading(id: u64, keys: &[i32]) -> Batch {
    let rows = keys.len();
    let mut batch = decode(id, rows as u32);
    batch.columns = Columns {
        rows: crate::batch::Rows {
            calls: (0..rows as u32)
                .map(|row| crate::batch::Row {
                    slot: row,
                    function: Cow::Borrowed("decode"),
                    cache_group: 0,
                    rows: row..row + 1,
                })
                .collect(),
            positions: keys.iter().map(|keys| keys - 1).collect(),
            cache_positions: keys.iter().map(|keys| keys - 1).collect(),
            seq_lens: keys.to_vec(),
            query_offsets: (0..=rows as i32).collect(),
            logits_rows: (0..rows as i32).collect(),
        },
        page_size: 16,
        ..Columns::default()
    };
    batch
}

/// Batch `id` of `GROUP`: a greedy prompt of `rows` requests, one token each, of the function the
/// runners serve. A prompt continues no request's progress, so it is not a progress batch.
fn prompt(id: u64, rows: u32) -> Batch {
    Batch {
        shape: Shape::step("decode", crate::batch::StepMode::PREFILL_GREEDY, rows, rows),
        ..decode(id, rows)
    }
}

/// Host batch `id` of `function` on `group`: one row of one request, which names no rank and reads
/// one result and writes another.
pub(crate) fn host_batch(id: u64, group: GroupId, function: &'static str, dealt: bool) -> Batch {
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
        image: None,
        results: vec![0, 1],
        reads: 1,
        record: None,
        call: 0,
        calls: 0,
    };
    Batch {
        id: BatchId(id),
        group,
        function: Cow::Borrowed(function),
        kernels: 1,
        schedule: 1,
        revision: 0,
        copy_budget: proto::config::DEFAULT_COPY_BUDGET,
        shape: Shape::host(function, 1, dealt),
        requests: vec![row.request],
        columns: Columns::default(),
        media: vec![row],
        new_slots: Vec::new(),
    }
}

/// Holds `rank` inside a control operation until the returned sender is dropped; returns once
/// the operation is in flight.
fn hold(rank: &crate::worker::Worker) -> Sender<()> {
    let (entered, in_flight) = crossbeam_channel::bounded(1);
    let (release, released) = crossbeam_channel::bounded::<()>(1);

    rank.control(
        "holding the rank",
        Box::new(move |_| {
            entered.send(()).unwrap();
            let _ = released.recv();
            Ok(())
        }),
    )
    .unwrap();
    in_flight.recv_timeout(LONG).unwrap();
    release
}

#[test]
fn every_batch_s_output_reaches_the_scheduler_once_as_output() {
    let (groups, messages) = served(2);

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
}

#[test]
fn a_stamped_request_returns_as_submit_with_the_last_batch_its_group_launched() {
    let (groups, messages) = served(2);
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
        2,
        runtime::RequestId(1),
        Some(attach),
        Completion::Attached { slot: 2 },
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
    groups.map(GROUP, 2, runtime::RequestId(2), Some(grow), place);

    groups.submit(decode(1, 1));
    groups.stamp(GROUP, vec![release(Vec::new())]);

    let sent = sent(groups, &messages);
    let [Message::Output(batch, Ok(_)), Message::Submit(stamped)] = sent.as_slice() else {
        panic!("the batch's output, then the stamped release: {sent:?}");
    };
    assert_eq!(batch.id, BatchId(1));

    // The group's first batch is number 1, and it was launched when the release was applied.
    assert_eq!(stamped, &[release(vec![(GROUP, 1)])]);
}

#[test]
fn a_copy_s_finish_arrives_just_before_the_output_of_the_batch_that_ran_it() {
    let (groups, messages) = served(2);

    // A store of a device block to the host, which every rank runs.
    let store = Request::Store {
        group: GROUP,
        keys: vec![Key([4; 32])],
        tier: Medium::Host,
    };
    let copy = Completion::Copy {
        group: GROUP,
        keys: vec![Key([4; 32])],
        from: vec![page((DEVICE, 7, 1))],
        to: vec![page((HOST, 3, 1))],
        encodings: None,
        parts: Vec::new(),
    };
    groups.map(GROUP, 0, runtime::RequestId(10), Some(store), copy);
    groups.submit(decode(1, 1));
    groups.submit(decode(2, 1));

    let sent = sent(groups, &messages);
    let [
        Message::Submit(finished),
        Message::Output(first, Ok(_)),
        Message::Output(second, Ok(_)),
    ] = sent.as_slice()
    else {
        panic!("the copy's `Finish`, the first batch's output, the second's output: {sent:?}");
    };
    assert_eq!((first.id, second.id), (BatchId(1), BatchId(2)));

    // The copy ran with batch 1 on both ranks, and batch 1 is the group's stamp of its `Finish`.
    let finish = Request::Finish {
        copy: runtime::RequestId(10),
        ok: true,
        after: vec![(GROUP, 1)],
    };
    assert_eq!(finished, &[finish]);
}

#[test]
fn a_failed_map_reaches_the_scheduler_as_failed_in_its_place_among_the_groups_jobs() {
    let (groups, messages) = served(2);

    // An `Attached` mapped under another slot than the one it states, which the tables refuse.
    let attach = Request::Attach {
        owner: OwnerId(1),
        group: GROUP,
    };
    groups.submit(decode(1, 1));
    groups.map(
        GROUP,
        2,
        runtime::RequestId(7),
        Some(attach),
        Completion::Attached { slot: 5 },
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
}

#[test]
fn a_shadow_pass_shadows_each_shape_once_and_responds_once_its_shadow_batches_ended() {
    let shadowed = Arc::default();
    let shadow = Arc::default();
    let (route, ranks) = node(1, &shadowed);
    let (groups, messages) = groups(&route, &shadow);

    // Generation 2 is prepared beside the serving one.
    let prepared = ranks[0]
        .prepare(Arc::new(crate::modules::kernels::generation(2)), compared())
        .unwrap();
    assert!(matches!(
        prepared.wait_timeout(LONG),
        Some(Status::Success(_))
    ));

    // The rank is held so that no shadow batch ends before the last batch is passed: batch 2
    // has the shape batch 1 has, and batch 3 of another shape is not shadowed while the group's
    // shadow batch 1 is in flight, its ranks computing one paired forward at a time.
    let (reply, replied) = crossbeam_channel::bounded(1);
    lock(&shadow).open(2, reply);
    let release = hold(&ranks[0]);
    groups.submit(decode(1, 1));
    groups.submit(decode(2, 1));
    groups.submit(decode(3, 2));
    drop(release);

    assert!(matches!(replied.recv_timeout(LONG), Ok(Ok(()))));
    assert_eq!(*lock(&shadowed), [1]);

    // The pass closed with its response: a batch of a new shape is not shadowed.
    groups.submit(decode(4, 4));

    // A pass of a generation the rank does not prepare fails with the rank's refusal.
    let (reply, replied) = crossbeam_channel::bounded(1);
    lock(&shadow).open(9, reply);
    groups.submit(decode(5, 1));
    let failure = replied.recv_timeout(LONG).unwrap().unwrap_err().to_string();
    assert!(failure.contains("generation 9"), "{failure}");

    // Every batch's output arrived once, shadowed or not.
    let outputs: Vec<u64> = sent(groups, &messages)
        .iter()
        .map(|message| match message {
            Message::Output(batch, Ok(_)) => batch.id.0,
            other => panic!("only outputs are sent: {other:?}"),
        })
        .collect();
    assert_eq!(outputs, [1, 2, 3, 4, 5]);
    assert_eq!(*lock(&shadowed), [1]);
}

/// Generation 2 of other kernel sources whose paired forwards compare the stubs' function.
fn compared() -> crate::worker::Change {
    crate::worker::Change::Sources(Arc::new(crate::worker::Sources {
        replaced: std::collections::BTreeMap::new(),
        compared: vec!["decode".to_owned()],
    }))
}

/// Rank 0 of `ranks` with generation 2 prepared beside the serving one.
fn prepared(ranks: &[Arc<crate::worker::Worker>]) {
    let prepared = ranks[0]
        .prepare(Arc::new(crate::modules::kernels::generation(2)), compared())
        .unwrap();
    assert!(matches!(
        prepared.wait_timeout(LONG),
        Some(Status::Success(_))
    ));
}

/// Submits prompt `id`, of a shape the open pass has shadowed, and returns once its output
/// arrived and every shadow batch handed before it has ended. The group's waiter reports its
/// jobs in order, but a shadow batch ends on the group's own shadow thread, beside the batches
/// after it (`WorkerExecutor::new`): the output alone does not say that the shadow batches
/// before it ended, so the pass's groups are waited for until none is busy.
fn settled(
    groups: &WorkerExecutor,
    messages: &Receiver<Message>,
    shadow: &Mutex<Shadow>,
    id: u64,
) {
    groups.submit(prompt(id, 1));
    loop {
        match messages.recv_timeout(LONG).unwrap() {
            Message::Output(batch, Ok(_)) if batch.id.0 == id => break,
            Message::Output(_, Ok(_)) => {}
            other => panic!("only outputs are sent: {other:?}"),
        }
    }

    let deadline = std::time::Instant::now() + LONG;
    while !lock(shadow).busy.is_empty() {
        assert!(
            std::time::Instant::now() < deadline,
            "a shadow batch did not end"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// A pass of a scheduler that forms decodes stays open past a prompt it shadowed, however long
/// after the prompt's shadow batch ended, and closes once it paired a decode: the comparison
/// covers the steps the scheduler serves most, whatever batch came first.
#[test]
fn a_pass_of_a_decoding_scheduler_closes_once_a_progress_batch_it_shadowed_ended() {
    let shadowed = Arc::default();
    let shadow = Arc::default();
    let (route, ranks) = node(1, &shadowed);
    let (groups, messages) = groups(&route, &shadow);
    prepared(&ranks);

    // The scheduler has decoded before the pass opens.
    groups.submit(decode(1, 1));

    let (reply, replied) = crossbeam_channel::bounded(1);
    lock(&shadow).open(2, reply);
    groups.submit(prompt(2, 1));
    settled(&groups, &messages, &shadow, 3);
    assert!(
        matches!(replied.try_recv(), Err(TryRecvError::Empty)),
        "the pass closed on a prompt alone"
    );

    groups.submit(decode(4, 1));
    assert!(matches!(replied.recv_timeout(LONG), Ok(Ok(()))));
    assert_eq!(*lock(&shadowed), [2, 4]);
}

/// A pass shadows only a batch whose paired forward computes some of its calls: a decode whose
/// first request's context alone outgrows the scratch page set's context pages is served with no
/// shadow job and leaves the pass open, and the next decode whose first request fits is
/// shadowed, its paired forward computing its leading calls, and closes the pass.
#[test]
fn a_pass_shadows_no_batch_whose_first_call_outgrows_the_scratch_page_set() {
    let shadowed = Arc::default();
    let (route, ranks) = behaving(1, &shadowed, |_| Behaviour {
        scratch: Some(Scratch {
            pages: 4,
            page_size: 16,
            ahead: 0,
        }),
        ..Behaviour::default()
    });
    let scratch = std::collections::HashMap::from([(GROUP, route.scratch(GROUP).unwrap())]);
    let shadow = Arc::new(Mutex::new(Shadow::over(vec![GROUP], scratch)));
    let (groups, messages) = groups(&route, &shadow);
    prepared(&ranks);

    let (reply, replied) = crossbeam_channel::bounded(1);
    lock(&shadow).open(2, reply);

    // 100 keys take 7 pages of 16 tokens, past the 4 the set keeps for contexts.
    groups.submit(decode_reading(1, &[100, 10]));
    settled(&groups, &messages, &shadow, 2);
    assert!(
        matches!(replied.try_recv(), Err(TryRecvError::Empty)),
        "the pass closed on a decode it could not pair"
    );

    // The first request's 40 keys take 3 pages; the second's do not fit beside them.
    groups.submit(decode_reading(3, &[40, 100]));
    assert!(matches!(replied.recv_timeout(LONG), Ok(Ok(()))));
    assert_eq!(*lock(&shadowed), [3]);
}

/// A pass shadows no batch of a shape whose paired forward reached no changed call
/// (`Worker::barren`): such a forward launches the same calls whatever the batch, so it would
/// compare nothing again. The pass stays open over it and shadows the next batch of another
/// shape, and a pass that has seen only barren batches has shadowed nothing.
#[test]
fn a_pass_shadows_no_batch_of_a_shape_that_compared_nothing() {
    let mut shadow = Shadow::over(vec![GROUP], std::collections::HashMap::new());
    let (reply, replied) = crossbeam_channel::bounded(1);
    shadow.open(2, reply);
    let barren = |shape: &Shape| *shape == Shape::decode(4, true);

    assert!(shadow.shadow(&decode(1, 4), &barren).is_none());
    assert!(shadow.shadow(&decode(2, 4), &barren).is_none());
    assert!(!shadow.started(), "the pass shadowed a barren batch");
    assert!(matches!(replied.try_recv(), Err(TryRecvError::Empty)));

    let (pass, paired) = shadow
        .shadow(&decode(3, 2), &barren)
        .expect("a decode of another shape is shadowed");
    assert_eq!((pass, paired.id.0, paired.kernels), (1, 3, 2));
}

/// A pass ends for a scheduler that forms no progress batch while it is open: on a prompt's
/// shadow batch for a scheduler that has never decoded, and once closed on the prompts it
/// shadowed for one that has, as the control thread does at its bound. A pass that shadowed
/// nothing is not closed by it.
#[test]
fn a_pass_with_no_progress_batch_closes_on_its_prompts() {
    let shadowed = Arc::default();
    let shadow = Arc::default();
    let (route, ranks) = node(1, &shadowed);
    let (groups, messages) = groups(&route, &shadow);
    prepared(&ranks);

    // A scheduler that has never handed a decode: its pass closes on a prompt.
    let (reply, replied) = crossbeam_channel::bounded(1);
    lock(&shadow).open(2, reply);
    groups.submit(prompt(1, 1));
    assert!(matches!(replied.recv_timeout(LONG), Ok(Ok(()))));

    // Once it decoded, a pass that shadowed nothing stays open when closed.
    groups.submit(decode(2, 1));
    let (reply, replied) = crossbeam_channel::bounded(1);
    lock(&shadow).open(2, reply);
    lock(&shadow).close();
    assert!(
        matches!(replied.try_recv(), Err(TryRecvError::Empty)),
        "a pass that shadowed nothing responded"
    );

    // Its prompts' shadow batches ended, and no decode came: closing it responds.
    groups.submit(prompt(3, 1));
    settled(&groups, &messages, &shadow, 4);
    assert!(matches!(replied.try_recv(), Err(TryRecvError::Empty)));
    lock(&shadow).close();
    assert!(matches!(replied.try_recv(), Ok(Ok(()))));
    assert_eq!(*lock(&shadowed), [1, 3]);
}

/// The paired forward of a shadow batch that one rank of the group fails, as a comparison of an
/// update that refuses its candidate does, refuses the update alone: the pass responds with that
/// rank's failure, and the batch it shadows, and every batch after it, is served on every rank
/// and reaches the scheduler with its output, as if no update were prepared.
#[test]
fn a_paired_forward_a_rank_fails_refuses_the_update_and_its_batch_is_served() {
    let shadowed = Arc::default();
    let shadow = Arc::default();
    let (route, ranks) = behaving(2, &shadowed, |rank| Behaviour {
        refused_rows: (rank == 1).then_some(2),
        ..Behaviour::default()
    });
    let (groups, messages) = groups(&route, &shadow);
    for rank in &ranks {
        let prepared = rank
            .prepare(Arc::new(crate::modules::kernels::generation(2)), compared())
            .unwrap();
        assert!(matches!(
            prepared.wait_timeout(LONG),
            Some(Status::Success(_))
        ));
    }

    // A decode's shadow batch computes before the batch, on the state the batch finds: rank 1
    // fails it, rank 0 pairs it.
    let (reply, replied) = crossbeam_channel::bounded(1);
    lock(&shadow).open(2, reply);
    groups.submit(decode(1, 2));
    let failure = replied.recv_timeout(LONG).unwrap().unwrap_err().to_string();
    assert!(
        failure.contains("rank 1 computes no paired forward"),
        "{failure}"
    );
    lock(&shadow).end();
    groups.submit(decode(2, 2));

    // Every call of both batches was served by both ranks, each sampling its batch's number.
    let outputs: Vec<(u64, Vec<Vec<u32>>)> = sent(groups, &messages)
        .into_iter()
        .map(|message| match message {
            Message::Output(batch, Ok(output)) => (
                batch.id.0,
                output.calls.into_iter().map(|call| call.tokens).collect(),
            ),
            other => panic!("only outputs are sent: {other:?}"),
        })
        .collect();
    assert_eq!(
        outputs,
        [(1, vec![vec![1], vec![1]]), (2, vec![vec![2], vec![2]])]
    );
    assert_eq!(*lock(&shadowed), [1]);
}

/// A peer's process none of whose ranks serves a video encode round takes the round's number
/// and passes it: ranks of other processes decoded its units. Host work the scheduler node
/// passed it to run once is refused, as nothing here runs it.
#[test]
fn a_peer_passes_a_video_encode_its_ranks_do_not_serve_and_refuses_host_work_it_must_run() {
    let (route, _) = node(1, &Arc::default());

    let encode = host_batch(1, GROUP, "video_encode", true);
    let submission = route.run(1, encode, false, false).unwrap();
    let Some(Status::Success((output, _))) = submission.wait_timeout(LONG) else {
        panic!("the encode was not passed");
    };
    assert!(output.calls.is_empty());
    assert_eq!(route.completed(GROUP).unwrap(), 1);

    let track = host_batch(2, GROUP, "audio_encode", false);
    assert!(route.run(2, track, false, false).is_err());
}
