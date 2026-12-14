//! The in-process buffer pool: the Storage Server's [`BufferPool`] behind real queue pairs,
//! driven on the test's thread.
//!
//! [`InProcessPool::open`] opens an engine epoch's session as the Storage Server does: the pool
//! admits the layout, and each scheduler gets a queue pair whose registers hold the `completed`
//! word of each of its groups, in the order the scheduler lists them. The engine's
//! end of each queue pair is returned for its scheduler. Each [`InProcessPool::turn`] is one turn
//! of the server's thread:
//!
//! 1. each group's `completed` word is written from its [`FakeExecutor`]'s ended batches, as the
//!    workers write it, and read back into the pool;
//! 2. the requests of each submission queue are taken in order;
//! 3. the tasks the pool started run to their end: a transfer copies the owner's blocks, a
//!    prefetch brings the leading keys the remote store holds ([`InProcessPool::store_remote`]), a put to
//!    the remote store is acknowledged key by key;
//! 4. the pool is told the host's monotonic clock ([`runtime::monotonic_nanos`]), which a
//!    task's deadline is stated in;
//! 5. the completions that are due are written, in order, as far as each completion queue has
//!    room, the rest staying in order for the next turn.
//!
//! As the Storage Server does, the pool's questions to a queue pair's allocator and the moves it
//! asks for are written under request number 0 (`Completion::Upcall`, `Completion::Move`), and
//! their tokens are held until the scheduler's reply (`Request::Reply`, `Request::Moved`)
//! consumes one: a reply is an input of the pool, never a request it responds to, and a reply
//! that names no token held for its queue pair is dropped. Places freed reach the allocator as
//! `Completion::Freed`, under number 0 too.
//!
//! The fake executor of each queue pair is told each request the pool takes and each completion
//! it writes, which is how it checks what the scheduler hands it ([`crate::executor`]).
//!
//! The knobs: completions delayed by a number of turns, reordered, withheld until released; the
//! pool stopped, so that it takes nothing, writes nothing and a submission queue fills; tasks
//! that fail; requests refused for a cause the case names; clones answered short of room. The
//! records: every request taken and every completion written, in order.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::Ordering;

use storage::queue::Lane;
use storage::runtime::{self, Cause, Completion, GroupId, Open, Opened, Registers, Request};
use storage::{Key, QueuePair, ServerSettings};
use storage_server::buffer_pool::{
    self, Allocate, BufferPool, ClientId, Input, Machine, Migrate, Move, Output, QueueId,
};

use crate::executor::FakeExecutor;

/// Which completions to withhold, by the request each responses.
type Withhold = Box<dyn Fn(&Request, &Completion) -> bool>;

/// Which requests to refuse, and the cause each is refused for.
type Refuse = Box<dyn Fn(&Request) -> Option<Cause>>;

/// Which clones to answer `Shortage`.
type Short = Box<dyn Fn(&Request) -> bool>;

/// A question the pool asked a queue pair's allocator, held until its answer.
enum Question {
    Allocate(Allocate),
    Migrate(Migrate),
}

/// A completion produced and not yet written: due at a turn, or withheld until released.
struct Delayed {
    queue: QueueId,
    lane: Lane,
    id: runtime::RequestId,
    completion: Completion,
    due: u64,
    withheld: bool,
}

/// Priority lane index (`0` = [`Lane::Hot`], `1` = [`Lane::Cold`]).
const fn lane_index(lane: Lane) -> usize {
    match lane {
        Lane::Hot => 0,
        Lane::Cold => 1,
    }
}

/// Per-request tracking record for translating between per-lane engine wire `RequestId`s and
/// strictly monotonic `BufferPool` internal `RequestId`s, mirroring `storage-server`.
struct InFlight {
    lane: Lane,
    engine_id: runtime::RequestId,
    remaining: usize,
    finish_copy: Option<u64>,
}

/// The buffer pool's end of one scheduler's queue pair.
struct Served {
    queue: QueueId,
    pair: QueuePair,
    executor: FakeExecutor,
    /// Per group of the scheduler, its id, the register of its `completed` word and the value
    /// the pool was last given.
    completed: Vec<(GroupId, usize, u64)>,
    /// Highest engine wire `RequestId` accepted on each submission lane (`[Hot, Cold]`) for v4
    /// R1 per-lane strict monotonicity enforcement.
    last_engine_id: [u64; 2],
    /// Next strictly monotonic `BufferPool` internal `RequestId` synthesized across both lanes so
    /// hot-lane preemption of earlier-numbered cold requests never triggers false `Cause::Request`.
    next_pool_id: u64,
    /// In-flight requests indexed by synthesized `BufferPool` `RequestId`, preserving original
    /// submission lane and engine wire `RequestId` for symmetric lane completion routing.
    in_flight: BTreeMap<u64, InFlight>,
    /// Active copy requests indexed by engine wire `RequestId` -> synthesized `BufferPool`
    /// `RequestId` so `Request::Finish { copy }` translates accurately back to `BufferPool`.
    active_copies: BTreeMap<u64, u64>,
    /// Completion records that found no room on [`Lane::Hot`], in order.
    pending_hot: VecDeque<Vec<u8>>,
    /// Completion records that found no room on [`Lane::Cold`], in order.
    pending_cold: VecDeque<Vec<u8>>,
}

/// A deployment's buffer pool, served on the test's thread.
pub struct InProcessPool {
    pool: BufferPool,
    ring_bytes: usize,
    queues: Vec<Served>,
    next_client: ClientId,
    turns: u64,

    delay: u64,
    reorder: bool,
    withhold: Option<Withhold>,
    refuse: Option<Refuse>,
    short: Option<Short>,
    stopped: bool,
    fail_tasks: bool,
    /// The keys the remote store holds, with the tokens of each.
    remote: HashMap<Key, u16>,

    /// The tokens of the questions and of the moves no reply consumed yet, by queue pair and
    /// number.
    questions: HashMap<(QueueId, u64), Question>,
    moves: HashMap<(QueueId, u64), Move>,

    requests: HashMap<(QueueId, u64), Request>,
    taken: Vec<(QueueId, runtime::RequestId, Request)>,
    written: Vec<(QueueId, runtime::RequestId, Completion)>,
    delayed: Vec<Delayed>,
}

impl InProcessPool {
    /// A buffer pool with no session, whose queue pairs' rings each hold `ring_bytes` (a power of
    /// two of at least 64; the Storage Server's are 4 MiB). Its transfers and puts are bounded as
    /// a Storage Server of the default settings bounds them; their tasks end within the turn that
    /// starts them, long before.
    pub fn new(ring_bytes: usize) -> Self {
        Self {
            pool: BufferPool::new(buffer_pool::limits(&ServerSettings::default())),
            ring_bytes,
            queues: Vec::new(),
            next_client: 1,
            turns: 0,
            delay: 0,
            reorder: false,
            withhold: None,
            refuse: None,
            short: None,
            stopped: false,
            fail_tasks: false,
            remote: HashMap::new(),
            questions: HashMap::new(),
            moves: HashMap::new(),
            requests: HashMap::new(),
            taken: Vec::new(),
            written: Vec::new(),
            delayed: Vec::new(),
        }
    }

    /// Opens the session of an engine epoch's `layout`, with the fake executor of each of its
    /// schedulers, in the order of `layout.schedulers`. Returns the response to `Open` and the
    /// engine's end of each scheduler's queue pair.
    ///
    /// # Errors
    ///
    /// The pool's refusal of the layout, an executor missing or extra, or a queue pair that
    /// cannot be made; nothing is opened then.
    pub fn open(
        &mut self,
        layout: &Open,
        executors: Vec<FakeExecutor>,
    ) -> Result<(Opened, Vec<QueuePair>), String> {
        if executors.len() != layout.schedulers.len() {
            return Err(format!(
                "{} executors for {} schedulers",
                executors.len(),
                layout.schedulers.len()
            ));
        }
        // The version of the buffer pool's interface the session speaks, agreed as the Storage
        // Server agrees it and stated in the response.
        let version = layout.agree(runtime::VERSIONS)?;
        let client = self.next_client;
        let regions = match self.step_pool(Input::Admit {
            client,
            open: layout.clone(),
        }) {
            Some(Output::Admitted(res)) => res?,
            other => unreachable!("Admit always responds with Admitted, got {other:?}"),
        };
        self.next_client += 1;

        let made = self.queue_pairs(client, layout, executors);
        let (served, ends, registers) = match made {
            Ok(made) => made,
            Err(error) => {
                let _ = self.step_pool(Input::Close {
                    client,
                    budget: usize::MAX,
                });
                return Err(format!("a queue pair cannot be made: {error}"));
            }
        };
        self.queues.extend(served);
        // Each region's segment table and numbering, as the Storage Server responds to them.
        let segments = regions
            .iter()
            .map(|(number, _)| self.pool.segments_of(*number))
            .collect();
        let limits = regions
            .iter()
            .map(|(number, _)| self.pool.limit_of(*number))
            .collect();
        Ok((
            Opened {
                regions,
                segments,
                limits,
                registers,
                session: client,
                version: Some(version),
                // A Storage Server's default `storage_config.handoff_transports`.
                transports: ServerSettings::default()
                    .handoff_transports
                    .into_iter()
                    .map(runtime::transport_code)
                    .collect(),
            },
            ends,
        ))
    }

    /// One queue pair per scheduler of `layout`, laid out as the Storage Server lays them out.
    fn queue_pairs(
        &self,
        client: ClientId,
        layout: &Open,
        executors: Vec<FakeExecutor>,
    ) -> storage::Result<(Vec<Served>, Vec<QueuePair>, Vec<Registers>)> {
        let (mut served, mut ends, mut registers) = (Vec::new(), Vec::new(), Vec::new());
        for (index, (groups, executor)) in layout.schedulers.iter().zip(executors).enumerate() {
            let completed: Vec<u32> = (0..groups.len() as u32).collect();
            let pair = QueuePair::create(self.ring_bytes, groups.len())?;
            ends.push(QueuePair::open(pair.duplicate()?, true)?);
            served.push(Served {
                queue: (client, index as u16),
                pair,
                executor,
                completed: groups
                    .iter()
                    .zip(0..)
                    .map(|(group, at)| (*group, at, 0))
                    .collect(),
                last_engine_id: [0, 0],
                next_pool_id: 1,
                in_flight: BTreeMap::new(),
                active_copies: BTreeMap::new(),
                pending_hot: VecDeque::new(),
                pending_cold: VecDeque::new(),
            });
            registers.push(Registers { completed });
        }
        Ok((served, ends, registers))
    }

    /// Drives the underlying `BufferPool` strictly through its verified [`Machine::take`] entry
    /// and returns any synchronous control response queued by that step.
    fn step_pool(&mut self, input: Input) -> Option<Output> {
        Machine::take(&mut self.pool, input);
        self.pool.next_response()
    }

    /// Ends the session of `epoch` and drops its queue pairs, as the Storage Server does at its
    /// `Close` or when its engine is gone. Returns whether it was open.
    pub fn close(&mut self, epoch: u64) -> bool {
        let Some(client) = self.pool.session(epoch) else {
            return false;
        };
        let _ = self.step_pool(Input::Close {
            client,
            budget: usize::MAX,
        });
        self.queues.retain(|served| served.queue.0 != client);
        self.delayed.retain(|delayed| delayed.queue.0 != client);
        self.questions.retain(|(queue, _), _| queue.0 != client);
        self.moves.retain(|(queue, _), _| queue.0 != client);
        true
    }

    /// One turn of the buffer pool's thread; nothing while the pool is stopped.
    ///
    /// # Errors
    ///
    /// A queue pair whose indices the engine broke.
    pub fn turn(&mut self) -> storage::Result<()> {
        if self.stopped {
            return Ok(());
        }
        self.turns += 1;

        // 1. The groups' `completed` words, as the fakes' ended batches state them; as the
        //    Storage Server does, the pool is given a word only when it moved.
        for served in &mut self.queues {
            for (group, register, last) in &mut served.completed {
                let word = served.pair.register(*register);
                word.store(served.executor.completed(*group), Ordering::Release);
                let completed = word.load(Ordering::Acquire);
                if completed != *last {
                    *last = completed;
                    Machine::take(
                        &mut self.pool,
                        Input::Advance {
                            client: served.queue.0,
                            group: *group,
                            completed,
                        },
                    );
                }
            }
        }

        // 2. The requests, prioritized Hot before Cold, mirroring `storage-server`.
        let mut record = Vec::new();
        for index in 0..self.queues.len() {
            let queue = self.queues[index].queue;
            while let Some(lane) = self.queues[index]
                .pair
                .next_request_prioritized(&mut record)?
            {
                match Request::decode(&record) {
                    Ok((id, request)) => self.take(index, lane, id, request),
                    // A record of no request is refused on the lane it arrived on where its number
                    // can be read.
                    Err(_) => {
                        if let Some(id) = runtime::number(&record) {
                            let refused = Completion::Refused {
                                cause: Cause::Request,
                            };
                            self.produced_on(queue, id, lane, refused);
                        }
                    }
                }
            }
        }

        // 3. The tasks, each to its end; a task's end may let a waiting transfer start.
        while let Some(task) = self.pool.next_started() {
            self.run(task);
        }
        while let Some(task) = self.pool.next_stopped() {
            let _ = self.step_pool(Input::Ended {
                queue: task.0,
                request: task.1,
                ok: false,
            });
        }

        // 4. The clock, and 5. the completions that are due.
        let _ = self.step_pool(Input::Tick(runtime::monotonic_nanos()));
        while let Some((queue, pool_id, completion)) = self.pool.next_completion() {
            self.produced_from_pool(queue, pool_id, completion);
        }
        while let Some(output) = self.pool.next_asked() {
            self.asked(output);
        }
        self.write();

        Ok(())
    }

    /// Takes one request of the queue pair at `index` from submission lane `lane`: a reply
    /// consumes the token it names, and any other request is validated per-lane for R1
    /// monotonicity, remapped to a strictly monotonic internal `BufferPool` `RequestId`, and
    /// handed to the pool.
    fn take(&mut self, index: usize, lane: Lane, id: runtime::RequestId, mut request: Request) {
        let queue = self.queues[index].queue;
        self.queues[index].executor.taken(id, &request);
        self.requests.insert((queue, id.0), request.clone());
        self.taken.push((queue, id, request.clone()));
        if matches!(request, Request::Reply { .. } | Request::Moved { .. }) {
            return self.reply(queue, request);
        }
        // R1 per-lane strict monotonicity: each lane tracks its own engine wire `RequestId`
        // sequence, independent of cross-lane Hot-over-Cold preemption.
        let li = lane_index(lane);
        if id.0 == 0 || id.0 <= self.queues[index].last_engine_id[li] {
            return self.produced_on(
                queue,
                id,
                lane,
                Completion::Refused {
                    cause: Cause::Request,
                },
            );
        }
        self.queues[index].last_engine_id[li] = id.0;
        // A refused request changes nothing and returns on its original submission lane.
        if let Some(cause) = self.refuse.as_ref().and_then(|refuse| refuse(&request)) {
            return self.produced_on(queue, id, lane, Completion::Refused { cause });
        }
        // A clone short of room changes nothing either: the pool gives its page set up.
        if let Request::Clone { owner, .. } = &request
            && self.short.as_ref().is_some_and(|short| short(&request))
        {
            let owner = Some(*owner);
            return self.produced_on(
                queue,
                id,
                lane,
                Completion::Shortage {
                    owner,
                    rollback_pages: Vec::new(),
                },
            );
        }
        let served = &mut self.queues[index];
        let pool_id = runtime::RequestId(id.0.max(served.next_pool_id));
        served.next_pool_id = pool_id.0.saturating_add(1);
        let remaining = match &request {
            Request::Grow { items, .. } => items.len().max(1),
            _ => 1,
        };
        let mut finish_copy = None;
        if let Request::Finish { copy, .. } = &mut request
            && let Some(&pool_copy) = served.active_copies.get(&copy.0)
        {
            finish_copy = Some(copy.0);
            *copy = runtime::RequestId(pool_copy);
        }
        let is_empty_grow = matches!(&request, Request::Grow { items, .. } if items.is_empty());
        served.in_flight.insert(
            pool_id.0,
            InFlight {
                lane,
                engine_id: id,
                remaining,
                finish_copy,
            },
        );
        let _ = self.step_pool(Input::Request {
            queue,
            id: pool_id,
            request,
            budget: usize::MAX,
        });
        if is_empty_grow {
            while let Some((c_queue, c_pool_id, completion)) = self.pool.next_completion() {
                self.produced_from_pool(c_queue, c_pool_id, completion);
            }
            self.queues[index].in_flight.remove(&pool_id.0);
        }
    }

    /// A scheduler's reply on `queue`: the pool's input made by consuming the token it names, an
    /// answer to a question or the end of a move. A reply of no token held is dropped.
    fn reply(&mut self, queue: QueueId, request: Request) {
        let input = match request {
            Request::Reply {
                question,
                offsets,
                moves,
            } => match self.questions.remove(&(queue, question)) {
                Some(Question::Allocate(asked)) => asked.answer(offsets),
                Some(Question::Migrate(asked)) => asked.answer(moves),
                None => return,
            },
            Request::Moved { id, ok, after } => match self.moves.remove(&(queue, id)) {
                Some(moved) => moved.finished(ok, after),
                None => return,
            },
            _ => return,
        };
        let _ = self.step_pool(input);
    }

    /// An output the pool gave for a queue pair's allocator, stated to its scheduler under
    /// request number 0: a question or a move, whose token is held until its reply, or places
    /// freed. Values the pool refused of an allocator are its own record.
    fn asked(&mut self, output: Output) {
        let (queue, completion) = match output {
            Output::Allocate(question) => {
                let (queue, stated) = (question.owner(), question.stated());
                self.questions
                    .insert((queue, question.id()), Question::Allocate(question));
                (queue, stated)
            }
            Output::Migrate(question) => {
                let (queue, stated) = (question.owner(), question.stated());
                self.questions
                    .insert((queue, question.id()), Question::Migrate(question));
                (queue, stated)
            }
            Output::Move(moved) => {
                let (queue, stated) = (moved.owner(), moved.stated());
                self.moves.insert((queue, moved.id()), moved);
                (queue, stated)
            }
            Output::Freed { queue, pages } => (queue, Completion::Freed { pages }),
            Output::Fixed {
                queue,
                pages,
                fixed,
            } => (queue, Completion::Fixed { pages, fixed }),
            _ => return,
        };
        self.produced_on(queue, runtime::RequestId(0), Lane::Hot, completion);
    }

    /// Runs a task the pool started to its end: a crossing or an import copies everything, a
    /// prefetch the leading keys the remote store holds, a put every key; with failing tasks, none of
    /// it. An import's lend of this pool ends with it, as the server ends it.
    fn run(&mut self, task: (QueueId, runtime::RequestId)) {
        let ok = !self.fail_tasks;
        if let Some(work) = self.pool.import_work(task)
            && work.lender.endpoint.is_none()
        {
            let _ = self.step_pool(Input::GiveBack {
                client: work.lender.session,
                owner: work.lender.owner,
            });
        }
        if ok {
            // A transfer's copies name no key; a prefetch's read nothing; a put's read its block.
            for (key, reads, ..) in self.pool.work(task) {
                let Some(key) = key else {
                    break;
                };
                let tokens = if reads.is_empty() {
                    match self.remote.get(&key) {
                        Some(tokens) => *tokens,
                        None => break,
                    }
                } else {
                    0
                };
                let _ = self.step_pool(Input::Done {
                    queue: task.0,
                    request: task.1,
                    tokens,
                });
            }
        }
        let _ = self.step_pool(Input::Ended {
            queue: task.0,
            request: task.1,
            ok,
        });
    }

    /// Resolves a `BufferPool` completion back to its original `(lane, engine_id)` via the queue's
    /// `in_flight` map (mirroring `storage-server`), then enqueues it on that exact lane.
    fn produced_from_pool(
        &mut self,
        queue: QueueId,
        pool_id: runtime::RequestId,
        completion: Completion,
    ) {
        let (lane, wire_id) = if pool_id.0 == 0 {
            (Lane::Hot, runtime::RequestId(0))
        } else if let Some(served) = self.queues.iter_mut().find(|served| served.queue == queue) {
            if let Some(entry) = served.in_flight.get_mut(&pool_id.0) {
                let out_lane = entry.lane;
                let out_id = entry.engine_id;
                let terminal =
                    matches!(completion, Completion::Refused { .. }) || entry.remaining <= 1;
                if terminal {
                    let removed = served.in_flight.remove(&pool_id.0);
                    if matches!(completion, Completion::Copy { .. }) {
                        served.active_copies.insert(out_id.0, pool_id.0);
                    }
                    if let Some(orig_copy) = removed.and_then(|r| r.finish_copy)
                        && !matches!(completion, Completion::Refused { .. })
                    {
                        served.active_copies.remove(&orig_copy);
                    }
                } else {
                    entry.remaining -= 1;
                }
                (out_lane, out_id)
            } else {
                (Lane::Hot, pool_id)
            }
        } else {
            (Lane::Hot, pool_id)
        };
        self.produced_on(queue, wire_id, lane, completion);
    }

    /// A completion produced for `queue` under wire number `id` on `lane`: due after the turns of
    /// delay, or withheld.
    fn produced_on(
        &mut self,
        queue: QueueId,
        id: runtime::RequestId,
        lane: Lane,
        completion: Completion,
    ) {
        let request = self.requests.get(&(queue, id.0));
        let withheld = self
            .withhold
            .as_ref()
            .zip(request)
            .is_some_and(|(withhold, request)| withhold(request, &completion));
        self.delayed.push(Delayed {
            queue,
            lane,
            id,
            completion,
            due: self.turns + self.delay,
            withheld,
        });
    }

    /// Writes the completions that are due, in the order they were produced (reversed when
    /// reordering), as far as each completion queue has room.
    fn write(&mut self) {
        let turns = self.turns;
        let mut due: Vec<Delayed> = self
            .delayed
            .extract_if(.., |delayed| !delayed.withheld && delayed.due <= turns)
            .collect();
        if self.reorder {
            due.reverse();
        }

        for delayed in due {
            let Some(served) = self
                .queues
                .iter_mut()
                .find(|served| served.queue == delayed.queue)
            else {
                continue;
            };
            // The fake learns the response before the scheduler can read it.
            served.executor.responded(delayed.id, &delayed.completion);
            let mut record = Vec::new();
            delayed.completion.encode(delayed.id, &mut record);
            match delayed.lane {
                Lane::Hot => served.pending_hot.push_back(record),
                Lane::Cold => served.pending_cold.push_back(record),
            }
            self.written
                .push((delayed.queue, delayed.id, delayed.completion));
        }

        for served in &mut self.queues {
            for lane in [Lane::Hot, Lane::Cold] {
                let pending = match lane {
                    Lane::Hot => &mut served.pending_hot,
                    Lane::Cold => &mut served.pending_cold,
                };
                while let Some(record) = pending.front() {
                    match served.pair.complete_on(lane, record) {
                        Ok(true) => {
                            pending.pop_front();
                        }
                        Ok(false) | Err(_) => break,
                    }
                }
            }
        }
    }

    /// Writes each completion produced from now on `turns` turns after the one that produced it.
    pub fn delay(&mut self, turns: u64) {
        self.delay = turns;
    }

    /// Writes the completions that fall due in one turn in the reverse of the order they were
    /// produced in, or in that order again.
    pub fn reorder(&mut self, reorder: bool) {
        self.reorder = reorder;
    }

    /// Withholds every completion produced from now on whose request and completion `matches`,
    /// until [`Self::release`].
    pub fn withhold(&mut self, matches: impl Fn(&Request, &Completion) -> bool + 'static) {
        self.withhold = Some(Box::new(matches));
    }

    /// Withholds nothing more, and lets every withheld completion fall due at the next turn.
    pub fn release(&mut self) {
        self.withhold = None;
        for delayed in &mut self.delayed {
            delayed.withheld = false;
        }
    }

    /// How many completions are withheld.
    pub fn withheld(&self) -> usize {
        self.delayed
            .iter()
            .filter(|delayed| delayed.withheld)
            .count()
    }

    /// Refuses, from now on, every request for which `cause` names a cause: the pool responds to it
    /// `Refused` with that cause and changes nothing, as it does a request that does not fit.
    /// A `cause` that names none refuses nothing more.
    pub fn refuse(&mut self, cause: impl Fn(&Request) -> Option<Cause> + 'static) {
        self.refuse = Some(Box::new(cause));
    }

    /// Answers, from now on, every `Clone` that `short` names `Shortage` of its owner and changes
    /// nothing, as the pool does a clone whose page finds no room in its arena even after its
    /// allocator migrated (another session sharing the arena holds it).
    pub fn short(&mut self, short: impl Fn(&Request) -> bool + 'static) {
        self.short = Some(Box::new(short));
    }

    /// Stops the pool: a turn takes no request, reads no `completed` word and writes nothing, so
    /// every submission queue fills; or serves again.
    pub fn stop(&mut self, stopped: bool) {
        self.stopped = stopped;
    }

    /// Fails every later task: a transfer, a prefetch or a put copies nothing.
    pub fn fail_tasks(&mut self, fail: bool) {
        self.fail_tasks = fail;
    }

    /// The remote store holds `key`, whose block holds `tokens` tokens: a prefetch brings it.
    pub fn store_remote(&mut self, key: Key, tokens: u16) {
        self.remote.insert(key, tokens);
    }

    /// Every request taken, in the order taken.
    pub fn requests(&self) -> &[(QueueId, runtime::RequestId, Request)] {
        &self.taken
    }

    /// The Storage Server of the replica that imported the lend of `session`'s owner `owner`
    /// returns it, as another host's server does once its import ended
    /// (`StorageClient::give_back`). Returns whether such a lend stood.
    pub fn give_back(&mut self, session: ClientId, owner: runtime::OwnerId) -> bool {
        let input = if self.pool.has_transfer(session, owner) {
            Input::ReturnTransfer {
                client: session,
                owner,
            }
        } else {
            Input::GiveBack {
                client: session,
                owner,
            }
        };
        match self.step_pool(input) {
            Some(Output::Changed(changed)) => changed,
            other => {
                unreachable!("GiveBack/ReturnTransfer always responds with Changed, got {other:?}")
            }
        }
    }

    /// Every completion written into a completion queue, in the order written.
    pub fn completions(&self) -> &[(QueueId, runtime::RequestId, Completion)] {
        &self.written
    }

    /// Grants `region` the run of consecutive segments `run`, each with its units, the first
    /// from unit `first`, as the head does after ranks create segments for a short device region:
    /// on behalf of epoch `by_epoch`, whose open sessions' mapped caps rise, or of no epoch.
    pub fn grant_segments(
        &mut self,
        region: u8,
        first: u32,
        run: &[(storage::protocol::Segment, u32)],
        by_epoch: Option<u64>,
    ) -> Result<(), String> {
        match self.step_pool(Input::GrantSegments {
            region,
            first,
            segments: run.to_vec(),
            by_epoch,
        }) {
            Some(Output::Segment(result)) => result,
            other => unreachable!("GrantSegments always responds with Segment, got {other:?}"),
        }
    }

    /// The region number assigned to `name` (`kv-0`, `slots-0`, `buffers`, `host`, `latents`).
    pub fn region_number(&self, name: &str) -> Option<u8> {
        self.pool.region_number(name)
    }

    /// Return the cached blocks readable from this session's tail pages.
    pub fn cached_blocks(
        &self,
        epoch: u64,
        pages: storage::protocol::TailPages,
    ) -> Result<Vec<storage::protocol::CachedBlock>, String> {
        let client = self
            .pool
            .session(epoch)
            .ok_or_else(|| format!("epoch {epoch} has no open session"))?;
        Ok(pages.resolve(&self.pool, client))
    }

    /// Attaches a temporary switch-time host region to open session `epoch`
    /// (`BufferPool::attach_host`).
    pub fn attach_host(
        &mut self,
        epoch: u64,
        attach: &storage::runtime::HostAttachment,
    ) -> Result<(u8, u32), String> {
        let client = self
            .pool
            .session(epoch)
            .ok_or_else(|| format!("epoch {epoch} has no open session"))?;
        match self.step_pool(Input::AttachHost {
            client,
            attach: attach.clone(),
        }) {
            Some(Output::HostAttached(result)) => result,
            other => unreachable!("AttachHost always responds with HostAttached, got {other:?}"),
        }
    }

    /// Detaches host region `region` from open session `epoch` (`Input::DetachHost`).
    pub fn detach_host(&mut self, epoch: u64, region: &str) -> (bool, bool) {
        let Some(client) = self.pool.session(epoch) else {
            return (true, true);
        };
        let Some(number) = self.pool.region_number(region) else {
            return (true, true);
        };
        match self.step_pool(Input::DetachHost {
            client,
            region: number,
            budget: usize::MAX,
        }) {
            Some(Output::HostDetached { retired, unnamed }) => (retired, unnamed),
            other => unreachable!("DetachHost always responds with HostDetached, got {other:?}"),
        }
    }

    /// The blocks of the context classes held privately for requests: [`Self::held_blocks`]
    /// without the slot rows, which a preempted request keeps.
    pub fn held_context_blocks(&self) -> u32 {
        self.pool
            .counts()
            .iter()
            .filter(|((_, class, state), _)| {
                class.is_some() && *state == storage::protocol::BlockState::Private
            })
            .map(|(_, blocks)| *blocks)
            .sum()
    }

    /// Total blocks currently held privately for requests across every region.
    pub fn held_blocks(&self) -> u32 {
        self.pool
            .counts()
            .iter()
            .filter(|((_, _, state), _)| *state == storage::protocol::BlockState::Private)
            .map(|(_, blocks)| *blocks)
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use crossbeam_channel::{Receiver, unbounded};
    use engine::batch::{BatchId, Columns, Row, Rows, ScheduleOutput, Shape, StepMode};
    use engine::executor::Executor;
    use engine::scheduler::{Mapping, Message};
    use storage::runtime::{Class, Context, Group, Medium, OwnerId, Region, VERSIONS};

    use super::*;

    const A: GroupId = GroupId(0);
    const B: GroupId = GroupId(1);
    /// The KV class: one unit a block, four tokens, host copies of one unit.
    const KV: u8 = 0;
    /// The regions, numbered as the pool numbers them: the KV units both groups take blocks from
    /// (each in its own memory), the slot rows of each group, the host pool.
    const UNITS: u8 = 0;

    fn key(byte: u8) -> Key {
        Key([byte; 32])
    }

    /// Eight KV units, four slot rows per group, four host units; one scheduler of both groups.
    fn layout() -> Open {
        let region = |name: &str, tier, unit_bytes, reserved, units| Region {
            name: name.to_owned(),
            tier,
            space: name.to_owned(),
            unit_bytes,
            part_bytes: unit_bytes,
            reserved,
            units,
            limit: reserved + units,
            segments: Vec::new(),
            memory: String::new(),
        };
        let group = |id, memory: &str, slots| Group {
            id,
            memory: memory.to_owned(),
            slots,
            regions: vec![vec![UNITS]],
            receives: Vec::new(),
            parts: Vec::new(),
        };
        Open {
            oldest: VERSIONS.oldest(),
            newest: Some(VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: vec![
                // An arena region reserves no unit: a page's offset counts from its first byte.
                region("units", Medium::Device, 64, 0, 8),
                region("rows a", Medium::Device, 8, 1, 4),
                region("rows b", Medium::Device, 8, 1, 4),
                region("host", Medium::Host, 64, 0, 4),
            ],
            classes: vec![Class {
                units: 1,
                host: Some((3, 1)),
                tensors: [0; 32],
                encoding: [0; 32],
                context: Some(Context::Appended { positions: 4 }),
                pages: vec![(64, 64)],
            }],
            trajectory: KV,
            groups: vec![group(A, "gpu 0", 1), group(B, "gpu 1", 2)],
            schedulers: vec![vec![A, B]],
        }
    }

    /// The pool, the fake executor of its one scheduler, and the engine's end of the queue pair,
    /// which the tests drive as the scheduler would.
    struct Bench {
        pool: InProcessPool,
        fake: FakeExecutor,
        engine: QueuePair,
        opened: Opened,
        messages: Receiver<Message>,
        number: u64,
        /// The questions the pool asked the allocator (`Completion::Upcall`) that the bench has not
        /// answered, in order.
        questions: Vec<Completion>,
        /// The lowest unit [`Bench::ask`] answered a question with: it answers each page with
        /// the unit below, from the arena's end down.
        lowest: u64,
        /// The owners whose lends the pool stated ended (`Completion::Returned`, which responds
        /// to no request), in order.
        returned: Vec<OwnerId>,
    }

    fn bench(ring_bytes: usize) -> Bench {
        let (inbox, messages) = unbounded();
        let fake = FakeExecutor::new(&[A, B], vec![(KV, 4)], inbox);
        let mut pool = InProcessPool::new(ring_bytes);
        let (opened, mut ends) = pool.open(&layout(), vec![fake.clone()]).unwrap();
        Bench {
            pool,
            fake,
            engine: ends.remove(0),
            opened,
            messages,
            number: 0,
            questions: Vec::new(),
            lowest: 8,
            returned: Vec::new(),
        }
    }

    impl Bench {
        /// Writes `request` under the next number; false when the submission queue is full.
        fn submit(&mut self, request: &Request) -> bool {
            let mut record = Vec::new();
            request.encode(runtime::RequestId(self.number + 1), &mut record);
            let written = self.engine.submit(&record).unwrap();
            self.number += u64::from(written);
            written
        }

        /// Every completion the completion queue holds that responds to a request, in order. A
        /// question to the allocator is kept for the bench to answer, and one that asks for
        /// nothing is answered at once with nothing, as an allocator does; places freed are the
        /// allocator's to learn, which the bench keeps no record of; the end of a lend this queue
        /// pair made responds to no request and is kept in [`Bench::returned`].
        fn read(&mut self) -> Vec<(u64, Completion)> {
            let (mut record, mut read) = (Vec::new(), Vec::new());
            while self.engine.next_completion(&mut record).unwrap() {
                let (id, completion) = Completion::decode(&record).unwrap();
                match completion {
                    Completion::Upcall {
                        question, demands, ..
                    } if demands.is_empty() => {
                        assert!(self.submit(&Request::Reply {
                            question,
                            offsets: Vec::new(),
                            moves: Vec::new(),
                        }));
                    }
                    asked @ Completion::Upcall { .. } => self.questions.push(asked),
                    Completion::Freed { .. }
                    | Completion::Undone { .. }
                    | Completion::Fixed { .. } => {}
                    Completion::Returned { owner } => self.returned.push(owner),
                    completion => read.push((id.0, completion)),
                }
            }
            read
        }

        /// Submits `request`, turns once, and maps its one completion on `group` under `slot`. A
        /// request whose pages the pool asks the allocator for (an import) has the question
        /// answered with the arena's last units not yet given, one a page, and is responded to
        /// within the turns that follow.
        fn ask(&mut self, group: GroupId, slot: u32, request: Request) -> Completion {
            assert!(self.submit(&request));
            self.pool.turn().unwrap();
            let mut read = self.read();
            for _ in 0..4 {
                if !read.is_empty() {
                    break;
                }
                for asked in std::mem::take(&mut self.questions) {
                    let Completion::Upcall {
                        question, demands, ..
                    } = asked
                    else {
                        unreachable!("only questions are kept");
                    };
                    let mut offsets = Vec::with_capacity(demands.len());
                    for _ in &demands {
                        self.lowest -= 1;
                        offsets.push(Some(self.lowest * 64));
                    }
                    assert!(self.submit(&Request::Reply {
                        question,
                        offsets,
                        moves: Vec::new(),
                    }));
                }
                self.pool.turn().unwrap();
                read.extend(self.read());
            }
            assert_eq!(read.len(), 1, "{read:?}");
            let (id, completion) = read.remove(0);
            if !matches!(completion, Completion::Done) {
                let id = runtime::RequestId(id);
                self.fake.map(
                    group,
                    vec![Mapping {
                        slot,
                        id,
                        request: Some(request),
                        completion: completion.clone(),
                    }],
                );
            }
            completion
        }

        /// Grows `owner`'s KV context on `group` through `blocks` blocks of four positions,
        /// answering the allocator's question the pool asks with consecutive places from
        /// `first` on, and maps its `Place` under `slot`.
        fn grow(
            &mut self,
            group: GroupId,
            slot: u32,
            owner: u64,
            blocks: u32,
            first: u64,
        ) -> Completion {
            let request = Request::Grow {
                group,
                stamp: 1,
                items: vec![(OwnerId(owner), vec![(KV, blocks * 4)])],
            };
            assert!(self.submit(&request));
            let id = self.number;
            self.pool.turn().unwrap();
            let read = self.read();
            assert!(read.is_empty(), "{read:?}");
            assert_eq!(self.questions.len(), 1, "{:?}", self.questions);
            let Completion::Upcall {
                question, demands, ..
            } = self.questions.remove(0)
            else {
                unreachable!("only questions are kept");
            };
            let offsets = (0..demands.len() as u64)
                .map(|at| Some((first + at) * 64))
                .collect();
            assert!(self.submit(&Request::Reply {
                question,
                offsets,
                moves: Vec::new(),
            }));
            self.pool.turn().unwrap();
            let mut read = self.read();
            read.retain(|(number, _)| *number == id);
            assert_eq!(read.len(), 1, "{read:?}");
            let (_, completion) = read.remove(0);
            self.fake.map(
                group,
                vec![Mapping {
                    slot,
                    id: runtime::RequestId(id),
                    request: Some(request),
                    completion: completion.clone(),
                }],
            );
            completion
        }

        /// The requests the fake returned in its next message, which must be stamped requests.
        fn stamped(&self) -> Vec<Request> {
            match self.messages.try_recv() {
                Ok(Message::Submit(requests)) => requests,
                other => panic!("expected stamped requests, got {other:?}"),
            }
        }
    }

    fn attach(owner: u64, group: GroupId) -> Request {
        Request::Attach {
            owner: OwnerId(owner),
            group,
        }
    }

    /// A prefill on group `A` of one call in `slot` writing `positions`.
    fn prefill(slot: u32, positions: Vec<i32>) -> ScheduleOutput {
        let tokens = positions.len() as i32;
        ScheduleOutput {
            id: BatchId(1),
            group: A,
            function: Cow::Borrowed("prefill"),
            kernels: 0,
            schedule: 0,
            revision: 0,
            copy_budget: 0,
            shape: Shape::step("prefill", StepMode::PREFILL_OUTPUT, 1, tokens as u32),
            requests: vec![proto::request::RequestId(1)],
            columns: Columns {
                rows: Rows {
                    calls: vec![Row {
                        slot,
                        function: Cow::Borrowed("prefill"),
                        cache_group: 0,
                        rows: 0..1,
                    }],
                    positions: positions.clone(),
                    cache_positions: positions,
                    seq_lens: vec![tokens],
                    query_offsets: vec![0, tokens],
                    logits_rows: vec![0],
                },
                ..Columns::default()
            },
            media: Vec::new(),
            new_slots: Vec::new(),
        }
    }

    #[test]
    fn a_request_is_responded_to_at_the_next_turn_and_a_grow_is_placed_where_the_allocator_answers()
    {
        let mut bench = bench(4096);
        assert_eq!(
            bench.ask(A, 0, attach(1, A)),
            Completion::Attached { slot: 1 }
        );

        let placed = bench.grow(A, 1, 1, 2, 0);
        let Completion::Place { blocks, .. } = placed else {
            panic!("the grow responded {placed:?}");
        };
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[1].2[0].offset, 64);
        assert!(
            bench.fake.violations().is_empty(),
            "{:?}",
            bench.fake.violations()
        );
    }

    #[test]
    fn a_delayed_completion_is_written_after_its_turns() {
        let mut bench = bench(4096);
        bench.pool.delay(2);
        assert!(bench.submit(&attach(1, A)));
        bench.pool.turn().unwrap();
        bench.pool.turn().unwrap();
        assert!(bench.read().is_empty());
        bench.pool.turn().unwrap();
        assert_eq!(bench.read(), vec![(1, Completion::Attached { slot: 1 })]);
    }

    #[test]
    fn completions_due_in_one_turn_are_written_in_reverse_when_reordered() {
        let mut bench = bench(4096);
        bench.pool.reorder(true);
        assert!(bench.submit(&attach(1, A)));
        assert!(bench.submit(&attach(2, A)));
        bench.pool.turn().unwrap();
        let read = bench.read();
        let ids: Vec<u64> = read.iter().map(|(id, _)| *id).collect();
        assert_eq!(ids, vec![2, 1]);
    }

    #[test]
    fn a_withheld_completion_waits_for_its_release_and_later_ones_pass_it() {
        let mut bench = bench(4096);
        bench.pool.withhold(|request, _| *request == attach(1, A));
        assert!(bench.submit(&attach(1, A)));
        assert!(bench.submit(&attach(2, A)));
        bench.pool.turn().unwrap();
        assert_eq!(bench.read(), vec![(2, Completion::Attached { slot: 2 })]);
        assert_eq!(bench.pool.withheld(), 1);

        bench.pool.release();
        bench.pool.turn().unwrap();
        assert_eq!(bench.read(), vec![(1, Completion::Attached { slot: 1 })]);
        assert_eq!(bench.pool.withheld(), 0);
    }

    #[test]
    fn a_stopped_pool_takes_nothing_and_its_submission_queue_fills() {
        // A ring of 128 bytes holds four attach records of 32 bytes with their length words.
        let mut bench = bench(128);
        bench.pool.stop(true);
        let written = (1..=8)
            .take_while(|owner| bench.submit(&attach(*owner, A)))
            .count();
        assert_eq!(written, 4);
        bench.pool.turn().unwrap();
        assert!(bench.read().is_empty());
        assert!(bench.pool.requests().is_empty());

        bench.pool.stop(false);
        bench.pool.turn().unwrap();
        let ids: Vec<u64> = bench.read().into_iter().map(|(id, _)| id).collect();
        assert_eq!(ids, vec![1, 2, 3, 4]);
    }

    #[test]
    fn a_commit_takes_effect_once_the_groups_completed_word_passes_its_stamp() {
        let mut bench = bench(4096);
        bench.ask(A, 0, attach(1, A));
        bench.grow(A, 1, 1, 1, 0);

        // A batch writes the block and is still on the device when the commit is stamped.
        bench.fake.hold();
        bench.fake.submit(prefill(1, vec![0, 1, 2, 3]));
        let commit = Request::Commit {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            key: key(1),
            tokens: 4,
            after: Vec::new(),
        };
        bench.fake.stamp(A, vec![commit]);
        let stamped = bench.stamped();
        assert!(matches!(&stamped[0], Request::Commit { after, .. } if *after == vec![(A, 1)]));
        assert!(bench.submit(&stamped[0]));
        let number = bench.number;
        bench.pool.turn().unwrap();
        assert!(bench.read().is_empty(), "the commit waits for the batch");

        bench.fake.release(1);
        bench.pool.turn().unwrap();
        let completed = bench.opened.registers[0].completed[0] as usize;
        assert_eq!(bench.engine.register(completed).load(Ordering::Acquire), 1);
        assert_eq!(bench.read(), vec![(number, Completion::Committed)]);
        assert!(
            bench.fake.violations().is_empty(),
            "{:?}",
            bench.fake.violations()
        );
    }

    #[test]
    fn an_import_runs_within_the_turn_ends_its_lend_and_a_failed_task_responds_failed() {
        let mut bench = bench(4096);
        bench.ask(A, 0, attach(1, A));
        bench.grow(A, 1, 1, 2, 0);
        let lend = Request::Lend {
            owner: OwnerId(1),
            lease: 60_000_000_000,
            after: Vec::new(),
        };
        bench.fake.stamp(A, vec![lend]);
        let stamped = bench.stamped().remove(0);
        assert!(
            bench.fake.entries(A).is_empty(),
            "the lender's workers removed the entries"
        );
        assert_eq!(bench.ask(A, 2, stamped), Completion::Done);

        // The import fills two blocks of its own from the lend, which ends with it.
        bench.ask(B, 0, attach(2, B));
        let session = bench.opened.session;
        let import = |owner| Request::Import {
            owner: OwnerId(owner),
            tables: vec![(0, 0, 2)],
            lender: runtime::Lender {
                endpoint: None,
                session,
                owner: OwnerId(1),
            },
            follow: false,
            transport: storage::runtime::transport_code(hlse::kv::Transport::Nixl),
            trace: 0,
        };
        let imported = bench.ask(B, 1, import(2));
        let Completion::Imported { pages } = imported else {
            panic!("the import responded {imported:?}");
        };
        assert_eq!(pages.len(), 2);
        assert_eq!(
            bench.returned,
            vec![OwnerId(1)],
            "the lend ends with the import, and its lender is told"
        );
        assert!(bench.fake.entries(B).values().all(|entry| entry.writable));
        assert!(
            bench.fake.violations().is_empty(),
            "{:?}",
            bench.fake.violations()
        );

        // A lend of another host's pool whose task fails takes nothing.
        bench.ask(B, 3, attach(3, B));
        bench.pool.fail_tasks(true);
        let remote = Request::Import {
            owner: OwnerId(3),
            tables: vec![(0, 0, 1)],
            lender: runtime::Lender {
                endpoint: Some("lender:1".into()),
                session: 1,
                owner: OwnerId(1),
            },
            follow: false,
            transport: storage::runtime::transport_code(hlse::kv::Transport::Nixl),
            trace: 0,
        };
        assert_eq!(bench.ask(B, 4, remote), Completion::Failed);
    }

    #[test]
    fn a_prefetch_brings_the_leading_keys_the_remote_store_holds() {
        let mut bench = bench(4096);
        bench.pool.store_remote(key(1), 4);
        bench.pool.store_remote(key(2), 4);
        let prefetch = Request::Prefetch {
            group: A,
            class: KV,
            units: 0,
            keys: vec![key(1), key(2), key(3)],
            deadline: u64::MAX,
        };
        assert!(bench.submit(&prefetch));
        bench.pool.turn().unwrap();
        assert_eq!(bench.read(), vec![(1, Completion::Prefetched { found: 2 })]);
    }

    #[test]
    fn a_closed_epoch_is_served_no_more() {
        let mut bench = bench(4096);
        bench.ask(A, 0, attach(1, A));
        assert!(bench.pool.close(1));
        assert!(!bench.pool.close(1));
        assert_eq!(bench.pool.pool.session(1), None);

        assert!(bench.submit(&attach(2, A)));
        bench.pool.turn().unwrap();
        assert!(bench.read().is_empty());
    }

    #[test]
    fn hot_preempting_earlier_cold_request_succeeds_without_false_r1_refusal() {
        let mut bench = bench(4096);
        // Submit Cold #1 first, then Hot #2 before turning: `next_request_prioritized` serves Hot
        // #2 ahead of Cold #1. Per-lane R1 remapping must let both succeed under their original
        // wire IDs and return each on its own lane.
        let mut cold_rec = Vec::new();
        Request::List.encode(runtime::RequestId(1), &mut cold_rec);
        assert!(bench.engine.submit_on(Lane::Cold, &cold_rec).unwrap());

        let mut hot_rec = Vec::new();
        attach(1, A).encode(runtime::RequestId(2), &mut hot_rec);
        assert!(bench.engine.submit_on(Lane::Hot, &hot_rec).unwrap());

        bench.pool.turn().unwrap();

        let mut hot_completions = Vec::new();
        let mut cold_completions = Vec::new();
        let mut rec = Vec::new();
        while bench
            .engine
            .next_completion_on(Lane::Hot, &mut rec)
            .unwrap()
        {
            hot_completions.push(Completion::decode(&rec).unwrap());
        }
        while bench
            .engine
            .next_completion_on(Lane::Cold, &mut rec)
            .unwrap()
        {
            cold_completions.push(Completion::decode(&rec).unwrap());
        }

        assert_eq!(
            hot_completions,
            vec![(runtime::RequestId(2), Completion::Attached { slot: 1 })],
            "Hot #2 must complete on Lane::Hot under its wire ID"
        );
        assert_eq!(
            cold_completions,
            vec![(
                runtime::RequestId(1),
                Completion::Listing { keys: Vec::new() }
            )],
            "Cold #1 preempted by Hot #2 must succeed on Lane::Cold under wire ID 1 without Cause::Request"
        );
    }

    #[test]
    fn refused_cold_requests_return_on_cold_lane_symmetrically() {
        let mut bench = bench(4096);
        // (1) Refused by pool hook (`Cause::Class`) on Cold lane -> Completion::Refused on Cold.
        bench
            .pool
            .refuse(|req| matches!(req, Request::SetTarget { .. }).then_some(Cause::Class));
        let mut rec = Vec::new();
        Request::SetTarget {
            arena: 0,
            bytes: 64,
        }
        .encode(runtime::RequestId(5), &mut rec);
        assert!(bench.engine.submit_on(Lane::Cold, &rec).unwrap());

        // (2) Non-monotonic / duplicate ID on Cold lane -> R1 refusal on Cold (never Hot).
        rec.clear();
        Request::List.encode(runtime::RequestId(5), &mut rec);
        assert!(bench.engine.submit_on(Lane::Cold, &rec).unwrap());

        bench.pool.turn().unwrap();

        let mut hot_out = Vec::new();
        let mut cold_out = Vec::new();
        while bench
            .engine
            .next_completion_on(Lane::Hot, &mut rec)
            .unwrap()
        {
            hot_out.push(Completion::decode(&rec).unwrap());
        }
        while bench
            .engine
            .next_completion_on(Lane::Cold, &mut rec)
            .unwrap()
        {
            cold_out.push(Completion::decode(&rec).unwrap());
        }

        assert!(
            hot_out.is_empty(),
            "Cold refusals must never leak onto Lane::Hot: {hot_out:?}"
        );
        assert_eq!(
            cold_out,
            vec![
                (
                    runtime::RequestId(5),
                    Completion::Refused {
                        cause: Cause::Class
                    }
                ),
                (
                    runtime::RequestId(5),
                    Completion::Refused {
                        cause: Cause::Request
                    }
                ),
            ]
        );
    }
}
