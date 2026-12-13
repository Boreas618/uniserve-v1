//! The fake executor: a scheduler's executor at its public boundary
//! ([`engine::executor::Executor`]), over device block tables kept on the host and batches
//! responded to by a fixed rule.
//!
//! A [`FakeExecutor`] stands for the executor of one scheduler's worker groups and keeps one
//! record per group, as the engine's workers of a group keep their device block tables:
//!
//! - `submit` numbers the batch among its group's batches (its sequence), starts the copies
//!   queued on the group, and responds to the batch with [`Message::Output`]: at once, or when the
//!   case releases it ([`FakeExecutor::hold`]). Responding ends the batch: the group's `completed`
//!   sequence passes it once every earlier batch has ended, and the `Finish` of each copy it ran
//!   returns, stamped, in a [`Message::Submit`] ahead of the output.
//! - `map` writes the entries a completion gives into the group's tables at the positions its
//!   request named, under the slot it is passed, or queues the copies of a `Copy`. The entries
//!   of a `Load` or a `Clone` appear with the response to its `Finish`; a crossing's `Replicated`
//!   gives the group its block read-only, or leaves the entry its owner holds there already.
//! - `stamp` applies a `Release`, `Detach`, `Commit`, `Transfer`, `Replicate` or give-up `Finish`
//!   to the group's tables, stamps it with the sequence of the group's last batch, and returns it
//!   in a [`Message::Submit`].
//!
//! A batch's output follows one rule: a call samples [`crate::draw_token`] of its last row's
//! draw, and nothing when that row's logits are not wanted ([`output_of`]). A case varies where text ends, the one token every call samples, the
//! whole output, which calls fail, which batches are held, and whether copies fail.
//!
//! What the fake records responds to the scheduler's side of A1 to A4
//! (`tools/verification/README.md`, Composition). Every breach found is a
//! [`FakeExecutor::violations`] entry:
//!
//! - a completion passed to `map` is the buffer pool's response to the request passed with it
//!   ([`crate::InProcessPool`] tells the fake each request it takes and each completion it
//!   writes); an entry is written only at a free position, and never from the completion of a
//!   request the buffer pool took before a `Release`, `Detach`, `Commit` or `Transfer` that names
//!   the entry and that the group has applied;
//! - a `Release`, `Detach` or `Transfer` reaches the submission queue only once no group holds
//!   its entries, a `Commit` or a `Replicate` once no group holds its entry writable, and each
//!   with the stamp of every group that applied it; a `Finish` with the stamp of the group that
//!   ran or gave up its copy;
//! - a token row writes cache positions, and a checkpoint row keeps state, only in blocks its
//!   slot holds writable;
//! - a token row reads every earlier position of a class whose whole history it attends
//!   ([`FakeExecutor::with_history`]) only through entries its slot holds, as a rank reads a
//!   row's keys through its slot's table (`engine::runner::step::plan`'s `history`): a missing
//!   entry there reads pages that hold another block's values.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard};

use crossbeam_channel::Sender;
use engine::Error;
use engine::batch::{
    BatchOutput, CallOutput, CallStatus, ErrorCode, Rows, ScheduleOutput, TimingCounters,
};
use engine::executor::Executor;
use engine::scheduler::{BatchFailure, Mapping, Message};
use proto::request::RequestId;
use service::lock;
use storage::runtime::{self, Completion, GroupId, Location, OwnerId, Page, Request, Stamps};

use crate::text::{EOS, EndOfText, SAMPLED, draw_token, scored};

/// What the kernels behind a fake executor compute with, which a scheduler binds its keys to
/// (`engine::batch::Numerics`): a fake computes no forward, so every fake's are these.
pub fn numerics() -> engine::batch::Numerics {
    engine::batch::Numerics(storage::key::Digest::new(b"testkit-numerics").key())
}

/// A case's own response to a batch, in place of the fake's rule. It runs under the fake's lock
/// and must not call the fake.
pub type OutputFn = Arc<dyn Fn(&ScheduleOutput) -> Result<BatchOutput, Error> + Send + Sync>;

/// The key of an entry of a group's tables: the slot it is kept under, its class and its
/// position in the owner's table of that class.
pub type Place = (u32, u8, u32);

/// One entry of a group's device block tables.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    /// The pages of the entry's block, one per page shape of its class, in the arena of its
    /// group.
    pub pages: Vec<Page>,
    /// Whether a batch may write it: it came from `Place`, `Cloned` or `Imported`, and no
    /// `Commit` has marked it.
    pub writable: bool,
    /// The owner the completion's request named.
    pub owner: OwnerId,
    /// The number of the request that named the entry's position: the request responded, or for
    /// the destination of a `Load` or a `Clone`, that request rather than its `Finish`.
    pub from: runtime::RequestId,
}

/// The executor of one scheduler's worker groups. A clone is another handle on the same
/// executor: the scheduler holds one, the case and the [`crate::InProcessPool`] others.
#[derive(Clone)]
pub struct FakeExecutor(Arc<Mutex<State>>);

/// A copy `map` queued: the request responded to with `Copy` and its number, the destination pages, the
/// sequence of the batch that started it, and whether it ended or was given up.
struct Copying {
    id: runtime::RequestId,
    request: Request,
    to: Vec<Page>,
    started: Option<u64>,
    ended: bool,
    given_up: bool,
}

/// One group's workers, as the fake keeps them: their tables, their copies and their batch
/// sequences.
#[derive(Default)]
struct Tables {
    entries: BTreeMap<Place, Entry>,
    copies: Vec<Copying>,
    /// The requests the group applied, without stamps, each with its number once the buffer pool
    /// took it.
    applied: Vec<(Request, Option<u64>)>,
    /// The sequence of the last batch launched; batches are numbered from 1.
    launched: u64,
    /// Batches ended beyond `completed`.
    ended: BTreeSet<u64>,
    /// The last batch that ended with every earlier one ended.
    completed: u64,
    /// The moves the pool asked for that no batch has carried out yet, as a rank's tables hold
    /// them until the next batch it runs (`PageTable::start_moves`): `(id, page, to, read_only)`.
    moves: Vec<(u64, Page, Location, bool)>,
    /// By page `(arena, offset)`, the new place a carried-out move took it to, until the pool
    /// states the old place free: an entry that a completion the pool wrote before it took the
    /// `Moved` gives names the new place, as a rank's tables enter it (`PageTable::moved`).
    carried: HashMap<(u32, u64), Page>,
}

struct State {
    inbox: Sender<Message>,
    groups: BTreeMap<GroupId, Tables>,
    /// The classes a prefill, decode or verification row writes, each with its block's tokens.
    cache: Vec<(u8, u32)>,
    /// The class of recurrent-state blocks, with its block's tokens.
    checkpoints: Option<(u8, u32)>,
    /// The classes whose every earlier position a token row reads, each with its block's tokens.
    history: Vec<(u8, u32)>,

    end: Option<EndOfText>,
    /// The one token every call samples in place of its draw's.
    token: Option<u32>,
    /// The tokens each request's text holds, and the position of the first token sampled on each
    /// Philox stream.
    text_len: Option<u64>,
    text_starts: HashMap<u64, u64>,
    output: Option<OutputFn>,
    failing: HashMap<RequestId, (ErrorCode, Option<String>)>,
    holding: bool,
    fail_copies: bool,
    held: VecDeque<(u64, ScheduleOutput)>,
    /// Whether stamped `Detach`es are kept rather than returned at once, as workers that stamp
    /// them on their own threads return them some time later.
    holding_detaches: bool,
    /// The stamped `Detach`es kept while `holding_detaches`, in the order they were stamped.
    held_detaches: Vec<Request>,
    /// When `Some`, the frozen `completed` sequence per group reported to the buffer pool, as
    /// when a batch's device retirement lags behind its `Message::Output` or stamp.
    held_completed: Option<BTreeMap<GroupId, u64>>,

    submitted: Vec<ScheduleOutput>,
    mapped: Vec<(GroupId, u32, runtime::RequestId, Request, Completion)>,
    stamps: Vec<(GroupId, Request)>,
    /// The calls of `stamp`: each a round trip through a group's workers.
    stamp_calls: usize,
    /// Stamps not yet seen in the submission queue: the group and the request without stamps.
    unchecked: Vec<(GroupId, Request)>,
    /// What the buffer pool took and wrote, by request number.
    requests: HashMap<u64, Request>,
    /// Every completion the pool wrote for a request: one per item of a `Grow`.
    responses: HashMap<u64, Vec<Completion>>,
    violations: Vec<String>,
}

impl FakeExecutor {
    /// The executor of `groups`, which sends its messages to the scheduler's `inbox`. A
    /// prefill, decode or verification row writes every class of `cache`, each with its block's
    /// tokens, at the block of each cache position.
    pub fn new(groups: &[GroupId], cache: Vec<(u8, u32)>, inbox: Sender<Message>) -> Self {
        Self(Arc::new(Mutex::new(State {
            inbox,
            groups: groups
                .iter()
                .map(|group| (*group, Tables::default()))
                .collect(),
            cache,
            checkpoints: None,
            history: Vec::new(),
            end: None,
            token: None,
            text_len: None,
            text_starts: HashMap::new(),
            output: None,
            failing: HashMap::new(),
            holding: false,
            fail_copies: false,
            held: VecDeque::new(),
            holding_detaches: false,
            held_detaches: Vec::new(),
            held_completed: None,
            submitted: Vec::new(),
            mapped: Vec::new(),
            stamps: Vec::new(),
            stamp_calls: 0,
            unchecked: Vec::new(),
            requests: HashMap::new(),
            responses: HashMap::new(),
            violations: Vec::new(),
        })))
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        lock(&self.0)
    }

    /// A row's recurrent state lies in pages of `class`, whose checkpoints hold `tokens` tokens:
    /// its live page at position 0 of the class's table, which every row writes, and a restored
    /// checkpoint at the position its `StateCopy` names.
    #[must_use]
    pub fn with_checkpoints(self, class: u8, tokens: u32) -> Self {
        self.lock().checkpoints = Some((class, tokens));
        self
    }

    /// A token row reads every position before its first of each class of `classes`, each with
    /// its block's tokens: the classes of a full-history attention, which no window bounds.
    #[must_use]
    pub fn with_history(self, classes: Vec<(u8, u32)>) -> Self {
        self.lock().history = classes;
        self
    }

    /// Every row whose draw lies at or past `end.position` samples `end.token`.
    #[must_use]
    pub fn with_end(self, end: EndOfText) -> Self {
        self.lock().end = Some(end);
        self
    }

    /// Every call samples `token` in place of its draw's, short of the end of text: a model whose
    /// sampling a request restricted to one token (`allowed_token_ids`), which a case reads back
    /// as text.
    #[must_use]
    pub fn with_token(self, token: u32) -> Self {
        self.lock().token = Some(token);
        self
    }

    /// Every request's text ends with [`EOS`] after `tokens` sampled tokens, counted from the
    /// first token sampled on its Philox stream.
    #[must_use]
    pub fn with_text_len(self, tokens: u64) -> Self {
        self.lock().text_len = Some(tokens);
        self
    }

    /// Responds to every batch with `output` instead of the fake's rule.
    #[must_use]
    pub fn with_output(self, output: OutputFn) -> Self {
        self.lock().output = Some(output);
        self
    }

    /// Fails every later call of request `id` with an error code and, for an `InputError`, the
    /// reason the rank states; `None` stops failing it.
    pub fn fail_calls(&self, id: RequestId, failure: Option<(ErrorCode, Option<String>)>) {
        let mut state = self.lock();
        match failure {
            Some(failure) => state.failing.insert(id, failure),
            None => state.failing.remove(&id),
        };
    }

    /// Ends every later copy with `ok: false`, or with `ok: true` again.
    pub fn fail_copies(&self, fail: bool) {
        self.lock().fail_copies = fail;
    }

    /// Holds every later batch until [`Self::release`] responds to it: a batch still on the device.
    pub fn hold(&self) {
        self.lock().holding = true;
    }

    /// Keeps the `Detach`es the workers stamp from now on until [`Self::return_detaches`], as
    /// workers return a stamped request from their own threads some time after it was handed.
    pub fn hold_detaches(&self) {
        self.lock().holding_detaches = true;
    }

    /// Returns every kept `Detach`, in the order they were stamped, and every later one at once
    /// again.
    pub fn return_detaches(&self) {
        let mut state = self.lock();
        state.holding_detaches = false;
        let stamped = std::mem::take(&mut state.held_detaches);
        if !stamped.is_empty() {
            state.send(Message::Submit(stamped));
        }
    }

    /// Responds to every held batch and every later batch at once again.
    pub fn resume(&self) {
        self.lock().holding = false;
        self.release(usize::MAX);
    }

    /// How many batches are held.
    pub fn held(&self) -> usize {
        self.lock().held.len()
    }

    /// Responds up to `count` held batches, oldest first; returns how many.
    pub fn release(&self, count: usize) -> usize {
        let mut state = self.lock();
        let count = count.min(state.held.len());
        for _ in 0..count {
            if let Some((sequence, batch)) = state.held.pop_front() {
                let result = state.execute(&batch);
                state.end(sequence, batch, result);
            }
        }
        count
    }

    /// Ends every held batch with `Error::Executor(message)`: its device was lost after it
    /// launched them (fatal to the scheduler). Returns how many.
    pub fn fail_held(&self, message: &str) -> usize {
        let mut state = self.lock();
        let held: Vec<(u64, ScheduleOutput)> = state.held.drain(..).collect();
        let count = held.len();
        for (sequence, batch) in held {
            state.end(sequence, batch, Err(Error::Executor(message.to_owned())));
        }
        count
    }

    /// Ends every held batch with a structured [`BatchFailure`] carrying source, protocol
    /// [`ErrorCode`], and fatality. Returns how many.
    pub fn fail_held_with(&self, failure: BatchFailure) -> usize {
        let mut state = self.lock();
        let held: Vec<(u64, ScheduleOutput)> = state.held.drain(..).collect();
        let count = held.len();
        for (sequence, batch) in held {
            state.end(sequence, batch, Err(Error::Batch(failure.clone())));
        }
        count
    }

    /// Every batch submitted, in submission order.
    pub fn submitted(&self) -> Vec<ScheduleOutput> {
        self.lock().submitted.clone()
    }

    /// Every completion passed to `map`, in order: the group, the slot, the request's number,
    /// the request and the completion.
    pub fn mapped(&self) -> Vec<(GroupId, u32, runtime::RequestId, Request, Completion)> {
        self.lock().mapped.clone()
    }

    /// Every request a group returned stamped, in order: the scheduler's and the `Finish` of
    /// each copy a group ran.
    pub fn stamps(&self) -> Vec<(GroupId, Request)> {
        self.lock().stamps.clone()
    }

    /// How many times the scheduler asked a group for a stamp ([`Executor::stamp`]): each ask is
    /// a round trip through the group's workers before what it stamps reaches the buffer pool.
    pub fn stamp_calls(&self) -> usize {
        self.lock().stamp_calls
    }

    /// The entries of `group`'s tables.
    pub fn entries(&self, group: GroupId) -> BTreeMap<Place, Entry> {
        self.lock()
            .groups
            .get(&group)
            .map(|tables| tables.entries.clone())
            .unwrap_or_default()
    }

    /// Freezes the `completed` sequence each group exposes to the buffer pool at its current
    /// value until [`Self::release_completed`], modelling device retirement lagging behind the
    /// scheduler's `Message::Output` or stamped `Detach`/`Release`.
    pub fn hold_completed(&self) {
        let mut state = self.lock();
        let snapshot = state
            .groups
            .iter()
            .map(|(group, tables)| (*group, tables.completed))
            .collect();
        state.held_completed = Some(snapshot);
    }

    /// Exposes every group's live `completed` sequence to the buffer pool again.
    pub fn release_completed(&self) {
        self.lock().held_completed = None;
    }

    /// `group`'s `completed` sequence: the last batch that ended with every earlier one ended.
    pub fn completed(&self, group: GroupId) -> u64 {
        let state = self.lock();
        if let Some(held) = &state.held_completed {
            return held.get(&group).copied().unwrap_or(0);
        }
        state
            .groups
            .get(&group)
            .map_or(0, |tables| tables.completed)
    }

    /// Every breach of A1 to A4 found so far.
    pub fn violations(&self) -> Vec<String> {
        self.lock().violations.clone()
    }

    /// The buffer pool took `request` under `id`: the request a completion of `id` responds. A
    /// request the workers stamp is checked against A2 here, as it enters the submission queue.
    pub(crate) fn taken(&self, id: runtime::RequestId, request: &Request) {
        let mut state = self.lock();
        state.requests.insert(id.0, request.clone());

        let plain = unstamped(request);
        for tables in state.groups.values_mut() {
            let record = tables
                .applied
                .iter_mut()
                .find(|(applied, number)| number.is_none() && *applied == plain);
            if let Some((_, number)) = record {
                *number = Some(id.0);
            }
        }
        let mut stamped = request.clone();
        let Some(after) = stamps(&mut stamped).map(std::mem::take) else {
            return;
        };

        // Its entries left every table (a commit's became read-only) before it was submitted.
        let mut breaches = Vec::new();
        for (group, tables) in &state.groups {
            let freezes = matches!(
                request,
                Request::Commit { .. } | Request::Seal { .. } | Request::Replicate { .. }
            );
            let holds = tables.entries.iter().any(|(place, entry)| {
                names(request, entry.owner, place.1, place.2) && (entry.writable || !freezes)
            });
            if holds {
                breaches.push(format!(
                    "{request:?} reached the submission queue while group {} holds its entries",
                    group.0
                ));
            }
        }

        // It carries the stamp of every group that applied it.
        state.unchecked.retain(|(group, applied)| {
            if *applied != plain {
                return true;
            }
            if !after.iter().any(|(stamped, _)| stamped == group) {
                breaches.push(format!(
                    "{request:?} reached the submission queue without the stamp of group {}",
                    group.0
                ));
            }
            false
        });
        state.violations.extend(breaches);
    }

    /// The buffer pool responded to request `id` with `completion`.
    pub(crate) fn responded(&self, id: runtime::RequestId, completion: &Completion) {
        self.lock()
            .responses
            .entry(id.0)
            .or_default()
            .push(completion.clone());
    }
}

impl State {
    fn violate(&mut self, breach: String) {
        self.violations.push(breach);
    }

    fn send(&self, message: Message) {
        // A scheduler that is gone takes nothing more.
        let _ = self.inbox.send(message);
    }

    /// The output of `batch`: the case's own, or the fake's rule with its knobs.
    fn execute(&mut self, batch: &ScheduleOutput) -> Result<BatchOutput, Error> {
        if let Some(output) = &self.output {
            return output(batch);
        }
        let mut output = output_of(batch, self.end);

        for (index, call) in output.calls.iter_mut().enumerate() {
            let draw = batch.columns.draws.get(sampling_row(batch, index));
            // The fixed token takes the place of what the draw chose, short of the end of text.
            let ended = draw
                .zip(self.end)
                .is_some_and(|(draw, end)| draw.position >= end.position);
            if let Some(token) = self.token
                && !call.tokens.is_empty()
                && !ended
            {
                call.tokens = vec![token];
                call.token_logprobs = vec![scored(token)];
            }
            if let Some(tokens) = self.text_len
                && !call.tokens.is_empty()
                && let Some(draw) = draw
            {
                let start = *self.text_starts.entry(draw.key).or_insert(draw.position);
                if draw.position >= start.saturating_add(tokens) {
                    call.tokens = vec![EOS];
                    call.token_logprobs = vec![scored(EOS)];
                }
            }
            if let Some((code, message)) = batch
                .requests
                .get(index)
                .and_then(|id| self.failing.get(id))
            {
                *call = failed(*code, message.clone());
            }
        }
        Ok(output)
    }

    /// Ends the batch numbered `sequence` with `result`: `completed` passes it once every
    /// earlier batch has ended, the copies it ran return their stamped `Finish` (failed with a
    /// failed batch), then its output.
    fn end(&mut self, sequence: u64, batch: ScheduleOutput, result: Result<BatchOutput, Error>) {
        let group = batch.group;
        let ok = !self.fail_copies && result.is_ok();
        let mut finished = Vec::new();
        if let Some(tables) = self.groups.get_mut(&group) {
            tables.ended.insert(sequence);
            while tables.ended.remove(&(tables.completed + 1)) {
                tables.completed += 1;
            }

            // A copy given up after it started is covered by the give-up's stamp and returns no
            // `Finish` of its own; a load or a clone that ended well awaits its response's entries.
            for copy in &mut tables.copies {
                if copy.started == Some(sequence) && !copy.ended {
                    copy.ended = true;
                    if !copy.given_up {
                        finished.push(Request::Finish {
                            copy: copy.id,
                            ok,
                            after: vec![(group, tables.launched)],
                        });
                    }
                }
            }
            tables.copies.retain(|copy| {
                let fills = matches!(copy.request, Request::Load { .. } | Request::Clone { .. });
                !copy.ended || (fills && ok && !copy.given_up)
            });
        }

        for finish in &finished {
            self.stamps.push((group, finish.clone()));
            self.unchecked.push((group, unstamped(finish)));
        }
        if !finished.is_empty() {
            self.send(Message::Submit(finished));
        }
        self.send(Message::Output(batch, result));
    }

    /// The breaches of A4 in `batch`: a token row writing a cache position, its live block or
    /// a kept checkpoint in a block its slot does not hold writable, or restoring a checkpoint
    /// its slot holds no entry for, which a rank refuses before it launches the batch
    /// (`engine::runner::causal_lm::wiring::state_copies`, `columns::fill_state`).
    fn unwritable(&self, batch: &ScheduleOutput) -> Vec<String> {
        let Some(tables) = self.groups.get(&batch.group) else {
            return Vec::new();
        };
        let writable = |slot: u32, class: u8, position: u32| {
            tables
                .entries
                .get(&(slot, class, position))
                .is_some_and(|entry| entry.writable)
        };
        let classes = self.cache.as_slice();

        let mut breaches = Vec::new();
        let rows = &batch.columns.rows;
        for call in &rows.calls {
            for token in offset(rows, call.rows.start)..offset(rows, call.rows.end) {
                let Some(position) = rows
                    .cache_positions
                    .get(token)
                    .and_then(|position| u32::try_from(*position).ok())
                else {
                    continue;
                };
                for &(class, tokens) in classes {
                    let block = position / tokens.max(1);
                    if !writable(call.slot, class, block) {
                        breaches.push(format!(
                            "batch {} writes position {position} of slot {} in block {block} of \
                             class {class}, which the slot does not hold writable",
                            batch.id.0, call.slot
                        ));
                    }
                }
            }
        }
        if let Some((class, tokens)) = self.checkpoints {
            for copy in &batch.columns.state_copies {
                let held = tables
                    .entries
                    .contains_key(&(copy.slot, class, copy.position));
                if !held {
                    breaches.push(format!(
                        "batch {} restores the checkpoint of position {} of slot {}, which the \
                         slot does not hold",
                        batch.id.0, copy.position, copy.slot
                    ));
                }
            }
            // Every row of a model that keeps a recurrent state reads and writes its live page,
            // position 0 of the state class's table.
            for call in &rows.calls {
                if !writable(call.slot, class, 0) {
                    breaches.push(format!(
                        "batch {} writes the live page of slot {}, which the slot does not hold \
                         writable",
                        batch.id.0, call.slot
                    ));
                }
            }
            let _ = tokens;
        }
        breaches
    }

    /// The breaches of A1's reading side in `batch`: a token row whose earlier positions of a
    /// full-history class lie in a block its slot holds no entry for. A rank reads those keys
    /// through the slot's table at launch, so the entries must be there when the batch is
    /// submitted.
    fn unheld(&self, batch: &ScheduleOutput) -> Vec<String> {
        let Some(tables) = self.groups.get(&batch.group) else {
            return Vec::new();
        };
        let rows = &batch.columns.rows;

        let mut breaches = Vec::new();
        for call in &rows.calls {
            // The call's first cache position: every position before it is history it reads.
            let first = (offset(rows, call.rows.start)..offset(rows, call.rows.end))
                .filter_map(|token| rows.cache_positions.get(token))
                .filter_map(|position| u32::try_from(*position).ok())
                .min();
            let Some(first) = first.filter(|first| *first > 0) else {
                continue;
            };
            for &(class, tokens) in &self.history {
                let blocks = first.div_ceil(tokens.max(1));
                let missing = (0..blocks)
                    .find(|block| !tables.entries.contains_key(&(call.slot, class, *block)));
                if let Some(block) = missing {
                    breaches.push(format!(
                        "batch {} reads position {} of slot {} in block {block} of class \
                         {class}, which the slot holds no entry for",
                        batch.id.0,
                        block * tokens,
                        call.slot
                    ));
                }
            }
        }
        breaches
    }

    /// A completion of the pool that responds to no request: a `Move` repoints every entry that
    /// names its page to its destination and returns `Moved` with the group's stamp; a `Freed`
    /// states pages no entry may name any more.
    fn unsolicited(&mut self, group: GroupId, completion: Completion) {
        let Some(tables) = self.groups.get_mut(&group) else {
            return self.violate(format!(
                "group {} is not this executor's, which cannot apply {completion:?}",
                group.0
            ));
        };
        match completion {
            // A rank carries a move out with the next batch it runs, as a worker does.
            Completion::Move { id, page, to, .. } => tables.moves.push((id, page, to, false)),
            Completion::Repoint { id, page, to, .. } => {
                tables.moves.push((id, page, Location::Page(to), true))
            }
            Completion::Freed { pages } => {
                let named = tables
                    .entries
                    .iter()
                    .filter(|(_, entry)| entry.pages.iter().any(|page| pages.contains(page)))
                    .map(|(place, _)| *place)
                    .collect::<Vec<_>>();
                // The old places freed, no completion names them as their blocks' any more.
                tables.carried.retain(|from, to| {
                    !pages
                        .iter()
                        .any(|page| (page.arena, page.offset) == *from || page == to)
                });
                for place in named {
                    self.violate(format!(
                        "group {} is told the pages of entry {place:?} are free while it names them",
                        group.0
                    ));
                }
            }
            other => self.violate(format!(
                "group {} is passed {other:?} with no request",
                group.0
            )),
        }
    }

    /// The entries `request`'s `completion` gives, with the owner and the number of the request
    /// that named their positions: `(class, position, pages, writable)` each. `None` for a
    /// completion that gives none; the copies of a `Copy` are queued here.
    #[expect(
        clippy::type_complexity,
        reason = "an entry is stated in the storage interface's own terms"
    )]
    fn given(
        &mut self,
        group: GroupId,
        id: runtime::RequestId,
        request: &Request,
        completion: &Completion,
    ) -> Option<(OwnerId, runtime::RequestId, Vec<(u8, u32, Vec<Page>, bool)>)> {
        let tables = self.groups.get_mut(&group)?;
        match (request, completion) {
            // A step's new blocks, writable, at the positions of their classes' tables.
            (Request::Grow { .. }, Completion::Place { owner, blocks, .. }) => {
                let entries = blocks
                    .iter()
                    .map(|(class, position, pages)| (*class, *position, pages.clone(), true));
                Some((*owner, id, entries.collect()))
            }
            (
                Request::Pin {
                    owner, class, at, ..
                },
                Completion::Pinned { blocks, .. },
            ) => {
                let entries = blocks.iter().zip(*at..);
                let entries = entries.map(|(pages, at)| (*class, at, pages.clone(), false));
                Some((*owner, id, entries.collect()))
            }
            (
                Request::Take {
                    owner, class, at, ..
                },
                Completion::Taken { blocks },
            ) => {
                let entries = blocks.iter().zip(*at..);
                let entries = entries.map(|(pages, at)| (*class, at, pages.clone(), false));
                Some((*owner, id, entries.collect()))
            }
            // The crossing's pages, read-only: the block is valid in the group's memories.
            (
                Request::Replicate {
                    owner, class, at, ..
                },
                Completion::Replicated { pages },
            ) => Some((*owner, id, vec![(*class, *at, pages.clone(), false)])),
            // An import's blocks, a page each in the order of its tables, writable.
            (Request::Import { owner, tables, .. }, Completion::Imported { pages }) => {
                let positions = tables
                    .iter()
                    .flat_map(|&(class, at, count)| (at..at + count).map(move |at| (class, at)));
                let entries = positions
                    .zip(pages)
                    .map(|((class, at), page)| (class, at, vec![*page], true));
                Some((*owner, id, entries.collect()))
            }
            (_, Completion::Copy { to, .. }) => {
                tables.copies.push(Copying {
                    id,
                    request: request.clone(),
                    to: to.clone(),
                    started: None,
                    ended: false,
                    given_up: false,
                });
                None
            }
            (
                Request::Finish { copy, .. },
                Completion::Loaded | Completion::Cloned | Completion::Duplicate,
            ) => {
                let at = tables
                    .copies
                    .iter()
                    .position(|copying| copying.id == *copy)?;
                let copying = tables.copies.remove(at);
                match copying.request {
                    // A loaded block is read-only, a duplicate too; a clone is the owner's to write.
                    Request::Load {
                        owner, class, at, ..
                    } => {
                        let entries = copying.to.iter().zip(at..);
                        let entries = entries.map(|(page, at)| (class, at, vec![*page], false));
                        Some((owner, copying.id, entries.collect()))
                    }
                    Request::Clone {
                        owner, class, at, ..
                    } => {
                        let writable = *completion == Completion::Cloned;
                        Some((owner, copying.id, vec![(class, at, copying.to, writable)]))
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }
}

impl FakeExecutor {
    /// Checks and applies one completion of an [`Executor::map`] call, in the call's order.
    fn map_one(
        &self,
        group: GroupId,
        slot: u32,
        id: runtime::RequestId,
        request: Option<Request>,
        completion: Completion,
    ) {
        let mut state = self.lock();
        let Some(request) = request else {
            return state.unsolicited(group, completion);
        };
        state
            .mapped
            .push((group, slot, id, request.clone(), completion.clone()));
        // The queue pair passes a response whole, or the part of it whose positions no later
        // request of its owner took away (`Pair::map`, superseded entries).
        let responses = match (state.requests.get(&id.0), state.responses.get(&id.0)) {
            (Some(asked), Some(responded)) => responded
                .iter()
                .any(|responded| part_of((&request, &completion), (asked, responded))),
            _ => false,
        };
        if !responses {
            state.violate(format!(
                "group {} is passed {completion:?} for {request:?} as the response to request {}, \
                 which the buffer pool did not respond so",
                group.0, id.0
            ));
        }
        if matches!(completion, Completion::Attached { .. }) {
            return;
        }

        let Some((owner, from, entries)) = state.given(group, id, &request, &completion) else {
            if !matches!(completion, Completion::Copy { .. }) {
                state.violate(format!(
                    "group {} is passed {completion:?} for {request:?}, which gives it no entry",
                    group.0
                ));
            }
            return;
        };

        let mut breaches = Vec::new();
        if let Some(tables) = state.groups.get_mut(&group) {
            for (class, position, pages, writable) in entries {
                // A1: a stamped request that names the entry and was taken after this completion's
                // request, or is not taken yet, makes the completion stale.
                let stale = tables.applied.iter().any(|(applied, number)| {
                    names(applied, owner, class, position) && number.is_none_or(|n| n > from.0)
                });
                if stale {
                    breaches.push(format!(
                        "group {} is passed the completion of request {} after a request that \
                         names position {position} of class {class} of owner {}",
                        group.0, from.0, owner.0
                    ));
                }
                let place = (slot, class, position);
                // A crossing into a memory of a group that holds the entry already leaves it.
                let crossed = matches!(completion, Completion::Replicated { .. })
                    && tables
                        .entries
                        .get(&place)
                        .is_some_and(|held| held.owner == owner);
                if crossed {
                    continue;
                }
                if tables.entries.contains_key(&place) {
                    breaches.push(format!(
                        "group {} is given position {position} of class {class} in slot {slot}, \
                         which holds an entry",
                        group.0
                    ));
                }
                let pages = pages
                    .into_iter()
                    .map(|page| {
                        let place = (page.arena, page.offset);
                        tables.carried.get(&place).copied().unwrap_or(page)
                    })
                    .collect();
                let entry = Entry {
                    pages,
                    writable,
                    owner,
                    from,
                };
                tables.entries.insert(place, entry);
            }
        }
        state.violations.extend(breaches);
    }
}

impl Executor for FakeExecutor {
    fn submit(&self, batch: ScheduleOutput) {
        let mut state = self.lock();
        let breaches = state.unwritable(&batch);
        state.violations.extend(breaches);
        let breaches = state.unheld(&batch);
        state.violations.extend(breaches);
        state.submitted.push(batch.clone());

        let Some(tables) = state.groups.get_mut(&batch.group) else {
            let message = format!(
                "batch {} names group {}, which this executor does not serve",
                batch.id.0, batch.group.0
            );
            state.violate(message.clone());
            state.send(Message::Output(batch, Err(Error::Executor(message))));
            return;
        };
        tables.launched += 1;
        let sequence = tables.launched;
        for copy in tables
            .copies
            .iter_mut()
            .filter(|copy| copy.started.is_none())
        {
            copy.started = Some(sequence);
        }
        // The moves waiting for a batch: every entry that names a moved page names its new
        // place, and each move's `Moved` returns stamped with this batch.
        let mut moved = Vec::new();
        for (id, page, to, read_only) in std::mem::take(&mut tables.moves) {
            if let Location::Page(raw_to) = to {
                let to = if read_only {
                    tables
                        .carried
                        .get(&(raw_to.arena, raw_to.offset))
                        .copied()
                        .unwrap_or(raw_to)
                } else {
                    raw_to
                };
                if !(read_only && (to.arena, to.offset) == (page.arena, page.offset)) {
                    let mut holders = 0usize;
                    for entry in tables.entries.values_mut() {
                        let mut repointed = false;
                        for held in &mut entry.pages {
                            if *held == page {
                                *held = to;
                                repointed = true;
                            }
                        }
                        if repointed && read_only {
                            entry.writable = false;
                        }
                        if entry.pages.contains(&to) {
                            holders += 1;
                        }
                    }
                    if holders > 1 {
                        for entry in tables.entries.values_mut() {
                            if entry.pages.contains(&to) {
                                entry.writable = false;
                            }
                        }
                    }
                    for carried in tables.carried.values_mut() {
                        if *carried == page {
                            *carried = to;
                        }
                    }
                    tables.carried.insert((page.arena, page.offset), to);
                }
            }
            moved.push(Request::Moved {
                id,
                ok: true,
                after: vec![(batch.group, sequence)],
            });
        }
        if !moved.is_empty() {
            state.send(Message::Submit(moved));
        }

        if state.holding {
            state.held.push_back((sequence, batch));
            return;
        }
        let result = state.execute(&batch);
        state.end(sequence, batch, result);
    }

    fn map(&self, group: GroupId, mappings: Vec<Mapping>) {
        for mapping in mappings {
            self.map_one(
                group,
                mapping.slot,
                mapping.id,
                mapping.request,
                mapping.completion,
            );
        }
    }

    fn stamp(&self, group: GroupId, requests: Vec<Request>) {
        let mut state = self.lock();
        state.stamp_calls += 1;
        let mut stamped = Vec::with_capacity(requests.len());
        for mut request in requests {
            let Some(tables) = state.groups.get_mut(&group) else {
                state.violate(format!(
                    "group {} is not this executor's, which cannot stamp {request:?}",
                    group.0
                ));
                continue;
            };
            match &request {
                Request::Release { .. } | Request::Detach { .. } | Request::Lend { .. } => {
                    let named = |place: &Place, entry: &Entry| {
                        names(&request, entry.owner, place.1, place.2)
                    };
                    tables.entries.retain(|place, entry| !named(place, entry));
                }
                Request::Commit { .. } | Request::Seal { .. } | Request::Replicate { .. } => {
                    for (place, entry) in &mut tables.entries {
                        if names(&request, entry.owner, place.1, place.2) {
                            entry.writable = false;
                        }
                    }
                }
                // A give-up: a copy no batch started never runs, one that started runs on under
                // this stamp, and one whose own `Finish` returned is ended already.
                Request::Finish {
                    copy, ok: false, ..
                } => {
                    if let Some(at) = tables.copies.iter().position(|queued| queued.id == *copy) {
                        if tables.copies[at].started.is_none() {
                            tables.copies.remove(at);
                        } else if !tables.copies[at].ended {
                            tables.copies[at].given_up = true;
                        }
                    }
                }
                Request::Attach { .. }
                | Request::Pin { .. }
                | Request::Take { .. }
                | Request::Clone { .. }
                | Request::Evict { .. }
                | Request::EvictHost { .. }
                | Request::Load { .. }
                | Request::Store { .. }
                | Request::Save { .. }
                | Request::Restore { .. }
                | Request::Prefetch { .. }
                | Request::List
                | Request::SetTarget { .. }
                | Request::Import { .. }
                | Request::Grow { .. }
                | Request::Reply { .. }
                | Request::Moved { .. }
                | Request::Finish { ok: true, .. }
                | Request::Instance
                | Request::Lease { .. }
                | Request::Owners
                | Request::SwapOut { .. }
                | Request::Admission { .. } => {
                    state.violate(format!(
                        "group {} is passed {request:?}, which a worker does not stamp",
                        group.0
                    ));
                    continue;
                }
            }

            tables.applied.push((unstamped(&request), None));
            let launched = tables.launched;
            if let Some(after) = stamps(&mut request) {
                after.push((group, launched));
            }
            state.stamps.push((group, request.clone()));
            state.unchecked.push((group, unstamped(&request)));
            stamped.push(request);
        }
        if state.holding_detaches {
            let (detaches, others): (Vec<Request>, Vec<Request>) = stamped
                .into_iter()
                .partition(|request| matches!(request, Request::Detach { .. }));
            state.held_detaches.extend(detaches);
            stamped = others;
        }
        if !stamped.is_empty() {
            state.send(Message::Submit(stamped));
        }
    }
}

/// Whether `given` (a request and the completion passed for it) is the pool's response
/// `responded` to it, or a part of it: a `Place` of some of its blocks (for the request or the
/// item of it the `Place` answers), a `Pin` of a run of its keys with the blocks pinned for
/// them, or the blocks one batch of a streaming follow landed, which the queue pair passes as
/// an import of exactly those blocks.
fn part_of(given: (&Request, &Completion), responded: (&Request, &Completion)) -> bool {
    if given == responded {
        return true;
    }
    match (given, responded) {
        (
            (
                Request::Import {
                    owner,
                    tables,
                    lender,
                    follow: false,
                    ..
                },
                Completion::Imported { pages },
            ),
            (
                Request::Import {
                    owner: of,
                    lender: from,
                    follow: true,
                    ..
                },
                Completion::Followed {
                    blocks,
                    pages: landed,
                    ..
                },
            ),
        ) => {
            owner == of
                && lender == from
                && pages == landed
                && tables.len() == blocks.len()
                && tables
                    .iter()
                    .zip(blocks)
                    .all(|(&(class, at, count), &(of_class, position))| {
                        (class, at, count) == (of_class, position, 1)
                    })
        }
        (
            (
                request,
                Completion::Place {
                    owner,
                    through,
                    blocks,
                },
            ),
            (
                asked,
                Completion::Place {
                    owner: of,
                    through: reached,
                    blocks: placed,
                },
            ),
        ) => {
            item_of(request, asked)
                && owner == of
                && through == reached
                && blocks.iter().all(|block| placed.contains(block))
        }
        (
            (
                Request::Pin {
                    owner,
                    class,
                    at,
                    keys,
                },
                Completion::Pinned { blocks, host },
            ),
            (
                Request::Pin {
                    owner: of,
                    class: of_class,
                    at: from,
                    keys: asked,
                },
                Completion::Pinned {
                    blocks: pinned,
                    host: held,
                },
            ),
        ) => {
            let Some(start) = at.checked_sub(*from).map(|start| start as usize) else {
                return false;
            };
            let end = start + keys.len();
            owner == of
                && class == of_class
                && host == held
                && keys.len() == blocks.len()
                && end <= pinned.len()
                && asked.get(start..end) == Some(keys.as_slice())
                && pinned.get(start..end) == Some(blocks.as_slice())
        }
        (
            (
                Request::Take {
                    owner,
                    session,
                    lent,
                    class,
                    at,
                    count,
                },
                Completion::Taken { blocks },
            ),
            (
                Request::Take {
                    owner: of,
                    session: of_session,
                    lent: of_lent,
                    class: of_class,
                    at: from,
                    ..
                },
                Completion::Taken { blocks: taken },
            ),
        ) => {
            let Some(start) = at.checked_sub(*from).map(|start| start as usize) else {
                return false;
            };
            let end = start + (*count as usize);
            owner == of
                && session == of_session
                && lent == of_lent
                && class == of_class
                && *count as usize == blocks.len()
                && end <= taken.len()
                && taken.get(start..end) == Some(blocks.as_slice())
        }
        _ => false,
    }
}

/// Whether `given` is the request `asked`, or the request of one of its items: a `Grow` of
/// several items is answered item by item, and its `Place` is passed with its item's request.
fn item_of(given: &Request, asked: &Request) -> bool {
    match (given, asked) {
        (
            Request::Grow {
                group,
                stamp,
                items,
            },
            Request::Grow {
                group: of,
                stamp: at,
                items: all,
            },
        ) if items.len() == 1 => group == of && stamp == at && all.contains(&items[0]),
        _ => given == asked,
    }
}

/// `batch` responded to by the fake's rule: a token call samples [`draw_token`] of its last row's
/// draw ([`SAMPLED`] plus its place when the row has none), `end.token` from `end.position` on,
/// and nothing when that row's logits are not wanted; it reports as committed the tokens of a
/// prompt chunk and the token a progress call chose, and scores every prompt target its tokens
/// name. A media call completes, and the last call of its request (its row's `call` the last of
/// its `calls`) copies the request's artifact into a sealed memory file (`proto::MappedMedia`), as
/// the rank that ran it holds the container it muxed. A case's own [`OutputFn`] starts from this
/// to change some calls and keep the rest.
pub fn output_of(batch: &ScheduleOutput, end: Option<EndOfText>) -> BatchOutput {
    let token = matches!(batch.function.as_ref(), "prefill" | "decode" | "verify");
    let calls = (0..batch.requests.len()).map(|index| {
        if token {
            sampled(batch, index, end)
        } else {
            media(batch, index)
        }
    });
    BatchOutput {
        calls: calls.collect(),
        timing: TimingCounters {
            device_us: if token && !batch.requests.is_empty() {
                1_000
            } else {
                0
            },
            ..TimingCounters::default()
        },
        forward_stats: None,
    }
}

/// Call `index` of a token batch.
fn sampled(batch: &ScheduleOutput, index: usize, end: Option<EndOfText>) -> CallOutput {
    let columns = &batch.columns;
    let rows = &columns.rows;
    let row = sampling_row(batch, index);
    let mut output = completed(Vec::new(), 0);

    // The prompt tokens the call's tokens score, in input order; a prompt chunk commits its
    // tokens.
    if let Some(call) = rows.calls.get(index) {
        let tokens = offset(rows, call.rows.start)..offset(rows, call.rows.end);
        if !batch.shape.mode.is_progress() {
            output.committed = u32::try_from(tokens.len()).unwrap_or(u32::MAX);
        }
        let targets = tokens.filter_map(|token| columns.targets.get(token).copied());
        let targets = targets.filter_map(|target| u32::try_from(target).ok());
        output.prompt_logprobs = targets.map(scored).collect();
    }

    if rows.logits_rows.get(row).is_some_and(|logits| *logits < 0) {
        return output;
    }
    let token = match (columns.draws.get(row), end) {
        (Some(draw), Some(end)) if draw.position >= end.position => end.token,
        (Some(draw), _) => draw_token(*draw),
        (None, _) => SAMPLED + u32::try_from(index).unwrap_or(0),
    };
    output.tokens = vec![token];
    output.token_logprobs = vec![scored(token)];
    if batch.shape.mode.is_progress() {
        output.committed = 1;
    }
    output
}

/// Call `index` of a media batch, from its row.
fn media(batch: &ScheduleOutput, index: usize) -> CallOutput {
    let mut output = completed(Vec::new(), 0);
    let Some(row) = batch.media.get(index) else {
        return output;
    };
    if row.call.saturating_add(1) == row.calls {
        let payload = format!("hlse-fake-video request={}", row.request.0);
        match publish(payload.as_bytes()) {
            Ok(media) => output.media_output = Some(media),
            Err(_) => return failed(ErrorCode::ResourceError, None),
        }
    }
    output
}

/// A call that completed with `tokens`, committing `committed` positions.
fn completed(tokens: Vec<u32>, committed: u32) -> CallOutput {
    CallOutput {
        status: CallStatus::Ok,
        error_code: None,
        error_message: None,
        tokens,
        committed,
        token_logprobs: Vec::new(),
        prompt_logprobs: Vec::new(),
        media_output: None,
    }
}

/// Copies `bytes` into a sealed memory file, as a worker's media host holds an artifact for the
/// scheduler to hand on.
fn publish(bytes: &[u8]) -> Result<engine::batch::MediaOutput, String> {
    let medium = proto::MappedMedia::copy(bytes)
        .map_err(|error| format!("holding the artifact: {error}"))?;
    Ok(engine::batch::MediaOutput {
        media: std::sync::Arc::new(medium),
        content_type: "video/mp4".to_owned(),
    })
}

/// A call that failed with `code`; only an input error states its reason.
fn failed(code: ErrorCode, message: Option<String>) -> CallOutput {
    CallOutput {
        status: CallStatus::Error,
        error_code: Some(code),
        error_message: message.filter(|_| code == ErrorCode::InputError),
        ..completed(Vec::new(), 0)
    }
}

/// The row of call `index` that samples: the last of the rows the call owns, or row `index`
/// when the columns state no rows for it.
fn sampling_row(batch: &ScheduleOutput, index: usize) -> usize {
    let call = batch.columns.rows.calls.get(index);
    let last = call.and_then(|call| call.rows.end.checked_sub(1));
    last.map_or(index, |row| row as usize)
}

/// The first token of row `row`, from the packed query offsets.
fn offset(rows: &Rows, row: u32) -> usize {
    let offset = rows.query_offsets.get(row as usize).copied().unwrap_or(0);
    usize::try_from(offset).unwrap_or(0)
}

/// Whether `request` names the entry of `owner` at `position` of `class`: a `Release` its
/// positions, a `Commit` and a `Replicate` its one, a `Detach` and a `Lend` every entry of the
/// owner.
fn names(request: &Request, owner: OwnerId, class: u8, position: u32) -> bool {
    match *request {
        Request::Release {
            owner: named,
            class: of,
            at,
            count,
            ..
        } => named == owner && of == class && position.checked_sub(at).is_some_and(|n| n < count),
        Request::Commit {
            owner: named,
            class: of,
            at,
            ..
        }
        | Request::Seal {
            owner: named,
            class: of,
            at,
            ..
        }
        | Request::Replicate {
            owner: named,
            class: of,
            at,
            ..
        } => named == owner && of == class && at == position,
        Request::Detach { owner: named, .. } | Request::Lend { owner: named, .. } => named == owner,
        _ => false,
    }
}

/// The stamps of a request a worker stamps; `None` for every other request.
fn stamps(request: &mut Request) -> Option<&mut Stamps> {
    match request {
        Request::Detach { after, .. }
        | Request::Release { after, .. }
        | Request::Commit { after, .. }
        | Request::Seal { after, .. }
        | Request::Lend { after, .. }
        | Request::Finish { after, .. }
        | Request::Replicate { after, .. } => Some(after),
        Request::Attach { .. }
        | Request::Pin { .. }
        | Request::Take { .. }
        | Request::Clone { .. }
        | Request::Evict { .. }
        | Request::EvictHost { .. }
        | Request::Load { .. }
        | Request::Store { .. }
        | Request::Save { .. }
        | Request::Restore { .. }
        | Request::Prefetch { .. }
        | Request::List
        | Request::SetTarget { .. }
        | Request::Import { .. }
        | Request::Grow { .. }
        | Request::Reply { .. }
        | Request::Moved { .. }
        | Request::Instance
        | Request::Lease { .. }
        | Request::Owners
        | Request::SwapOut { .. }
        | Request::Admission { .. } => None,
    }
}

/// `request` without its stamps: what every group is passed and returns, stamps apart.
fn unstamped(request: &Request) -> Request {
    let mut request = request.clone();
    if let Some(after) = stamps(&mut request) {
        after.clear();
    }
    request
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use crossbeam_channel::{Receiver, unbounded};
    use engine::batch::philox::DrawAddress;
    use engine::batch::{BatchId, Columns, Row, Shape, StepMode};
    use storage::Key;

    use super::*;

    const A: GroupId = GroupId(0);
    /// The KV class, four tokens a block.
    const KV: u8 = 0;
    const OWNER: OwnerId = OwnerId(1);
    const SLOT: u32 = 3;

    fn fake() -> (FakeExecutor, Receiver<Message>) {
        let (inbox, messages) = unbounded();
        (FakeExecutor::new(&[A], vec![(KV, 4)], inbox), messages)
    }

    /// A token batch of one call per `(request, slot, cache positions, draw position)`: one row
    /// each, sampling on the request's own stream at the draw position.
    fn batch(
        id: u64,
        function: &'static str,
        calls: &[(u64, u32, Vec<i32>, u64)],
    ) -> ScheduleOutput {
        let mut rows = Rows {
            query_offsets: vec![0],
            ..Rows::default()
        };
        let mut draws = Vec::new();
        for (index, (request, slot, positions, draw)) in (0..).zip(calls) {
            rows.calls.push(Row {
                slot: *slot,
                function: Cow::Borrowed(function),
                cache_group: 0,
                rows: index..index + 1,
            });
            rows.positions.extend(positions);
            rows.cache_positions.extend(positions);
            rows.seq_lens
                .push(positions.last().map_or(0, |last| last + 1));
            rows.query_offsets.push(rows.cache_positions.len() as i32);
            rows.logits_rows.push(index as i32);
            draws.push(DrawAddress {
                key: *request,
                position: *draw,
            });
        }
        let tokens = rows.cache_positions.len() as u32;
        ScheduleOutput {
            id: BatchId(id),
            group: A,
            function: Cow::Borrowed(function),
            kernels: 0,
            schedule: 0,
            revision: 0,
            copy_budget: 0,
            shape: Shape::step(
                "prefill",
                StepMode::PREFILL_OUTPUT,
                calls.len() as u32,
                tokens,
            ),
            requests: calls.iter().map(|call| RequestId(call.0)).collect(),
            columns: Columns {
                rows,
                draws,
                ..Columns::default()
            },
            media: Vec::new(),
            new_slots: Vec::new(),
        }
    }

    fn output(messages: &Receiver<Message>) -> (ScheduleOutput, Result<BatchOutput, Error>) {
        match messages.try_recv() {
            Ok(Message::Output(batch, output)) => (batch, output),
            other => panic!("expected an output, got {other:?}"),
        }
    }

    fn submitted(messages: &Receiver<Message>) -> Vec<Request> {
        match messages.try_recv() {
            Ok(Message::Submit(requests)) => requests,
            other => panic!("expected stamped requests, got {other:?}"),
        }
    }

    /// Plays the buffer pool: request `id` was taken and responded to with `completion`.
    fn respond(fake: &FakeExecutor, id: u64, request: &Request, completion: &Completion) {
        fake.taken(runtime::RequestId(id), request);
        fake.responded(runtime::RequestId(id), completion);
    }

    /// Plays the scheduler: the pool responded to request `id`, and the response is mapped on `A`.
    fn mapped(fake: &FakeExecutor, id: u64, request: Request, completion: Completion) {
        respond(fake, id, &request, &completion);
        fake.map(
            A,
            vec![Mapping {
                slot: SLOT,
                id: runtime::RequestId(id),
                request: Some(request),
                completion,
            }],
        );
    }

    /// The owner attached in `SLOT`, holding writable blocks at positions 0 and 1 (units 5 and 6)
    /// and a pinned one at position 2 (unit 7).
    fn attached(fake: &FakeExecutor) {
        let attach = Request::Attach {
            owner: OWNER,
            group: A,
        };
        mapped(fake, 1, attach, Completion::Attached { slot: SLOT });
        let grow = Request::Grow {
            group: A,
            stamp: 1,
            items: vec![(OWNER, vec![(KV, 8)])],
        };
        let place = Completion::Place {
            owner: OWNER,
            through: 8,
            blocks: vec![(KV, 0, vec![page(0, 5)]), (KV, 1, vec![page(0, 6)])],
        };
        mapped(fake, 2, grow, place);
        let pin = Request::Pin {
            owner: OWNER,
            class: KV,
            at: 2,
            keys: vec![Key([1; 32])],
        };
        let pinned = Completion::Pinned {
            blocks: vec![vec![page(0, 7)]],
            host: 0,
        };
        mapped(fake, 3, pin, pinned);
    }

    /// The 128 KiB page at index `at` of arena `arena`.
    fn page(arena: u32, at: u64) -> Page {
        Page {
            arena,
            offset: at << 17,
            bytes: 1 << 17,
        }
    }

    /// The stamps a request carries.
    fn after(request: &Request) -> Stamps {
        stamps(&mut request.clone()).cloned().unwrap_or_default()
    }

    fn release(at: u32) -> Request {
        Request::Release {
            owner: OWNER,
            class: KV,
            at,
            count: 1,
            after: Vec::new(),
        }
    }

    #[test]
    fn a_call_samples_its_last_rows_draw_and_text_ends_where_it_is_told() {
        let (fake, messages) = fake();
        let fake = fake.with_end(EndOfText::at(20));
        let mut decode = batch(1, "decode", &[(1, 1, vec![9], 10), (2, 2, vec![19], 20)]);
        fake.submit(decode.clone());

        let (_, responded) = output(&messages);
        let responded = responded.unwrap();
        responded.check(&decode).unwrap();
        let drawn = draw_token(DrawAddress {
            key: 1,
            position: 10,
        });
        assert_eq!(responded.calls[0].tokens, vec![drawn]);
        assert_eq!(responded.calls[0].committed, 1);
        assert_eq!(responded.calls[1].tokens, vec![EOS], "the text ends at 20");

        // A chunk whose logits are not wanted samples nothing.
        decode.id = BatchId(2);
        decode.columns.rows.logits_rows[0] = -1;
        fake.submit(decode);
        let (_, responded) = output(&messages);
        assert!(responded.unwrap().calls[0].tokens.is_empty());
    }

    #[test]
    fn a_held_batch_is_responded_to_on_release_and_the_group_completes_it_then() {
        let (fake, messages) = fake();
        fake.hold();
        fake.submit(batch(1, "decode", &[(1, 1, Vec::new(), 1)]));
        fake.submit(batch(2, "decode", &[(1, 1, Vec::new(), 2)]));
        assert!(messages.try_recv().is_err());
        assert_eq!((fake.held(), fake.completed(A)), (2, 0));

        assert_eq!(fake.release(1), 1);
        let (responded, result) = output(&messages);
        assert_eq!((responded.id, result.is_ok()), (BatchId(1), true));
        assert_eq!(fake.completed(A), 1);

        assert_eq!(fake.fail_held("the device was lost"), 1);
        let (responded, result) = output(&messages);
        assert_eq!(responded.id, BatchId(2));
        assert!(
            matches!(result, Err(Error::Executor(message)) if message == "the device was lost")
        );
        assert_eq!(fake.completed(A), 2);
    }

    #[test]
    fn a_failing_request_fails_its_calls_with_their_code() {
        let (fake, messages) = fake();
        let refusal = Some((ErrorCode::InputError, Some("bad image".to_owned())));
        fake.fail_calls(RequestId(2), refusal);
        let decode = batch(1, "decode", &[(1, 1, Vec::new(), 1), (2, 2, Vec::new(), 1)]);
        fake.submit(decode.clone());

        let responded = output(&messages).1.unwrap();
        responded.check(&decode).unwrap();
        assert_eq!(responded.calls[0].status, CallStatus::Ok);
        assert_eq!(responded.calls[1].status, CallStatus::Error);
        assert_eq!(responded.calls[1].error_code, Some(ErrorCode::InputError));
        assert_eq!(
            responded.calls[1].error_message.as_deref(),
            Some("bad image")
        );
    }

    #[test]
    fn entries_go_where_their_request_named_and_leave_with_a_stamped_request() {
        let (fake, messages) = fake();
        attached(&fake);
        let entries = fake.entries(A);
        let expected = |unit, writable, from| Entry {
            pages: vec![page(0, unit)],
            writable,
            owner: OWNER,
            from: runtime::RequestId(from),
        };
        assert_eq!(entries[&(SLOT, KV, 0)], expected(5, true, 2));
        assert_eq!(entries[&(SLOT, KV, 1)], expected(6, true, 2));
        assert_eq!(entries[&(SLOT, KV, 2)], expected(7, false, 3));

        // One batch launched: what is stamped now carries its sequence.
        fake.submit(batch(1, "decode", &[(1, SLOT, vec![4], 5)]));
        output(&messages).1.unwrap();
        let commit = Request::Commit {
            owner: OWNER,
            class: KV,
            at: 0,
            key: Key([2; 32]),
            tokens: 4,
            after: Vec::new(),
        };
        fake.stamp(A, vec![release(1), commit]);

        let stamped = submitted(&messages);
        assert!(stamped.iter().all(|request| after(request) == vec![(A, 1)]));
        let entries = fake.entries(A);
        assert!(
            !entries[&(SLOT, KV, 0)].writable,
            "the commit marked it read-only"
        );
        assert!(
            !entries.contains_key(&(SLOT, KV, 1)),
            "the release removed it"
        );
        assert!(fake.violations().is_empty(), "{:?}", fake.violations());
    }

    #[test]
    fn a_copy_runs_with_the_next_batch_and_its_load_gives_read_only_entries() {
        let (fake, messages) = fake();
        let load = Request::Load {
            owner: OWNER,
            class: KV,
            at: 4,
            keys: vec![Key([1; 32]), Key([2; 32])],
        };
        let copy = Completion::Copy {
            group: A,
            keys: vec![Key([1; 32]), Key([2; 32])],
            from: vec![page(3, 0), page(3, 1)],
            to: vec![page(0, 8), page(0, 9)],
            encodings: None,
            parts: Vec::new(),
        };
        mapped(&fake, 10, load, copy);
        assert!(
            fake.entries(A).is_empty(),
            "a load's entries wait for its response"
        );

        fake.submit(batch(1, "decode", &[(2, 4, Vec::new(), 1)]));
        let finish = Request::Finish {
            copy: runtime::RequestId(10),
            ok: true,
            after: vec![(A, 1)],
        };
        assert_eq!(submitted(&messages), vec![finish.clone()]);
        output(&messages).1.unwrap();

        mapped(&fake, 11, finish, Completion::Loaded);
        let entries = fake.entries(A);
        assert_eq!(entries[&(SLOT, KV, 4)].pages, vec![page(0, 8)]);
        assert_eq!(entries[&(SLOT, KV, 5)].pages, vec![page(0, 9)]);
        assert!(entries.values().all(|entry| !entry.writable));
        assert!(fake.violations().is_empty(), "{:?}", fake.violations());
    }

    #[test]
    fn a_copy_given_up_before_a_batch_starts_it_never_runs() {
        let (fake, messages) = fake();
        fake.fail_copies(true);
        let clone = Request::Clone {
            owner: OWNER,
            class: KV,
            at: 4,
            key: Key([1; 32]),
        };
        let copy = Completion::Copy {
            group: A,
            keys: vec![Key([1; 32])],
            from: vec![page(0, 2)],
            to: vec![page(0, 8)],
            encodings: None,
            parts: Vec::new(),
        };
        mapped(&fake, 10, clone, copy);

        let give_up = Request::Finish {
            copy: runtime::RequestId(10),
            ok: false,
            after: Vec::new(),
        };
        fake.stamp(A, vec![give_up]);
        let stamped = submitted(&messages);
        assert_eq!(after(&stamped[0]), vec![(A, 0)]);

        fake.submit(batch(1, "decode", &[(2, 4, Vec::new(), 1)]));
        output(&messages).1.unwrap();
        assert!(
            messages.try_recv().is_err(),
            "the copy returns no `Finish` of its own"
        );
    }

    #[test]
    fn a_row_writing_a_block_its_slot_does_not_hold_writable_is_a_violation() {
        let (fake, _messages) = fake();
        attached(&fake);

        // Positions 0 to 7 lie in the two allocated blocks.
        fake.submit(batch(1, "prefill", &[(1, SLOT, (0..8).collect(), 8)]));
        assert!(fake.violations().is_empty(), "{:?}", fake.violations());

        // Position 8 lies in the pinned block, position 12 in none.
        fake.submit(batch(2, "decode", &[(1, SLOT, vec![8], 9)]));
        fake.submit(batch(3, "decode", &[(1, SLOT, vec![12], 13)]));
        let violations = fake.violations();
        assert_eq!(violations.len(), 2, "{violations:?}");
        assert!(violations[0].contains("block 2"));
        assert!(violations[1].contains("block 3"));
    }

    #[test]
    fn a_stamped_request_is_submitted_once_it_left_every_table_with_every_stamp() {
        let (fake, messages) = fake();
        attached(&fake);

        // Submitted without passing through the group, which still holds the entry.
        fake.taken(runtime::RequestId(20), &release(2));
        assert_eq!(fake.violations().len(), 1);

        // Stamped by the group, then submitted without the stamp.
        fake.stamp(A, vec![release(2)]);
        submitted(&messages);
        fake.taken(runtime::RequestId(21), &release(2));
        assert_eq!(fake.violations().len(), 2);
        assert!(fake.violations()[1].contains("without the stamp of group 0"));

        // Stamped and submitted with the stamp.
        fake.stamp(A, vec![release(0)]);
        let stamped = submitted(&messages);
        fake.taken(runtime::RequestId(22), &stamped[0]);
        assert_eq!(fake.violations().len(), 2, "{:?}", fake.violations());
    }

    #[test]
    fn a_completion_is_mapped_only_as_the_pool_responded_to_it_and_never_stale() {
        let (fake, messages) = fake();
        attached(&fake);
        // A grow of the block at position `at`, and its place at `unit`.
        let allocate = |at: u32| Request::Grow {
            group: A,
            stamp: 1,
            items: vec![(OWNER, vec![(KV, (at + 1) * 4)])],
        };
        let allocated = |at: u32, unit| Completion::Place {
            owner: OWNER,
            through: (at + 1) * 4,
            blocks: vec![(KV, at, vec![page(0, unit)])],
        };

        // A completion the buffer pool did not write.
        fake.map(
            A,
            vec![Mapping {
                slot: SLOT,
                id: runtime::RequestId(30),
                request: Some(allocate(9)),
                completion: allocated(9, 12),
            }],
        );
        assert_eq!(fake.violations().len(), 1);

        // A response mapped after a release of its position was passed to the group.
        respond(&fake, 31, &allocate(7), &allocated(7, 10));
        fake.stamp(A, vec![release(7)]);
        submitted(&messages);
        fake.map(
            A,
            vec![Mapping {
                slot: SLOT,
                id: runtime::RequestId(31),
                request: Some(allocate(7)),
                completion: allocated(7, 10),
            }],
        );
        assert_eq!(fake.violations().len(), 2);
        assert!(fake.violations()[1].contains("after a request that names position 7"));

        // A release taken before the request that allocates its position again.
        fake.stamp(A, vec![release(6)]);
        let stamped = submitted(&messages);
        fake.taken(runtime::RequestId(32), &stamped[0]);
        mapped(&fake, 33, allocate(6), allocated(6, 11));
        assert_eq!(fake.violations().len(), 2, "{:?}", fake.violations());
    }

    #[test]
    fn text_ends_after_its_length_on_each_stream_and_a_case_output_replaces_the_rule() {
        let (fake, messages) = fake();
        let fake = fake.with_text_len(2);
        let mut tokens = Vec::new();
        for position in 10..13 {
            fake.submit(batch(position, "decode", &[(1, 1, Vec::new(), position)]));
            tokens.extend(output(&messages).1.unwrap().calls[0].tokens.clone());
        }
        let drawn = |position| draw_token(DrawAddress { key: 1, position });
        assert_eq!(tokens, vec![drawn(10), drawn(11), EOS]);

        let empty = Arc::new(|_: &ScheduleOutput| Ok(BatchOutput::default()));
        let fake = fake.with_output(empty);
        fake.submit(batch(13, "decode", &[(1, 1, Vec::new(), 13)]));
        assert_eq!(output(&messages).1.unwrap(), BatchOutput::default());
    }

    #[test]
    fn a_fixed_token_takes_the_draws_place_and_text_still_ends() {
        let (fake, messages) = fake();
        let fake = fake.with_token(97).with_text_len(2);
        let mut tokens = Vec::new();
        for position in 10..13 {
            fake.submit(batch(position, "decode", &[(1, 1, Vec::new(), position)]));
            tokens.extend(output(&messages).1.unwrap().calls[0].tokens.clone());
        }
        assert_eq!(tokens, vec![97, 97, EOS]);
    }

    #[test]
    fn a_copy_fails_with_the_knob_and_with_the_batch_that_ran_it() {
        let (fake, messages) = fake();
        let load = |id: u64| {
            let request = Request::Load {
                owner: OWNER,
                class: KV,
                at: 4,
                keys: vec![Key([1; 32])],
            };
            let copy = Completion::Copy {
                group: A,
                keys: vec![Key([1; 32])],
                from: vec![page(3, 0)],
                to: vec![page(0, 8)],
                encodings: None,
                parts: Vec::new(),
            };
            mapped(&fake, id, request, copy);
        };
        let failed = |id: u64, sequence| {
            vec![Request::Finish {
                copy: runtime::RequestId(id),
                ok: false,
                after: vec![(A, sequence)],
            }]
        };

        fake.fail_copies(true);
        load(10);
        fake.submit(batch(1, "decode", &[(2, 4, Vec::new(), 1)]));
        assert_eq!(submitted(&messages), failed(10, 1));
        output(&messages).1.unwrap();

        fake.fail_copies(false);
        load(11);
        fake.hold();
        fake.submit(batch(2, "decode", &[(2, 4, Vec::new(), 2)]));
        fake.fail_held("the device was lost");
        assert_eq!(submitted(&messages), failed(11, 2));
    }

    #[test]
    fn a_row_requires_its_slots_writable_live_page() {
        const STATE: u8 = 2;
        let (fake, _messages) = fake();
        let fake = fake.with_checkpoints(STATE, 4);
        let attach = Request::Attach {
            owner: OWNER,
            group: A,
        };
        mapped(&fake, 1, attach, Completion::Attached { slot: SLOT });

        // A decode of a slot that holds no live page of its recurrent state.
        fake.submit(batch(2, "decode", &[(1, SLOT, Vec::new(), 4)]));
        let violations = fake.violations();
        assert_eq!(violations.len(), 1, "{violations:?}");
        assert!(violations[0].contains("live page"));
    }
}
