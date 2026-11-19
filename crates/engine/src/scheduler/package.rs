//! The schedule a scheduler calls (`specs/design.md` §4.4): the implementation of
//! `uniserve::schedule::Schedule` registered at `"schedule"`, found through a
//! [`registry::Registry`] of the built-in package `arrival` and the deployment's module, which
//! covers it at the same key when it registers a schedule of its own.
//!
//! Every step the scheduler hands the schedule a [`Queue`]: its running requests and the waiting
//! requests whose admission has not started, each in arrival order, and its worker groups that
//! serve requests, numbered from zero in the order the scheduler lists them; and a [`Budget`]:
//! the step's tokens and calls and the captured buckets. A request's fields
//! (`pending`, `generated`, `priority`, ...) are read back through the registry's host,
//! [`Records`], which holds them for the duration of the call. `pick` returns each group's batch;
//! [`checked`] holds it to the interface, and the step forms its batches from what passes.
//!
//! What a schedule returns is checked before any of it is used, and a value the interface does
//! not allow is the package's fault, as a trap or exhausted fuel is ([`Fault`]): the step forms
//! nothing, and the scheduler serves the schedule a trial kept, or a fresh instance of the serving
//! one ([`Schedule::recover`]).
//!
//! The schedule lives in a [`Binding`]: a kernel generation that changes the deployment's module
//! switches it at a step boundary and keeps the one it replaced until the commit.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::{Arc, Mutex};

use proto::request::RequestId;
use registry::{Binding, Module, Registry};
use service::lock;
use uniserve::options::Options;
use uniserve::request::{Request as View, RequestId as ViewId};
use uniserve::schedule::{Batch, Block, BlockId, Bucket, Budget, Group, Queue, Shortage, Victim};
use uniserve::time::Instant as Moment;

use crate::batch::Phase;

use super::{Request, RequestStatus, Scheduler, monotonic_nanos};

/// The interface a schedule is registered under, and the key the scheduler calls.
const INTERFACE: &str = "Schedule";
const KEY: &str = "schedule";

/// The methods of `Schedule` in their declaration order (`uniserve::schedule`).
const PICK: u32 = 0;
const PREEMPT: u32 = 1;

/// The memory a schedule's instance may grow to: a step's queue of a few thousand requests and
/// the package's own soft state.
const MEMORY: usize = 256 << 20;

/// A fault of the schedule: what ends the instance that serves.
#[derive(Debug)]
pub enum Fault {
    /// The call failed through the registry: the module did not load, the instance trapped or
    /// ran past its fuel, the implementation returned an error, or its result did not decode.
    Package(registry::Error),
    /// The schedule returned a value the interface does not allow (`specs/design.md` §4.4).
    Illegal(String),
}

impl fmt::Display for Fault {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Package(error) => error.fmt(formatter),
            Self::Illegal(reason) => write!(formatter, "the schedule returned {reason}"),
        }
    }
}

impl std::error::Error for Fault {}

/// The fields of a request record a schedule reads (`uniserve::base::RequestField`, in its
/// order): priority, arrival, last output, generated tokens, pending tokens.
#[derive(Clone, Copy, Debug, Default)]
struct Fields {
    priority: i32,
    arrived_at: u64,
    emitted_at: u64,
    generated: u32,
    pending: u32,
}

/// What the base answers a schedule's calls from during one call: the fields of every request
/// the queue states, the options that serve, and per group the positions of a request it holds.
#[derive(Debug, Default)]
pub(super) struct Answers {
    fields: HashMap<u64, Fields>,
    extras: HashMap<u64, Vec<(String, String)>>,
    options: Vec<u8>,
    hits: HashMap<(u32, u64), u32>,
}

/// The registry's host on a scheduler's thread: [`Answers`], shared by the built-in packages'
/// side and the module's, which the scheduler fills before each call.
#[derive(Clone, Debug, Default)]
pub(crate) struct Records(Arc<Mutex<Answers>>);

impl registry::Host for Records {
    fn request_field(&mut self, request: u64, field: u32) -> u64 {
        let answers = lock(&self.0);
        let Some(fields) = answers.fields.get(&request) else {
            return 0;
        };
        match field {
            // A priority crosses as the bits of its 64-bit extension.
            0 => i64::from(fields.priority) as u64,
            1 => fields.arrived_at,
            2 => fields.emitted_at,
            3 => u64::from(fields.generated),
            4 => u64::from(fields.pending),
            _ => 0,
        }
    }

    fn request_extra(&mut self, request: u64, name: &str) -> Option<String> {
        let answers = lock(&self.0);
        let extras = answers.extras.get(&request)?;
        extras
            .iter()
            .find(|(field, _)| field == name)
            .map(|(_, value)| value.clone())
    }

    fn queue_options(&mut self) -> Vec<u8> {
        lock(&self.0).options.clone()
    }

    fn group_hit(&mut self, group: u32, request: u64) -> u32 {
        lock(&self.0)
            .hits
            .get(&(group, request))
            .copied()
            .unwrap_or(0)
    }
}

/// One registry and the module it was made from, which a recovery makes again.
struct Served {
    registry: Registry<Records>,
    module: Option<Module>,
}

/// The schedule a scheduler serves, and the one a switch replaced until its commit.
pub(crate) struct Schedule {
    binding: Binding<Served>,
    /// What every registry's host answers from: one [`Answers`] per scheduler.
    records: Records,
    /// The fuel of each call into the deployment's module.
    fuel: u64,
    /// Whether the serving registry was made by [`Schedule::recover`] and has not completed a
    /// `pick` since: a fault of it then ends the scheduler.
    recovering: bool,
    /// Whether a fault made the schedule a switch kept serve again ([`Schedule::recover`]): the
    /// generation's rollback that follows finds it serving already.
    restored: bool,
    /// The calls that reached the schedule.
    pub calls: u64,
}

impl Schedule {
    /// The schedule of `module`, the deployment's, over the built-in package; the built-in
    /// package's alone without one. Each call into the module runs within `fuel`.
    ///
    /// # Errors
    ///
    /// The module's `main` fails or registers what does not link.
    pub(crate) fn new(module: Option<Module>, fuel: u64) -> Result<Self, Fault> {
        let records = Records::default();
        let served = served(module, &records, fuel)?;

        Ok(Self {
            binding: Binding::new(served),
            records,
            fuel,
            recovering: false,
            restored: false,
            calls: 0,
        })
    }

    /// The schedule of `module` serves from the next step on; the serving one is kept until
    /// [`Schedule::commit`] or [`Schedule::rollback`].
    ///
    /// # Errors
    ///
    /// The new registry's fault; the serving schedule is then untouched.
    pub(crate) fn switch(&mut self, module: Option<Module>) -> Result<(), Fault> {
        let next = served(module, &self.records, self.fuel)?;
        self.binding.prepare(next);
        self.binding.switch();
        self.recovering = false;
        self.restored = false;
        Ok(())
    }

    /// The schedule the last switch replaced serves again; it already does when a fault of the
    /// switched one restored it.
    ///
    /// # Errors
    ///
    /// No switch is kept to roll back to.
    pub(crate) fn rollback(&mut self) -> Result<(), super::Error> {
        if std::mem::take(&mut self.restored) {
            return Ok(());
        }
        match self.binding.rollback() {
            Some(_) => {
                self.recovering = false;
                Ok(())
            }
            None => Err(super::Error::InvalidRequest(
                "no replaced schedule is kept to roll back to".into(),
            )),
        }
    }

    /// The trial of the last switch ends in its favour: the schedule it replaced is dropped.
    pub(crate) fn commit(&mut self) {
        self.binding.commit();
        self.restored = false;
    }

    /// Whether a fault of the serving schedule can be recovered from: unless it was made by a
    /// recovery and has not completed a `pick` since.
    pub(crate) fn recoverable(&self) -> bool {
        !self.recovering
    }

    /// After a fault of the serving schedule: the one a switch kept serves again, or with none a
    /// fresh registry of the serving module.
    ///
    /// # Errors
    ///
    /// The fresh registry's fault; the faulted one then stays, and the scheduler fails.
    pub(crate) fn recover(&mut self) -> Result<(), Fault> {
        match self.binding.rollback() {
            Some(_) => self.restored = true,
            None => {
                let module = self.binding.serving().module.clone();
                let fresh = served(module, &self.records, self.fuel)?;
                *self.binding.serving_mut() = fresh;
            }
        }
        self.recovering = true;
        Ok(())
    }

    /// `pick` of the serving schedule on `queue` and `budget`, its fields answered from
    /// `answers`.
    fn pick(
        &mut self,
        answers: Answers,
        queue: &Queue,
        budget: &Budget,
    ) -> Result<Vec<Batch>, Fault> {
        *lock(&self.records.0) = answers;
        self.calls += 1;

        let batches = self
            .binding
            .serving_mut()
            .registry
            .call(INTERFACE, KEY, PICK, &(queue, budget))
            .map_err(Fault::Package)?;
        Ok(batches)
    }

    /// The serving schedule decided a step within the interface: a fault from here on can be
    /// recovered from again.
    fn decided(&mut self) {
        self.recovering = false;
    }

    /// `preempt` of the serving schedule on `queue` and `shortage`, its fields answered from
    /// `answers`.
    fn preempt(
        &mut self,
        answers: Answers,
        queue: &Queue,
        shortage: &Shortage,
    ) -> Result<Vec<Victim>, Fault> {
        *lock(&self.records.0) = answers;
        self.calls += 1;

        self.binding
            .serving_mut()
            .registry
            .call(INTERFACE, KEY, PREEMPT, &(queue, shortage))
            .map_err(Fault::Package)
    }
}

/// The registry of the built-in package `arrival` and `module`, each side answered from
/// `records`.
fn served(module: Option<Module>, records: &Records, fuel: u64) -> Result<Served, Fault> {
    let budget = registry::Budget {
        fuel,
        memory: MEMORY,
    };
    let registry = Registry::new(
        &[arrival::register],
        module.as_ref(),
        || records.clone(),
        budget,
    )
    .map_err(Fault::Package)?;

    Ok(Served { registry, module })
}

/// One piece of a step's work as the scheduler applies it: the request, the group by its index
/// in the scheduler's groups, and the tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Work {
    pub request: RequestId,
    pub group: usize,
    pub tokens: u32,
}

/// What a step's queue states beside the views: the scheduler's index of each group the queue
/// numbers, and the fields of each request it lists.
pub(super) struct Stated {
    /// By the queue's group number, the index of the group in the scheduler's groups.
    groups: Vec<usize>,
    /// The requests that run, with the queue's number of the group that holds each.
    running: HashMap<RequestId, Option<usize>>,
    /// The requests that wait.
    waiting: HashSet<RequestId>,
    fields: HashMap<u64, Fields>,
}

/// `batches`, as a schedule returned them for a queue that stated `stated`, held to the
/// interface (`specs/design.md` §4.4): every batch names a group of the queue; a request appears
/// at most once in the step and is one the queue lists; a running request computes on the group
/// that holds it; every work computes at least one token and no more than the request's
/// `pending()`; the tokens of the running requests' work are within `budget.tokens` and that work
/// within `budget.requests`. A waiting request's work starts its admission, which computes
/// nothing in this step, so the budget does not count it. The work, the batches' in turn: the
/// first of every batch in the order of the batches, then the second of every batch, and so on,
/// so that the order a schedule iterates in holds across groups, the admissions' among them.
///
/// # Errors
///
/// [`Fault::Illegal`] naming the first value the interface does not allow.
pub(super) fn checked(
    batches: &[Batch],
    stated: &Stated,
    budget: &Budget,
) -> Result<Vec<Work>, Fault> {
    let illegal = |reason: String| Err(Fault::Illegal(reason));
    let mut seen = HashSet::new();
    let mut work = Vec::new();
    let (mut tokens, mut computed) = (0u64, 0usize);

    for (number, batch) in batches.iter().enumerate() {
        let Some(&group) = stated.groups.get(batch.group) else {
            return illegal(format!(
                "a batch of group {}, of {} groups",
                batch.group,
                stated.groups.len()
            ));
        };
        for (position, entry) in batch.work.iter().enumerate() {
            let id = RequestId(entry.request.0);
            if !seen.insert(id) {
                return illegal(format!("request {} twice in one step", id.0));
            }
            let runs = match stated.running.get(&id) {
                Some(&held) if held != Some(batch.group) => {
                    return illegal(format!(
                        "request {} in group {}, which runs on group {held:?}",
                        id.0, batch.group
                    ));
                }
                Some(_) => true,
                None if stated.waiting.contains(&id) => false,
                None => return illegal(format!("request {}, which the queue does not list", id.0)),
            };
            let pending = stated.fields.get(&id.0).map_or(0, |fields| fields.pending);
            if entry.tokens == 0 || entry.tokens > pending {
                return illegal(format!(
                    "{} tokens of request {}, which has {pending} pending",
                    entry.tokens, id.0
                ));
            }
            if runs {
                tokens += u64::from(entry.tokens);
                computed += 1;
            }
            let work_of = Work {
                request: id,
                group,
                tokens: entry.tokens,
            };
            work.push(((position, number), work_of));
        }
    }

    if tokens > u64::from(budget.tokens) {
        return illegal(format!(
            "{tokens} tokens in a step whose budget is {}",
            budget.tokens
        ));
    }
    if computed > budget.requests as usize {
        return illegal(format!(
            "{computed} requests in a step whose budget is {}",
            budget.requests
        ));
    }
    work.sort_by_key(|(place, _)| *place);
    Ok(work.into_iter().map(|(_, work)| work).collect())
}

/// `victims`, as a schedule returned them for a shortage of `blocks` on a queue that stated
/// `stated`: every request one that runs, every block one the shortage stated.
///
/// # Errors
///
/// [`Fault::Illegal`] naming the first victim the shortage does not offer.
fn victims_checked(
    victims: Vec<Victim>,
    stated: &Stated,
    blocks: &HashSet<u64>,
) -> Result<Vec<Victim>, Fault> {
    for victim in &victims {
        match victim {
            Victim::Request(id) if !stated.running.contains_key(&RequestId(id.0)) => {
                return Err(Fault::Illegal(format!(
                    "victim request {}, which does not run",
                    id.0
                )));
            }
            Victim::Block(BlockId(id)) if !blocks.contains(id) => {
                return Err(Fault::Illegal(format!(
                    "victim block {id}, which the shortage did not state"
                )));
            }
            _ => {}
        }
    }
    Ok(victims)
}

/// The step's queue and budget, and the schedule's calls on them.
impl Scheduler {
    /// Whether `module`'s `main` registers what links over the built-in package: what a
    /// generation checks before its switch, so that a module that fails fails its preparation.
    ///
    /// # Errors
    ///
    /// The registry's refusal of the module.
    pub(crate) fn check_schedule(module: &Module) -> Result<(), Fault> {
        let fuel = proto::config::DEFAULT_SCHEDULE_FUEL.get();
        Schedule::new(Some(module.clone()), fuel).map(drop)
    }

    /// The groups a schedule sees: those whose workers serve a phase, by their index in the
    /// scheduler's groups.
    fn scheduled_groups(&self) -> Vec<usize> {
        (0..self.groups.len())
            .filter(|&index| self.groups[index].capacity.phases != 0)
            .collect()
    }

    /// The tokens `request`'s next call computes, as the schedule reads them (`pending()`): the
    /// prompt left for a prefill, one for a decode, one and its drafts for a verification, one
    /// for a media call; none while the step cannot form its call (its blocks or its consumer's
    /// window, [`Request::callable`]) or it has no call ready.
    fn pending(&self, request: &Request) -> u32 {
        let prompt_left = request
            .num_prompt_tokens
            .saturating_sub(request.num_computed_tokens.max(request.num_cached_tokens));

        if request.queued {
            return match request.is_video() {
                true => 1,
                false => prompt_left.max(1),
            };
        }
        // A request that waits for its transfer computes nothing.
        if request.status != RequestStatus::Running || !request.callable {
            return 0;
        }
        match request.ready_phases(&self.groups).next() {
            None => 0,
            Some(Phase::Prefill) => prompt_left.max(1),
            Some(Phase::Verify) => {
                let group = request.placement[Phase::Verify.index()].and_then(|id| self.group(id));
                let eos = group.map_or(&[][..], |group| &group.capacity.eos_token_ids[..]);
                1 + request.drafts(eos)
            }
            // A decode, a refill (which the base sizes) and a media call.
            Some(_) => 1,
        }
    }

    /// The fields of `request` a schedule reads.
    fn fields(&self, request: &Request) -> Fields {
        Fields {
            priority: request.input.priority(),
            arrived_at: monotonic_nanos(request.arrival),
            emitted_at: monotonic_nanos(request.last_progress),
            generated: if request.is_video() {
                0
            } else {
                request.generated()
            },
            pending: self.pending(request),
        }
    }

    /// The queue number of the group that holds running `request`: the group of its first
    /// placed phase.
    fn holder(request: &Request, groups: &[usize], all: &[super::WorkerGroup]) -> Option<usize> {
        let held = request.placement.iter().flatten().next()?;
        groups.iter().position(|&index| all[index].id() == *held)
    }

    /// The positions `group`'s free device memory still holds: the units its first cache class's
    /// regions have available, at the class's block size; unbounded for a group that holds no
    /// cache.
    fn free_positions(&self, group: &super::WorkerGroup) -> u32 {
        let units = self.kv.block_units(0, 0).unwrap_or(0).max(1);
        group
            .regions(0)
            .iter()
            .map(|&region| self.kv.available(usize::from(region)) / units)
            .min()
            .map_or(u32::MAX, |blocks| {
                blocks.saturating_mul(self.config.block_tokens.max(1))
            })
    }

    /// The step's queue, what it states, and what the schedule's calls are answered from.
    pub(super) fn queue(&self) -> (Queue, Stated, Answers) {
        let groups = self.scheduled_groups();
        let mut answers = Answers {
            options: uniserve::abi::encode(&self.options()).unwrap_or_default(),
            ..Answers::default()
        };
        let mut stated = Stated {
            groups: groups.clone(),
            running: HashMap::new(),
            waiting: HashSet::new(),
            fields: HashMap::new(),
        };

        let mut running: Vec<&Request> = self
            .running
            .iter()
            .filter_map(|id| self.requests.get(id))
            .filter(|request| request.status != RequestStatus::Finished)
            .collect();
        running.sort_by_key(|request| (request.arrival, request.id.0));
        // A waiting request whose admission is under way waits too: the step that names it again
        // asks its next round.
        let waiting: Vec<&Request> = self
            .waiting
            .iter()
            .filter_map(|id| self.requests.get(id))
            .filter(|request| request.queued && request.status != RequestStatus::Finished)
            .collect();

        let mut held: Vec<Vec<View>> = groups.iter().map(|_| Vec::new()).collect();
        let mut views = Vec::with_capacity(running.len());
        for request in running {
            let group = Self::holder(request, &groups, &self.groups);
            stated.running.insert(request.id, group);
            let fields = self.fields(request);
            stated.fields.insert(request.id.0, fields);
            if let Some(group) = group {
                held[group].push(View::new(ViewId(request.id.0), Some(group)));
                // The positions a running request reads that its group holds: what it computed.
                let positions = request.num_computed_tokens.max(request.num_cached_tokens);
                answers.hits.insert((group as u32, request.id.0), positions);
            }
            views.push(View::new(ViewId(request.id.0), group));
        }
        let mut queued = Vec::with_capacity(waiting.len());
        for request in waiting {
            stated.waiting.insert(request.id);
            stated.fields.insert(request.id.0, self.fields(request));
            queued.push(View::new(ViewId(request.id.0), None));
        }
        answers.fields.clone_from(&stated.fields);

        let groups: Vec<Group> = groups
            .iter()
            .zip(held)
            .enumerate()
            .map(|(number, (&index, running))| {
                Group::new(number, self.free_positions(&self.groups[index]), running)
            })
            .collect();
        let now = Moment::from_nanos(monotonic_nanos(std::time::Instant::now()));
        (Queue::new(views, queued, groups, now), stated, answers)
    }

    /// The step's budget: its tokens and calls, and the captured graph sizes as buckets whose
    /// step time is not measured.
    pub(super) fn step_budget(&self) -> Budget {
        let buckets = self
            .config
            .graph_tiers
            .iter()
            .map(|&tokens| Bucket {
                function: "forward".into(),
                tokens,
                requests: tokens,
                micros: 0,
            })
            .collect();
        Budget {
            tokens: self.budget.tokens,
            requests: u32::try_from(self.budget.calls).unwrap_or(u32::MAX),
            buckets,
        }
    }

    /// The options a schedule reads (`uniserve::options::Options`), as this scheduler holds them.
    fn options(&self) -> Options {
        let count = |value: usize| u32::try_from(value).unwrap_or(u32::MAX);
        Options {
            model: String::new(),
            max_model_len: self
                .groups
                .iter()
                .map(|group| group.capacity.max_model_len)
                .max()
                .unwrap_or(0),
            max_num_batched_tokens: self.budget.tokens,
            max_running_requests: count(self.config.max_running_requests),
            chunked_prefill_size: self.budget.chunk,
            tensor_parallel_size: 1,
            data_parallel_size: 1,
        }
    }

    /// The step's work: the schedule's `pick` on the step's queue, checked.
    ///
    /// # Errors
    ///
    /// The schedule's fault.
    pub(super) fn pick(&mut self) -> Result<Vec<Work>, Fault> {
        let (queue, stated, answers) = self.queue();
        let budget = self.step_budget();
        let batches = self.schedule.pick(answers, &queue, &budget)?;
        let work = checked(&batches, &stated, &budget)?;
        self.schedule.decided();
        Ok(work)
    }

    /// The victims of a shortage of `positions` positions of the group at `group` (its index in
    /// the scheduler's groups) over the shared blocks `blocks` no request holds: the schedule's
    /// `preempt`, checked.
    ///
    /// # Errors
    ///
    /// The schedule's fault.
    pub(super) fn victims(
        &mut self,
        group: usize,
        positions: u32,
        blocks: Vec<Block>,
    ) -> Result<Vec<Victim>, Fault> {
        let (queue, stated, answers) = self.queue();
        let number = stated
            .groups
            .iter()
            .position(|&index| index == group)
            .unwrap_or(0);
        let offered: HashSet<u64> = blocks.iter().map(|block| block.id().0).collect();
        let shortage = Shortage::new(number, positions, blocks);
        let victims = self.schedule.preempt(answers, &queue, &shortage)?;
        victims_checked(victims, &stated, &offered)
    }

    /// A fault of the serving schedule (SD §5.2 "Faults"): the schedule a trial kept serves again,
    /// or with none kept a fresh instance of the serving one, and the engine is told; a fault of
    /// a fresh instance before it completed a `pick`, or one whose recovery faults, fails the
    /// scheduler.
    pub(super) fn schedule_failed(&mut self, fault: Fault) {
        tracing::warn!(scheduler = self.index, %fault, "the schedule faulted");
        if self.schedule.recoverable() && self.schedule.recover().is_ok() {
            return self.emit(super::Output::ScheduleRolledBack(fault.to_string()));
        }
        self.fail(super::Error::Schedule(fault));
    }
}

#[cfg(test)]
mod tests {
    use uniserve::schedule::Work as Entry;

    use super::*;

    fn stated() -> Stated {
        let fields = |pending| Fields {
            pending,
            ..Fields::default()
        };
        Stated {
            groups: vec![0, 2],
            running: HashMap::from([(RequestId(1), Some(0)), (RequestId(2), Some(1))]),
            waiting: HashSet::from([RequestId(3)]),
            fields: HashMap::from([(1, fields(1)), (2, fields(5)), (3, fields(100))]),
        }
    }

    fn batch(group: usize, work: &[(u64, u32)]) -> Batch {
        let mut batch = Batch::new(&Group::new(group, 0, Vec::new()));
        batch.work = work
            .iter()
            .map(|&(request, tokens)| Entry {
                request: ViewId(request),
                tokens,
            })
            .collect();
        batch
    }

    fn budget(tokens: u32, requests: u32) -> Budget {
        Budget {
            tokens,
            requests,
            buckets: Vec::new(),
        }
    }

    #[test]
    fn a_step_within_the_interface_is_its_work_in_order() {
        let batches = [batch(0, &[(1, 1), (3, 64)]), batch(1, &[(2, 5)])];

        // The waiting request's tokens are not the step's: 6 tokens of a budget of 6.
        let work = checked(&batches, &stated(), &budget(6, 2)).unwrap();

        let entries: Vec<(u64, usize, u32)> = work
            .iter()
            .map(|work| (work.request.0, work.group, work.tokens))
            .collect();
        // The batches in turn: the first of each, then the second.
        assert_eq!(entries, [(1, 0, 1), (2, 2, 5), (3, 0, 64)]);
    }

    #[test]
    fn every_value_outside_the_interface_is_the_packages_fault() {
        let refused = [
            (
                "a group the queue does not number",
                vec![batch(2, &[(1, 1)])],
            ),
            ("tokens beyond pending", vec![batch(1, &[(2, 6)])]),
            ("no token", vec![batch(0, &[(1, 0)])]),
            (
                "a request twice",
                vec![batch(0, &[(3, 1)]), batch(1, &[(3, 1)])],
            ),
            (
                "a running request on another group",
                vec![batch(1, &[(1, 1)])],
            ),
            (
                "a request the queue does not list",
                vec![batch(0, &[(9, 1)])],
            ),
            (
                "more tokens than the budget",
                vec![batch(1, &[(2, 5)]), batch(0, &[(1, 1)])],
            ),
        ];
        for (what, batches) in refused {
            let result = checked(&batches, &stated(), &budget(5, 2));
            assert!(
                matches!(result, Err(Fault::Illegal(_))),
                "{what}: {result:?}"
            );
        }
    }

    #[test]
    fn the_running_requests_stay_within_the_budget_of_requests() {
        let batches = [batch(0, &[(1, 1), (3, 1)]), batch(1, &[(2, 1)])];
        let result = checked(&batches, &stated(), &budget(100, 1));
        assert!(matches!(result, Err(Fault::Illegal(_))), "{result:?}");
    }

    #[test]
    fn a_victim_is_a_running_request_or_a_block_the_shortage_stated() {
        let blocks = HashSet::from([7]);
        let named = vec![Victim::Block(BlockId(7)), Victim::Request(ViewId(2))];
        assert!(victims_checked(named, &stated(), &blocks).is_ok());

        for victim in [Victim::Block(BlockId(8)), Victim::Request(ViewId(3))] {
            let result = victims_checked(vec![victim], &stated(), &blocks);
            assert!(matches!(result, Err(Fault::Illegal(_))), "{victim:?}");
        }
    }
}
