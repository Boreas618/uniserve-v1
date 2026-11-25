//! A scheduler's executor: the [`Executor`] the scheduler hands its batches, completions and
//! stamps to, and [`WorkerExecutor`], the executor over the node's workers and peers.
//!
//! A scheduler hands its executor a batch to run, a completion of the buffer pool to map into a
//! group's device block tables, and requests for a group to stamp (the architecture documentation
//! §2.1, `Executor`). [`WorkerExecutor`] hands each to the node's [`Route`], which numbers the
//! jobs of the worker group they name and gives them to every rank of the group, the workers of
//! this node and the peers that hold its other ranks ([`peers`]), in the order they were passed,
//! and it returns what they produce to the scheduler as [`Message`]s on its one channel:
//!
//! - a batch's output arrives exactly once, as `Message::Output`: the runner's output, or the
//!   error of a batch the workers refused or failed;
//! - the `Finish` of each copy that ran with a batch arrives just before the batch's output, as
//!   one `Message::Submit`, each `Finish` stamped by the group with that batch. A batch that
//!   failed after copies had started with it carries a `Finish { ok: false }` for each
//!   (`worker::Error::finished`), sent the same way, so the scheduler learns that those copies
//!   ended instead of giving them up at its bound;
//! - the requests of a stamp arrive as one `Message::Submit` once every rank of the group has
//!   applied them to its device block tables, each with the group's stamp;
//! - a map sends nothing. A map or a stamp that fails leaves the group's device block tables
//!   without what the scheduler counts on: its failure arrives as `Message::Failed`, in its place
//!   among the group's messages, and the scheduler fails at once (SD §3.7).
//!
//! ## Threads and state
//!
//! The scheduler's thread calls `submit`, `map` and `stamp`, which hand the job to the node's
//! route and never wait for it. Each worker group of the scheduler has one waiter thread, which
//! takes the group's submissions in the order they were passed and blocks on each in turn until
//! it completes. The workers complete a group's jobs in that order, so a waiter never waits
//! behind a job that ended after a later one, and since it is the only thread that sends its
//! group's messages, they arrive in the order the group's jobs were done. Nothing runs on a
//! worker's thread: a waker would run there, and may only signal.
//!
//! [`WorkerExecutor`] owns the waiters: dropping it closes their channels and joins them once the
//! submissions they hold have completed. The node's route is shared with the control thread and
//! the node's other schedulers, whose groups are other groups.
//!
//! ## Shadow batches
//!
//! A generation update compares each kernel it replaces with the serving one on the batches the
//! scheduler serves (`worker::Worker::shadow`). The scheduler does not know of it: the engine's
//! control thread opens a pass of the prepared generation on a [`Shadow`], and while the pass is
//! open `submit` also hands the route each batch whose group and shape the pass has not shadowed
//! yet as a shadow batch of that generation, when its paired forward computes some of its calls:
//! those whose rows' contexts the group's scratch page set holds, from the first on
//! (`runner::step::Scratch`). A batch whose first call alone outgrows the set is served with no
//! shadow job, so the pass waits for one it can compare without slowing the steps it cannot. The pass responds once every shadow batch it started
//! has ended and it has paired a progress batch (a decode or a verification) of a scheduler that
//! forms them, so that the steps a scheduler serves most are compared even when the first
//! batches after the pass opens are prompts.
//!
//! A shadow batch of a prompt goes right after the batch it shadows; one of a decode or a
//! verification right before it: its paired forward reads the requests' state as the step finds
//! it, and writes only what the served step writes again after it or the scratch page set
//! (`runner::step`, paired forwards), so a model that keeps a recurrent state pairs its
//! decodes and verifications on the state they find.
//!
//! A shadow batch is a job of its own on every rank: one that fails, on one rank or on all,
//! fails the pass and nothing else. The batch it shadows is a job of its own too, served and
//! answered with its output as any batch is, and a paired forward's refused comparison is
//! surfaced only once the forward ended, so every rank makes the same launches either way.
//!
//! A rank takes a shadow batch's snapshot ahead of the batch's own step and computes its paired
//! forward on its worker's shadow thread, beside the steps after it (`worker::shadow`): the
//! shadow batch's submission completes once the forward ended, which each group's shadow waiter
//! waits for apart from the group's waiter, so no output of a later batch waits behind it. A
//! group's ranks compute one paired forward at a time over their scratch set and snapshot: no
//! batch of a group is shadowed while one of its shadow batches is in flight.
//!
//! A scheduler with no running request hands the pass no batch, and one whose running requests
//! form no progress batch while the pass is open hands it prompts alone: the control thread
//! bounds the pass (`process::generation::shadow`) and at the bound closes it on the batches it
//! shadowed ([`Shadow::close`]), or ends it unanswered when it shadowed none.
//!
//! While a generation is on trial and a probe judges `Model::forward` (`agreement`), the engine
//! keeps a trial open on the [`Shadow`] ([`Shadow::trial`]): a decode or a verification of each
//! group is shadowed once every [`TRIAL_PERIOD`], and its paired forward is computed by the kept
//! generation and by the one on trial, whose tokens the probe compares. A trial's shadow batch
//! answers no pass; its failure is logged.

pub(crate) mod messages;
pub mod peers;
pub(crate) mod route;
pub mod upstream;

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, Sender};
use service::lock;
use storage::runtime::{self, Completion, GroupId};

pub use self::route::Route;
pub use self::upstream::{Operate, Upstream};
use crate::batch::{Batch, BatchOutput, Shape};
use crate::runner::step::Scratch;
pub use crate::scheduler::Executor;
use crate::scheduler::{Error, Message};
use crate::worker::completion::{Status, Submission};

/// The executor of one scheduler's worker groups over the node's workers and peers (module
/// documentation).
pub(crate) struct WorkerExecutor {
    /// The route of each worker group's jobs to its ranks: shared with the control thread and
    /// the node's other schedulers.
    route: Arc<Route>,
    /// Per worker group of the scheduler, in the order given: the group and the channel of its
    /// waiter.
    waiters: Vec<(GroupId, Sender<Wait>)>,
    /// The waiters' threads, joined when the executor is dropped.
    threads: Vec<JoinHandle<()>>,
    /// The pass the engine opens over this scheduler's batches while it prepares a generation.
    shadow: Arc<Mutex<Shadow>>,
}

/// One submission a group's waiter waits for, in the order the job was passed to the group's
/// ranks, with what the scheduler is sent once it completes. A job the route refused carries the
/// refusal in place of its submission.
enum Wait {
    /// A batch: the `Finish` of each copy that ran with it goes to the scheduler as
    /// `Message::Submit`, then its output as `Message::Output`. Shared via `Arc` with local
    /// workers so the batch is never deep-cloned across the dispatch/completion cycle.
    Batch(Arc<Batch>, crate::worker::Result<Submission>),
    /// A shadow batch of the pass numbered here: its result goes to the pass.
    Shadow(u64, crate::worker::Result<Submission>),
    /// The map of the completion of the request numbered here: nothing is sent.
    Map(runtime::RequestId, crate::worker::Result<Submission>),
    /// A stamp: its requests go to the scheduler as `Message::Submit`.
    Stamp(crate::worker::Result<Submission>),
}

impl WorkerExecutor {
    /// The executor of a scheduler whose worker groups are `groups`, over `route`, the node's,
    /// with one waiter thread per group, which sends what the group's ranks return to the
    /// scheduler's channel `inbox`. `shadow` is the pass the engine opens over this scheduler's
    /// batches; the engine keeps a clone of it.
    ///
    /// A job of a group that is not one of `groups` is refused without reaching the route: it
    /// holds other schedulers' groups too.
    ///
    /// # Errors
    ///
    /// [`Error::Executor`] for no group, a group given twice, or a waiter thread that cannot
    /// start.
    pub(crate) fn new(
        route: Arc<Route>,
        groups: &[GroupId],
        inbox: Sender<Message>,
        shadow: Arc<Mutex<Shadow>>,
    ) -> Result<Self, Error> {
        let twice = groups
            .iter()
            .enumerate()
            .any(|(index, group)| groups[..index].contains(group));
        if groups.is_empty() || twice {
            return Err(Error::Executor(format!(
                "a scheduler's executor is given the worker groups {groups:?}: none, or one twice"
            )));
        }

        // Built as the waiters start, so a thread that cannot start leaves the ones before it to
        // be joined by `Drop`.
        let mut built = Self {
            route,
            waiters: Vec::with_capacity(groups.len()),
            threads: Vec::with_capacity(groups.len()),
            shadow,
        };
        for &group in groups {
            let (waits, waiting) = crossbeam_channel::unbounded();
            let (shadows, shadowing) = crossbeam_channel::unbounded();
            let inbox = inbox.clone();
            let passed = Arc::clone(&built.shadow);

            // A shadow batch's submission completes once its paired forward ended, beside the
            // steps after it: its own thread waits for it, so no output of a later batch waits
            // behind it.
            let thread = std::thread::Builder::new()
                .name(format!("group-{}-shadows", group.0))
                .spawn(move || ended(group, &shadowing, &passed))
                .map_err(|error| {
                    Error::Executor(format!(
                        "the shadow waiter of worker group {} did not start: {error}",
                        group.0
                    ))
                })?;
            built.threads.push(thread);

            let thread = std::thread::Builder::new()
                .name(format!("group-{}", group.0))
                .spawn(move || wait(group, &waiting, &inbox, &shadows))
                .map_err(|error| {
                    Error::Executor(format!(
                        "the waiter of worker group {} did not start: {error}",
                        group.0
                    ))
                })?;
            built.waiters.push((group, waits));
            built.threads.push(thread);
        }
        Ok(built)
    }

    /// Hands a job of `group` to the route through `hand`, unless `group` is not one of the
    /// scheduler's.
    fn hand(
        &self,
        group: GroupId,
        hand: impl FnOnce(&Route) -> crate::worker::Result<Submission>,
    ) -> crate::worker::Result<Submission> {
        if self.waiters.iter().any(|(served, _)| *served == group) {
            return hand(&self.route);
        }

        Err(crate::worker::Error::Invalid(format!(
            "worker group {} is not one of this scheduler's",
            group.0
        )))
    }

    /// Gives `wait` to the waiter of `group`. A job of a group that is not the scheduler's was
    /// refused, and its refusal reaches the scheduler through the first group's waiter, since
    /// no group's order binds it.
    fn send(&self, group: GroupId, wait: Wait) {
        let waiter = self
            .waiters
            .iter()
            .find(|(served, _)| *served == group)
            .or_else(|| self.waiters.first());

        // A waiter ends only once its channel is closed, which `Drop` alone does: the send
        // fails only for a waiter that ended abnormally, whose own end is reported there.
        if let Some((_, waits)) = waiter
            && waits.send(wait).is_err()
        {
            tracing::error!(group = group.0, "a worker group's waiter has ended");
        }
    }
}

impl Executor for WorkerExecutor {
    /// Hands `batch` to the ranks of its group, and while a shadow pass is open, a shadow batch
    /// of it right after when the pass has not shadowed its group and shape. The batch is kept
    /// for its `Message::Output`; the ranks take a copy.
    fn submit(&self, batch: Batch) {
        let group = batch.group;
        let barren = |shape: &Shape| self.route.barren(group, shape);
        let shadow = lock(&self.shadow).shadow(&batch, &barren);
        let before = batch.shape.mode.progress;

        // A decode's or a verification's shadow batch computes before the batch, on the state
        // the batch finds (module documentation).
        let shadowed = |executor: &Self, shadow: Option<(u64, Batch)>| {
            if let Some((pass, shadow)) = shadow {
                let submission = executor.hand(group, |route| route.shadow(shadow));
                executor.send(group, Wait::Shadow(pass, submission));
            }
        };
        let shadow = match before {
            true => {
                shadowed(self, shadow);
                None
            }
            false => shadow,
        };

        let batch = Arc::new(batch);
        let submission = self.hand(group, |route| route.submit_shared(Arc::clone(&batch)));
        let served = submission.is_ok();
        self.send(group, Wait::Batch(batch, submission));
        if served {
            shadowed(self, shadow);
        }
    }

    fn map(
        &self,
        group: GroupId,
        slot: u32,
        id: runtime::RequestId,
        request: Option<runtime::Request>,
        completion: Completion,
    ) {
        let submission = self.hand(group, |route| {
            route.map(group, slot, id, request, completion)
        });
        self.send(group, Wait::Map(id, submission));
    }

    fn stamp(&self, group: GroupId, requests: Vec<runtime::Request>) {
        if requests.is_empty() {
            return;
        }

        let submission = self.hand(group, |route| route.stamp(group, requests));
        self.send(group, Wait::Stamp(submission));
    }
}

impl Drop for WorkerExecutor {
    fn drop(&mut self) {
        // A waiter ends once its channel is closed and the submissions in it have completed.
        self.waiters.clear();

        for thread in self.threads.drain(..) {
            if thread.join().is_err() {
                tracing::error!("a worker group's waiter panicked");
            }
        }
    }
}

/// The waiter of worker group `group`: waits for each of the group's submissions in the order
/// they were passed and sends the scheduler what each returns ([`Wait`]), until its channel is
/// closed and empty. A map or a stamp that failed is sent as `Message::Failed`, and the
/// scheduler stops on it.
fn wait(
    group: GroupId,
    waits: &Receiver<Wait>,
    inbox: &Sender<Message>,
    shadows: &Sender<(u64, crate::worker::Result<Submission>)>,
) {
    // A scheduler that stopped reads nothing more: what it is sent then is dropped.
    for wait in waits {
        match wait {
            Wait::Batch(batch, submission) => {
                // A failed batch's `Finish`es are those of the copies that had started with it.
                let (output, finished) = match returned(submission) {
                    Ok((output, finished)) => (Ok(output), finished),
                    Err((failure, finished)) => (Err(failure), finished),
                };

                if !finished.is_empty() {
                    let _ = inbox.send(Message::Submit(finished));
                }
                let batch = Arc::try_unwrap(batch).unwrap_or_else(|shared| (*shared).clone());
                let _ = inbox.send(Message::Output(batch, output.map_err(Error::Executor)));
            }

            Wait::Shadow(pass, submission) => {
                // The group's shadow waiter ends it; it closes once this waiter ended.
                let _ = shadows.send((pass, submission));
            }

            Wait::Map(id, submission) => {
                if let Err((failure, _)) = returned(submission) {
                    let failure = format!(
                        "the completion of request {} was not mapped into worker group {}'s \
                         device block tables: {failure}",
                        id.0, group.0
                    );
                    tracing::error!(group = group.0, %failure, "a map failed");
                    let _ = inbox.send(Message::Failed(Error::Executor(failure)));
                }
            }

            Wait::Stamp(submission) => match returned(submission) {
                Ok((_, stamped)) => {
                    let _ = inbox.send(Message::Submit(stamped));
                }
                Err((failure, _)) => {
                    let failure = format!(
                        "worker group {} did not apply and stamp requests: {failure}",
                        group.0
                    );
                    tracing::error!(group = group.0, %failure, "a stamp failed");
                    let _ = inbox.send(Message::Failed(Error::Executor(failure)));
                }
            },
        }
    }
}

/// The shadow waiter of worker group `group`: waits for each shadow batch's submission in the
/// order the group's waiter passes them, and tells the pass how it ended ([`Shadow::ended`]),
/// until the waiter ended and the channel is empty.
fn ended(
    group: GroupId,
    shadows: &Receiver<(u64, crate::worker::Result<Submission>)>,
    shadow: &Mutex<Shadow>,
) {
    for (pass, submission) in shadows {
        let result = returned(submission)
            .map(|_| ())
            .map_err(|(failure, _)| failure);
        if pass == TRIAL_PASS
            && let Err(failure) = &result
        {
            tracing::warn!(group = group.0, %failure, "a trial's paired batch failed");
        }
        lock(shadow).ended(group, pass, result);
    }
}

/// What a submission returned once it completed: a batch's output and the requests the group's
/// workers hand back for the submission queue; or the failure in words, the refusal of a job the
/// route did not take included, with the `Finish { ok: false }` of each copy that had started
/// with a failed batch, which the group's workers applied and stamped
/// (`worker::Error::finished`; none for any other failure).
fn returned(
    submission: crate::worker::Result<Submission>,
) -> Result<(BatchOutput, Vec<runtime::Request>), (String, Vec<runtime::Request>)> {
    match submission.map(|submission| submission.wait()) {
        Ok(Status::Success(returned)) => Ok(returned),
        Ok(Status::Failed(fault)) => {
            let finished = fault
                .downcast_ref::<crate::worker::Error>()
                .map_or_else(Vec::new, |error| error.finished().to_vec());
            Err((fault.to_string(), finished))
        }
        Ok(Status::Cancelled) => Err((
            "the workers closed before they ran the job".to_owned(),
            Vec::new(),
        )),
        Err(refused) => Err((refused.to_string(), refused.finished().to_vec())),
    }
}

/// The shadow pass of a generation update over one scheduler's batches (module documentation),
/// shared behind a lock by the engine's control thread, which opens and ends it, the scheduler's
/// executor, which shadows batches while it is open, and the group waiters, which report how
/// each shadow batch ended.
///
/// A pass shadows the batches passed while it is open whose paired forward computes some of
/// their calls ([`Shadow::pairs`]), each group and shape once, and closes
/// once its shadow batches have all ended and one of them was a progress batch, when the
/// scheduler forms progress batches at all ([`Shadow::open`]). A shadow batch ends only after the
/// batch it shadows and its own paired forwards, so the batches the scheduler hands one after
/// another as it forms them are shadowed together.
#[derive(Default)]
pub struct Shadow {
    /// The worker groups of the scheduler whose batches the pass shadows: where the engine runs
    /// its own steps when the scheduler hands none (`process::generation::shadow`).
    groups: Vec<GroupId>,
    /// What a paired forward's rows may take of the scratch page set on each group's ranks
    /// (`Route::scratch`): a token batch none of whose calls a paired forward computes is not
    /// shadowed ([`Shadow::pairs`]). A group not named here has every batch shadowed, and its
    /// ranks report what they cannot pair.
    scratch: HashMap<GroupId, Scratch>,
    /// The generation on trial whose batches are paired ([`Shadow::trial`]), and when each group
    /// last had one shadowed; `None` outside such a trial.
    trial: Option<(u64, HashMap<GroupId, Instant>)>,
    /// The number of the last pass opened, which is the open pass when one is: each shadow batch
    /// names its pass by it.
    passes: u64,
    /// The open pass: the generation it shadows, and where its result goes. `None` while no
    /// pass is open.
    pass: Option<(u64, Sender<Result<(), Error>>)>,
    /// The group and shape of each batch the open pass shadowed.
    shadowed: HashSet<(GroupId, Shape)>,
    /// The open pass's shadow batches that have not ended.
    in_flight: usize,
    /// Whether the open pass shadowed a progress batch: once its shadow batches have all ended,
    /// that batch's paired forward has too.
    progressed: bool,
    /// Whether the scheduler has handed any progress batch since this `Shadow` was made: a
    /// scheduler of a model with no decode never does, and its passes close on its other
    /// batches.
    progresses: bool,
    /// The open pass's first failure.
    failure: Option<String>,
    /// The groups a shadow batch of which is in flight, of a pass or a trial: their ranks
    /// compute one paired forward at a time over their scratch set and snapshot
    /// (`worker::shadow`), so no other batch of the group is shadowed until it ended.
    busy: HashSet<GroupId>,
}

impl Shadow {
    /// The shadow pass over the batches of a scheduler of the worker groups `groups`, whose ranks'
    /// paired forwards take at most `scratch` of their scratch page sets, with no pass open.
    pub fn over(groups: Vec<GroupId>, scratch: HashMap<GroupId, Scratch>) -> Self {
        Self {
            groups,
            scratch,
            ..Self::default()
        }
    }

    /// Whether a paired forward of `batch` computes any of its calls: a token batch whose first
    /// call's rows' contexts its group's scratch page set holds, which is paired on its leading
    /// calls that the set holds together ([`Scratch::calls`]). A batch that does not pair is
    /// served by its graph replay alone, with no shadow job on its ranks, so a pass waits for a
    /// batch it can compare at no cost to the steps it cannot. Every other batch pairs as its
    /// runner decides.
    fn pairs(&self, batch: &Batch) -> bool {
        let token = !batch.shape.mode.host && !batch.shape.mode.join;
        match (token, self.scratch.get(&batch.group)) {
            (true, Some(scratch)) => scratch.calls(batch).is_ok_and(|calls| calls > 0),
            _ => true,
        }
    }

    /// The worker groups of the scheduler whose batches the pass shadows.
    pub fn groups(&self) -> &[GroupId] {
        &self.groups
    }

    /// Whether the open pass has shadowed a batch: the scheduler handed it a batch of running
    /// requests since it opened. A pass that has shadowed none waits for a batch the scheduler
    /// may never form.
    pub fn started(&self) -> bool {
        self.pass.is_some() && !self.shadowed.is_empty()
    }

    /// Opens a pass of `generation`, which every rank of the scheduler's groups has prepared
    /// beside the serving one (`worker::Worker::prepare`). From the next batch on, each batch
    /// whose group and shape the pass has not shadowed is also run as a shadow batch of
    /// `generation`. The pass closes once every shadow batch it started has ended, at least one
    /// has, and either one of them was a progress batch or the scheduler has never handed one;
    /// a pass that failed closes once its shadow batches have ended, as nothing it pairs later
    /// can pass it. On closing, `reply` receives `Ok(())`, or [`Error::Executor`] with the
    /// pass's first failure: a pair of kernels beyond its tolerance, or a shadow batch the ranks
    /// refused or failed. A pass of a scheduler whose running requests form no progress batch
    /// while it is open stays open until [`Shadow::close`] or [`Shadow::end`]. A pass still open
    /// is ended first, without a response.
    pub fn open(&mut self, generation: u64, reply: Sender<Result<(), Error>>) {
        self.passes += 1;
        self.pass = Some((generation, reply));
        self.shadowed.clear();
        self.in_flight = 0;
        self.progressed = false;
        self.failure = None;
    }

    /// Closes the open pass on the batches it shadowed, as it would have closed on a progress
    /// batch, when it shadowed at least one and none is in flight: `reply` receives the pass's
    /// result. A pass that shadowed nothing, or whose shadow batches have not all ended, is left
    /// open, for the caller to [`Shadow::end`]. What the control thread does at its bound for a
    /// scheduler whose running requests formed no progress batch while the pass was open.
    pub fn close(&mut self) {
        if self.in_flight == 0 && !self.shadowed.is_empty() {
            self.respond();
        }
    }

    /// Ends the open pass, if any, without a response: its reply's receiver finds the channel
    /// disconnected. No further batch is shadowed; the shadow batches in flight still run, and
    /// how they end is dropped.
    pub fn end(&mut self) {
        self.pass = None;
    }

    /// Keeps the trial of `generation`, which serves, paired from the next batch on: a decode or
    /// a verification of each group every [`TRIAL_PERIOD`] while a probe attaches to
    /// `Model::forward`, until [`Shadow::end_trial`].
    pub fn trial(&mut self, generation: u64) {
        self.trial = Some((generation, HashMap::new()));
    }

    /// Ends the trial [`Shadow::trial`] keeps, if any.
    pub fn end_trial(&mut self) {
        self.trial = None;
    }

    /// The shadow batch of `batch` with the number of the open pass, when a pass is open, has not
    /// shadowed a batch of its group and shape, and no rank's paired forward of a batch of the
    /// shape compared no changed call (`barren`, `Worker::barren`): the batch as it is, for the
    /// pass's generation. It counts as in flight from here. Outside a pass, the trial's shadow batch of
    /// a decode or a verification, numbered [`TRIAL_PASS`], when its group's last is
    /// [`TRIAL_PERIOD`] ago and a probe judges the trial.
    fn shadow(&mut self, batch: &Batch, barren: &dyn Fn(&Shape) -> bool) -> Option<(u64, Batch)> {
        self.progresses |= batch.shape.mode.progress;
        let pairs = self.pairs(batch);

        if self.pass.is_none() {
            let (generation, last) = self.trial.as_mut()?;
            let judged = batch.shape.mode.progress
                && batch.kernels == *generation
                && crate::probes::attached(MODEL_FORWARD);
            let due = last
                .get(&batch.group)
                .is_none_or(|at| at.elapsed() >= TRIAL_PERIOD);
            if !(judged && due && pairs) || self.busy.contains(&batch.group) {
                return None;
            }
            last.insert(batch.group, Instant::now());
            self.busy.insert(batch.group);
            return Some((TRIAL_PASS, batch.clone()));
        }

        let (generation, _) = self.pass.as_ref()?;
        let generation = *generation;
        // A shape whose paired forward reached no changed call of the generation reaches none
        // again: the pass waits for a batch of another shape.
        if !pairs
            || barren(&batch.shape)
            || self.busy.contains(&batch.group)
            || !self.shadowed.insert((batch.group, batch.shape.clone()))
        {
            return None;
        }

        self.busy.insert(batch.group);
        self.in_flight += 1;
        self.progressed |= batch.shape.mode.progress;
        let mut shadow = batch.clone();
        shadow.kernels = generation;
        Some((self.passes, shadow))
    }

    /// A shadow batch of pass `pass` of `group` ended with `result`: the group may be shadowed
    /// again. The pass closes and responds once none
    /// of its shadow batches is in flight and it has paired a progress batch, failed, or serves
    /// a scheduler that has never handed a progress batch ([`Shadow::open`]). A shadow batch of a
    /// pass that was ended or replaced changes nothing.
    fn ended(&mut self, group: GroupId, pass: u64, result: Result<(), String>) {
        self.busy.remove(&group);
        if self.pass.is_none() || pass != self.passes {
            return;
        }

        self.in_flight = self.in_flight.saturating_sub(1);
        if let Err(failure) = result {
            self.failure.get_or_insert(failure);
        }

        // A pass of a scheduler that forms progress batches waits for one past its prompts: the
        // steps such a scheduler serves most are its decodes or verifications, whose paired
        // forwards read the requests' own state, and the first batches after a pass opens may
        // be prompts alone.
        let closes = self.progressed || !self.progresses || self.failure.is_some();
        if self.in_flight > 0 || !closes {
            return;
        }
        self.respond();
    }

    /// Closes the open pass, if any, and sends its result: its first failure, or `Ok(())`.
    fn respond(&mut self) {
        if let Some((generation, reply)) = self.pass.take() {
            let result = match self.failure.take() {
                Some(failure) => Err(Error::Executor(format!(
                    "the shadow pass of generation {generation} failed: {failure}"
                ))),
                None => Ok(()),
            };
            // A control thread that stopped waiting has nothing to be told.
            let _ = reply.send(result);
        }
    }
}

/// How often a trial pairs a batch of each group ([`Shadow::trial`]): each pair is two eager
/// forwards of a batch beside the served steps, so the probe judges a trial on a sample of its
/// steps rather than slowing every one.
pub const TRIAL_PERIOD: Duration = Duration::from_secs(1);

/// The number a trial's shadow batches carry in place of a pass's: no pass is ever numbered so.
const TRIAL_PASS: u64 = u64::MAX;

/// The function a trial's pairs are judged at (`worker`'s `MODEL_FORWARD`).
const MODEL_FORWARD: &str = "Model::forward";

#[cfg(test)]
pub(crate) mod tests;
