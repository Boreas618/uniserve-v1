//! A scheduler's executor: the [`Executor`] the scheduler hands its batches, completions and
//! stamps to, and [`WorkerExecutor`], the executor over the node's workers and peers.
//!
//! A scheduler hands its executor a batch to run, a completion of the buffer pool to map into a
//! group's device block tables, and requests for a group to stamp (`specs/scheduler-design.md`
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
//! yet as a shadow batch of that generation. The pass responds once every shadow batch it started
//! has ended.
//!
//! A shadow batch of a prompt goes right after the batch it shadows; one of a decode or a
//! verification right before it: its paired forward reads the requests' state as the step finds
//! it, and writes only what the served step writes again after it or the scratch page set
//! (`runner::causal_lm`, paired forwards), so a model that keeps a recurrent state pairs its
//! decodes and verifications on the state they find.
//!
//! While a generation is on trial and a probe judges `Model::forward` (`agreement`), the engine
//! keeps a trial open on the [`Shadow`] ([`Shadow::trial`]): a decode or a verification of each
//! group is shadowed once every [`TRIAL_PERIOD`], and its paired forward is computed by the kept
//! generation and by the one on trial, whose tokens the probe compares. A trial's shadow batch
//! answers no pass; its failure is logged.

pub mod peers;
pub(crate) mod route;

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, Sender};
use service::lock;
use storage::runtime::{self, Completion, GroupId};

pub use self::route::Route;
use crate::batch::{Batch, BatchOutput, Phase, Shape};
use crate::scheduler::{Error, Message};
use crate::worker::completion::{Status, Submission};

/// The executor of a scheduler's worker groups, as the scheduler drives it (BP §9 and §17, A1
/// to A4).
///
/// - `submit`: the batch's output arrives exactly once as [`Message::Output`].
/// - `map`: a completion that gives entries (`Attached`, `Allocated`, `Pinned`, `Transferred`,
///   `Copy`, and the responses to a copy's `Finish`: `Loaded`, `Cloned`, `Duplicate`), with the
///   request it responds and that request's number, is written into `group`'s device block tables
///   at the positions the request names, under `slot` (the slot row of the request's owner on
///   that group; for a group that reads a class it does not write, the slot of the request's own
///   owner there), or its copies are queued, before the group's next batch launches. The entries
///   of a `Load` or a `Clone` appear with the response to its `Finish`, read-only for a `Load` and
///   writable for a `Clone`. The executor writes no entry from any other source. A queued copy
///   runs with the group's next batch, and its `Finish { copy, ok, after }`, with the group's
///   stamp, returns in [`Message::Submit`].
/// - `stamp`: `Release`, `Detach`, `Commit` and `Transfer`, and the `Finish { ok: false }` that
///   gives a copy up, are applied to `group`'s device block tables (the entries a `Release`, a
///   `Detach` or a `Transfer` names are removed, the entry a `Commit` names is marked read-only; a
///   given-up copy joins no further batch and is dropped if it has not started), stamped with
///   the sequence of the last batch the group launched in their `after`, and every one of them
///   returns in [`Message::Submit`]. A given-up copy that has started is covered by that stamp
///   and gets no `Finish` of its own.
/// - A batch writes only entries that came from `Allocated` or `Cloned` and that no `Commit` has
///   marked, and a copy's destination is written only by that copy.
pub trait Executor: Send {
    /// Runs a batch on its group.
    fn submit(&self, batch: Batch);

    /// Writes the entries a completion gives into `group`'s device block tables, or queues its
    /// copies.
    fn map(
        &self,
        group: GroupId,
        slot: u32,
        id: runtime::RequestId,
        request: runtime::Request,
        completion: Completion,
    );

    /// Applies requests to `group`'s device block tables and returns them stamped.
    fn stamp(&self, group: GroupId, requests: Vec<runtime::Request>);
}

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
#[expect(
    clippy::large_enum_variant,
    reason = "a batch travels by value once per batch, to its `Message::Output`"
)]
enum Wait {
    /// A batch: the `Finish` of each copy that ran with it goes to the scheduler as
    /// `Message::Submit`, then its output as `Message::Output`.
    Batch(Batch, crate::worker::Result<Submission>),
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
            let inbox = inbox.clone();
            let shadow = Arc::clone(&built.shadow);

            let thread = std::thread::Builder::new()
                .name(format!("group-{}", group.0))
                .spawn(move || wait(group, &waiting, &inbox, &shadow))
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
        let shadow = lock(&self.shadow).shadow(&batch);
        let before = matches!(batch.phase, Phase::Decode | Phase::Verify);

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

        let submission = self.hand(group, |route| route.submit(batch.clone()));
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
        request: runtime::Request,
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
fn wait(group: GroupId, waits: &Receiver<Wait>, inbox: &Sender<Message>, shadow: &Mutex<Shadow>) {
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
                let _ = inbox.send(Message::Output(batch, output.map_err(Error::Executor)));
            }

            Wait::Shadow(pass, submission) => {
                let result = returned(submission)
                    .map(|_| ())
                    .map_err(|(failure, _)| failure);
                if pass == TRIAL_PASS
                    && let Err(failure) = &result
                {
                    tracing::warn!(group = group.0, %failure, "a trial's paired batch failed");
                }
                lock(shadow).ended(pass, result);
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
/// A pass shadows the batches passed while it is open, each group and shape once, and closes
/// once its shadow batches have all ended. A shadow batch ends only after the batch it shadows
/// and its own paired forwards, so the batches the scheduler hands one after another as it
/// forms them are shadowed together.
#[derive(Default)]
pub struct Shadow {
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
    /// The open pass's first failure.
    failure: Option<String>,
}

impl Shadow {
    /// Opens a pass of `generation`, which every rank of the scheduler's groups has prepared
    /// beside the serving one (`worker::Worker::prepare`). From the next batch on, each batch
    /// whose group and shape the pass has not shadowed is also run as a shadow batch of
    /// `generation`. Once every shadow batch the pass started has ended, and at least one has,
    /// the pass closes and `reply` receives `Ok(())`, or [`Error::Executor`] with its first
    /// failure: a pair of kernels beyond its tolerance, or a shadow batch the ranks refused
    /// or failed. A pass still open is ended first, without a response.
    pub fn open(&mut self, generation: u64, reply: Sender<Result<(), Error>>) {
        self.passes += 1;
        self.pass = Some((generation, reply));
        self.shadowed.clear();
        self.in_flight = 0;
        self.failure = None;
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

    /// The shadow batch of `batch` with the number of the open pass, when a pass is open and has
    /// not shadowed a batch of its group and shape: the batch as it is, for the pass's
    /// generation. It counts as in flight from here. Outside a pass, the trial's shadow batch of
    /// a decode or a verification, numbered [`TRIAL_PASS`], when its group's last is
    /// [`TRIAL_PERIOD`] ago and a probe judges the trial.
    fn shadow(&mut self, batch: &Batch) -> Option<(u64, Batch)> {
        if self.pass.is_none() {
            let (generation, last) = self.trial.as_mut()?;
            let judged = matches!(batch.phase, Phase::Decode | Phase::Verify)
                && batch.kernels == *generation
                && crate::probes::attached(MODEL_FORWARD);
            let due = last
                .get(&batch.group)
                .is_none_or(|at| at.elapsed() >= TRIAL_PERIOD);
            if !(judged && due) {
                return None;
            }
            last.insert(batch.group, Instant::now());
            return Some((TRIAL_PASS, batch.clone()));
        }

        let (generation, _) = self.pass.as_ref()?;
        let generation = *generation;
        if !self.shadowed.insert((batch.group, batch.shape)) {
            return None;
        }

        self.in_flight += 1;
        let mut shadow = batch.clone();
        shadow.kernels = generation;
        Some((self.passes, shadow))
    }

    /// A shadow batch of pass `pass` ended with `result`. The pass closes and responds once none
    /// of its shadow batches is in flight. A shadow batch of a pass that was ended or replaced
    /// changes nothing.
    fn ended(&mut self, pass: u64, result: Result<(), String>) {
        if self.pass.is_none() || pass != self.passes {
            return;
        }

        self.in_flight = self.in_flight.saturating_sub(1);
        if let Err(failure) = result {
            self.failure.get_or_insert(failure);
        }
        if self.in_flight > 0 {
            return;
        }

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
