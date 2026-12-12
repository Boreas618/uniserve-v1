//! A scheduler's executor: the [`Executor`] the scheduler hands its batches, completions and
//! stamps to, and [`WorkerExecutor`], the executor over the node's workers and peers.
//!
//! A scheduler hands its executor a batch to run, a completion of the buffer pool to map into a
//! group's device block tables, and requests for a group to stamp (`docs/architecture.md`, "The
//! engine's modules"). [`WorkerExecutor`] hands each to the node's [`Route`], which numbers the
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
//!   applied them to its device block tables, each with the group's stamp, without waiting for
//!   the outputs of the group's batches passed before them (below);
//! - a map sends nothing. A map or a stamp that fails leaves the group's device block tables
//!   without what the scheduler counts on: its failure arrives as `Message::Failed`, in its place
//!   among the group's messages, and the scheduler fails at once.
//!
//! ## Threads and state
//!
//! The scheduler's thread calls `submit`, `map` and `stamp`, which hand the job to the node's
//! route and never wait for it. Each worker group of the scheduler has two waiter threads, each
//! of which takes its submissions in the order they were passed and blocks on each in turn until
//! it completes:
//!
//! - the job waiter takes the group's batches and maps. The workers complete these in that
//!   order, so it never waits behind a job that ended after a later one, and the batches'
//!   outputs and their copies' `Finish`es arrive in the order the batches were passed;
//! - the stamp waiter takes the group's stamps, which the workers complete in their order too.
//!   A worker applies a stamp as soon as it takes it, while a batch it launched before still
//!   computes (`Runner::start`), and stamps it with that batch's number: the buffer pool applies
//!   a stamped request only once the group's `completed` word has passed its stamp, so its
//!   return waits for no batch's output. A step's `Commit`, and the `Grow` its owner submitted
//!   behind it, thus reach the pool while the group's next batch still runs, and that `Grow`'s
//!   placement is there when the batch ends: a long prompt's next chunk, and a decode step whose
//!   requests crossed a block boundary in the step before, are placed without waiting for the
//!   output of the batch on the device.
//!
//! Nothing runs on a worker's thread: a waker would run there, and may only signal.
//!
//! [`WorkerExecutor`] owns the waiters: dropping it closes their channels and joins them once the
//! submissions they hold have completed. The node's route is shared with the control thread and
//! the node's other schedulers, whose groups are other groups.

pub(crate) mod messages;
pub mod peers;
pub(crate) mod route;
pub mod upstream;

use std::sync::Arc;
use std::thread::JoinHandle;

use crossbeam_channel::{Receiver, Sender};
use storage::runtime::{self, GroupId};

pub use self::route::Route;
use crate::batch::{BatchOutput, ErrorCode, ScheduleOutput};
pub use crate::scheduler::Executor;
use crate::scheduler::{BatchFailure, Error, FailureSource, Mapping, Message};
use crate::worker::completion::{Status, Submission};

/// The executor of one scheduler's worker groups over the node's workers and peers (module
/// documentation).
pub(crate) struct WorkerExecutor {
    /// The route of each worker group's jobs to its ranks: shared with the control thread and
    /// the node's other schedulers.
    route: Arc<Route>,
    /// Per worker group of the scheduler, in the order given: the group and the channels of its
    /// waiters.
    waiters: Vec<(GroupId, Waiters)>,
    /// The waiters' threads, joined when the executor is dropped.
    threads: Vec<JoinHandle<()>>,
}

/// The channels of one worker group's waiters (module documentation): its batches and maps, and
/// its stamps.
struct Waiters {
    jobs: Sender<Wait>,
    stamps: Sender<Wait>,
}

/// One submission a group's waiter waits for, in the order the job was passed to the group's
/// ranks, with what the scheduler is sent once it completes. A job the route refused carries the
/// refusal in place of its submission.
enum Wait {
    /// A batch: the `Finish` of each copy that ran with it goes to the scheduler as
    /// `Message::Submit`, then its output as `Message::Output`. Shared via `Arc` with local
    /// workers so the batch is never deep-cloned across the dispatch/completion cycle.
    Batch(Arc<ScheduleOutput>, crate::worker::Result<Submission>),
    /// The map of completions, the first of which responds to the request numbered here, and
    /// how many there are: nothing is sent.
    Map(runtime::RequestId, usize, crate::worker::Result<Submission>),
    /// A stamp: its requests go to the scheduler as `Message::Submit`.
    Stamp(crate::worker::Result<Submission>),
}

impl WorkerExecutor {
    /// The executor of a scheduler whose worker groups are `groups`, over `route`, the node's,
    /// with two waiter threads per group (module documentation), which send what the group's
    /// ranks return to the scheduler's channel `inbox`.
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
            threads: Vec::with_capacity(groups.len() * 2),
        };
        for &group in groups {
            let jobs = built.waiter(group, format!("group-{}", group.0), &inbox)?;
            let stamps = built.waiter(group, format!("group-{}-stamps", group.0), &inbox)?;
            built.waiters.push((group, Waiters { jobs, stamps }));
        }
        Ok(built)
    }

    /// Starts a waiter of `group` on a thread named `name`, kept for `Drop` to join, and returns
    /// its channel.
    fn waiter(
        &mut self,
        group: GroupId,
        name: String,
        inbox: &Sender<Message>,
    ) -> Result<Sender<Wait>, Error> {
        let (waits, waiting) = crossbeam_channel::unbounded();
        let inbox = inbox.clone();

        let thread = std::thread::Builder::new()
            .name(name)
            .spawn(move || wait(group, &waiting, &inbox))
            .map_err(|error| {
                Error::Executor(format!(
                    "a waiter of worker group {} did not start: {error}",
                    group.0
                ))
            })?;
        self.threads.push(thread);
        Ok(waits)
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

    /// Gives `wait` to the waiter of `group` that takes it: a stamp to the stamp waiter, any other
    /// job to the job waiter. A job of a group that is not the scheduler's was refused, and its
    /// refusal reaches the scheduler through the first group's waiters, since no group's order
    /// binds it.
    fn send(&self, group: GroupId, wait: Wait) {
        let waiter = self
            .waiters
            .iter()
            .find(|(served, _)| *served == group)
            .or_else(|| self.waiters.first());

        // A waiter ends only once its channel is closed, which `Drop` alone does: the send
        // fails only for a waiter that ended abnormally, whose own end is reported there.
        if let Some((_, waiters)) = waiter
            && match wait {
                Wait::Stamp(_) => &waiters.stamps,
                Wait::Batch(..) | Wait::Map(..) => &waiters.jobs,
            }
            .send(wait)
            .is_err()
        {
            tracing::error!(group = group.0, "a worker group's waiter has ended");
        }
    }
}

impl Executor for WorkerExecutor {
    /// Hands `batch` to the ranks of its group. The batch is kept for its `Message::Output`;
    /// the ranks share the same `Arc`.
    fn submit(&self, batch: ScheduleOutput) {
        let group = batch.group;
        let batch = Arc::new(batch);
        let submission = self.hand(group, |route| route.submit_shared(Arc::clone(&batch)));
        self.send(group, Wait::Batch(batch, submission));
    }

    fn map(&self, group: GroupId, mappings: Vec<Mapping>) {
        let first = mappings
            .first()
            .map_or(runtime::RequestId(0), |mapping| mapping.id);
        let count = mappings.len();
        let submission = self.hand(group, |route| route.map(group, mappings));
        self.send(group, Wait::Map(first, count, submission));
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

/// A waiter of worker group `group`: waits for each submission of its channel in the order they
/// were passed and sends the scheduler what each returns ([`Wait`]), until its channel is closed
/// and empty. A map or a stamp that failed is sent as `Message::Failed`, and the
/// scheduler stops on it.
fn wait(group: GroupId, waits: &Receiver<Wait>, inbox: &Sender<Message>) {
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
                let _ = inbox.send(Message::Output(batch, output.map_err(Error::Batch)));
            }

            Wait::Map(id, count, submission) => {
                if let Err((failure, _)) = returned(submission) {
                    let failure = format!(
                        "{count} completions, the first of request {}, were not mapped into \
                         worker group {}'s device block tables: {failure}",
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
/// workers hand back for the submission queue; or a structured [`BatchFailure`] preserving error
/// class, originating rank/source, and fatality, with the `Finish { ok: false }` of each copy that
/// had started with a failed batch (`worker::Error::finished`; none for any other failure).
fn returned(
    submission: crate::worker::Result<Submission>,
) -> Result<(BatchOutput, Vec<runtime::Request>), (BatchFailure, Vec<runtime::Request>)> {
    match submission.map(|submission| submission.wait()) {
        Ok(Status::Success(returned)) => Ok(returned),
        Ok(Status::Failed(fault)) => {
            if let Some(error) = fault.downcast_ref::<crate::worker::Error>() {
                let finished = error.finished().to_vec();
                let source = error
                    .source_rank()
                    .map_or(FailureSource::GroupJoin, FailureSource::Rank);
                // If every rank in the group only returned a secondary `PrepareAborted` with no
                // recoverable primary cause, fail closed as a fatal worker failure.
                let (code, fatal) = if error.is_prepare_aborted() {
                    (ErrorCode::FatalWorkerFailure, true)
                } else {
                    let code = error.code();
                    (code, error.is_fatal() || code.fatal())
                };
                Err((
                    BatchFailure {
                        source,
                        code,
                        fatal,
                        message: error.to_string(),
                    },
                    finished,
                ))
            } else {
                Err((
                    BatchFailure {
                        source: FailureSource::GroupJoin,
                        code: ErrorCode::FatalWorkerFailure,
                        fatal: true,
                        message: fault.to_string(),
                    },
                    Vec::new(),
                ))
            }
        }
        Ok(Status::Cancelled) => Err((
            BatchFailure {
                source: FailureSource::GroupJoin,
                code: ErrorCode::FatalWorkerFailure,
                fatal: true,
                message: "the workers closed before they ran the job".to_owned(),
            },
            Vec::new(),
        )),
        Err(refused) => {
            let finished = refused.finished().to_vec();
            let source = refused
                .source_rank()
                .map_or(FailureSource::Dispatch, FailureSource::Rank);
            let code = refused.code();
            let fatal = refused.is_fatal() || code.fatal();
            Err((
                BatchFailure {
                    source,
                    code,
                    fatal,
                    message: refused.to_string(),
                },
                finished,
            ))
        }
    }
}

#[cfg(test)]
pub(crate) mod tests;
