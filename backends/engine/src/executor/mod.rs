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
//! yet as a shadow batch of that generation. The pass responds once every shadow batch it started
//! has ended.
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
//! A scheduler with no running request hands the pass no batch: the control thread then ends
//! the pass and hands the route the engine's own shadow batches over the scheduler's groups
//! ([`Shadow::groups`], `process::generation::shadow`), whose rows name no request slot.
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

use std::sync::Arc;
use std::thread::JoinHandle;

use crossbeam_channel::{Receiver, Sender};
use storage::runtime::{self, Completion, GroupId};

pub use self::route::Route;
pub use self::upstream::{Operate, Upstream};
use crate::batch::{Batch, BatchOutput};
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
}

/// One submission a group's waiter waits for, in the order the job was passed to the group's
/// ranks, with what the scheduler is sent once it completes. A job the route refused carries the
/// refusal in place of its submission.
enum Wait {
    /// A batch: the `Finish` of each copy that ran with it goes to the scheduler as
    /// `Message::Submit`, then its output as `Message::Output`. Shared via `Arc` with local
    /// workers so the batch is never deep-cloned across the dispatch/completion cycle.
    Batch(Arc<Batch>, crate::worker::Result<Submission>),
    /// The map of the completion of the request numbered here: nothing is sent.
    Map(runtime::RequestId, crate::worker::Result<Submission>),
    /// A stamp: its requests go to the scheduler as `Message::Submit`.
    Stamp(crate::worker::Result<Submission>),
}

impl WorkerExecutor {
    /// The executor of a scheduler whose worker groups are `groups`, over `route`, the node's,
    /// with one waiter thread per group, which sends what the group's ranks return to the
    /// scheduler's channel `inbox`.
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
            threads: Vec::with_capacity(groups.len()),
        };
        for &group in groups {
            let (waits, waiting) = crossbeam_channel::unbounded();
            let inbox = inbox.clone();

            let thread = std::thread::Builder::new()
                .name(format!("group-{}", group.0))
                .spawn(move || wait(group, &waiting, &inbox))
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
    /// Hands `batch` to the ranks of its group. The batch is kept for its `Message::Output`;
    /// the ranks share the same `Arc`.
    fn submit(&self, batch: Batch) {
        let group = batch.group;
        let batch = Arc::new(batch);
        let submission = self.hand(group, |route| route.submit_shared(Arc::clone(&batch)));
        self.send(group, Wait::Batch(batch, submission));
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
                let _ = inbox.send(Message::Output(batch, output.map_err(Error::Executor)));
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

#[cfg(test)]
pub(crate) mod tests;
