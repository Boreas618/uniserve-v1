//! The release plans of leaving epochs whose engine heads speak version 63, and the commands the
//! Storage Server sends them ([`HandoverBook`]).
//!
//! A demand of a deployment's epoch for device memory waits in the [`ReclaimQueue`] with the
//! epochs it may take bytes from as targets, as at version 59. What differs is how a target that
//! leaves its deployment is asked for the bytes. Where version 59 sends `Event::Reclaim` and waits
//! for the head's best-effort pass, version 63 asks the head for its release plan of the GPU
//! (`Event::DescribeRelease`), and decides on the plan exactly: it commands the release of the
//! named objects that release now (`Event::Release`), commands a named request to be handed over
//! (`Event::Hand`), asks for the next part of an incomplete plan, or ends the target's part in the
//! demand as exhausted, after which the queue refuses the requests nothing else can serve. Each
//! command done (`Request::CommandDone`) is reported to the queue as a pass that made progress, so
//! the waiting requests are judged again and the plan answers what still stands.
//!
//! The plan of an epoch ends when the epoch no longer leaves or its demand on the GPU lifts
//! (`Event::LiftReclaim`), and with it the commands not yet done. A version 59 head and an epoch
//! that does not leave keep the version 59 coordination during the rolling update of resident
//! services; the build that speaks version 63 alone removes it.
//!
//! [`ReclaimQueue`]: hlse_core::device_storage::ReclaimQueue

use std::collections::{BTreeMap, BTreeSet};

use ::storage::protocol::{
    ErrorKind, Event, RELEASE_PLANS, ReleaseStep, RequestKey, Response, StorageTag,
};
use hlse_core::device_storage::{Answer, Decision, DeploymentId, HandoverBook, LocationId};

use super::reclaim::leaving;
use super::{ClientId, Handling, Server};
use crate::control::invalid;

/// The leaving epoch of one deployment on one GPU.
type Leaving = (LocationId, DeploymentId, u64);

/// One leaving epoch's plan of a GPU.
#[derive(Debug, Default)]
struct Plan {
    book: HandoverBook,
    /// Whether an `Event::DescribeRelease` was sent and its plan has not arrived.
    asked: bool,
    /// Number of `Event::Release` commands in flight on this GPU whose `CommandDone` has not
    /// arrived yet: `Event::DescribeRelease` waits for them so the engine's detached handler
    /// cannot race the release and re-declare objects already popped from `book.steps`.
    releasing: usize,
    /// The bytes of the standing demand the plan answers.
    need: u64,
    /// The requests the leaving epoch lent on the GPU that no object of its plan names as a
    /// holder ([`Request::ReleasePlan`](::storage::protocol::Request::ReleasePlan)): their lends
    /// keep the epoch from retiring until they are handed over through the host.
    lends: Vec<RequestKey>,
    /// The requests of `lends` a hand over was commanded for: each is commanded once.
    lends_handed: BTreeSet<RequestKey>,
}

/// A command sent to a leaving epoch's head and not yet done.
#[derive(Clone, Copy, Debug)]
struct Command {
    leaving: Leaving,
    /// The request a hand over names, or `None` for a release.
    hand: Option<RequestKey>,
    /// Whether the hand over is of a lend the plan's objects do not name (`Plan::lends`), which
    /// the book does not count.
    lend: bool,
}

/// The release plans of the leaving epochs whose heads speak version 63.
#[derive(Debug, Default)]
pub(super) struct Plans {
    plans: BTreeMap<Leaving, Plan>,
    commands: BTreeMap<u64, Command>,
    next_command: u64,
}

impl Plans {
    /// Whether no command is outstanding. A plan itself does not cross a server handover: the
    /// next demand asks for it again.
    pub(super) fn is_quiet(&self) -> bool {
        self.commands.is_empty()
    }

    /// Whether a leaving epoch of `deployment` answers demands on `gpu` by its plan.
    pub(super) fn answers_on(&self, gpu: LocationId, deployment: DeploymentId) -> bool {
        self.plans
            .range((gpu, deployment, 0)..=(gpu, deployment, u64::MAX))
            .next()
            .is_some()
    }

    /// Ends the plan of `leaving` and the commands not yet done for it.
    fn end(&mut self, leaving: Leaving) -> bool {
        self.commands
            .retain(|_, command| command.leaving != leaving);
        self.plans.remove(&leaving).is_some()
    }
}

impl Server {
    /// Whether the demand on `(gpu, deployment, epoch)` is answered by its head's release plan:
    /// the epoch leaves its deployment and its head `head` speaks version 63.
    pub(super) fn answers_by_plan(
        &self,
        head: ClientId,
        deployment: DeploymentId,
        epoch: u64,
    ) -> bool {
        self.connections
            .clients
            .get(&head)
            .is_some_and(|client| client.version >= RELEASE_PLANS)
            && leaving(&self.store, self.reclaim.departing(), deployment, epoch)
    }

    /// Asks the head `head` of a leaving epoch for `bytes` on `gpu` through its release plan: for
    /// the plan first, or for the answer the plan gives.
    pub(super) fn ask_plan(
        &mut self,
        head: ClientId,
        (gpu, gpu_uuid): (LocationId, [u8; 16]),
        deployment: DeploymentId,
        epoch: u64,
        bytes: u64,
    ) {
        let key = (gpu, deployment, epoch);
        let plan = self.reclaim.plans.plans.entry(key).or_default();
        plan.need = bytes;
        if plan.asked || plan.releasing > 0 {
            return;
        }
        if plan.book.is_declared() {
            self.answer_plan(head, key, gpu_uuid);
        } else {
            plan.asked = true;
            self.connections.push_event(
                head,
                Event::DescribeRelease {
                    gpu: gpu_uuid,
                    need: bytes,
                },
                Vec::new(),
            );
        }
    }

    /// Answers the standing demand on a leaving epoch from its plan, and sends the command or the
    /// question the answer takes.
    fn answer_plan(&mut self, head: ClientId, key: Leaving, gpu_uuid: [u8; 16]) {
        let (gpu, deployment, epoch) = key;
        // The leaving epoch's retirement gives bytes on the GPU besides the plan when it holds
        // anything there the plan does not list.
        let retires = self.holds_beyond_plan(key);
        let Some(plan) = self.reclaim.plans.plans.get_mut(&key) else {
            return;
        };
        if plan.asked || plan.releasing > 0 {
            return;
        }
        if plan.book.waiting() == 0 {
            plan.book.demand();
        }
        let decision = plan.book.answer(0, plan.need, retires);
        let need = plan.need;
        match decision {
            Decision::Wait => {}
            Decision::Extend => {
                plan.asked = true;
                self.connections.push_event(
                    head,
                    Event::DescribeRelease {
                        gpu: gpu_uuid,
                        need,
                    },
                    Vec::new(),
                );
            }
            Decision::Answer(Answer::Grant { release }) => {
                if release.is_empty() {
                    // The free quota holds the demand already: the waiting requests are judged
                    // again.
                    let _ = self.note_plan_progress(head, gpu, false);
                    return;
                }
                plan.releasing += 1;
                let command = self.command(key, None, false);
                self.connections.push_event(
                    head,
                    Event::Release {
                        gpu: gpu_uuid,
                        command,
                        objects: release,
                    },
                    Vec::new(),
                );
            }
            Decision::Answer(Answer::Hand {
                request,
                host_stage,
            }) => {
                let command = self.command(key, Some(request), false);
                tracing::info!(
                    deployment = self.store.names.deployment(deployment),
                    epoch,
                    origin = request.origin,
                    request = request.request,
                    host_stage,
                    "a leaving epoch is told to hand a request over"
                );
                self.connections.push_event(
                    head,
                    Event::Hand {
                        gpu: gpu_uuid,
                        command,
                        request,
                        host_stage,
                    },
                    Vec::new(),
                );
            }
            Decision::Answer(Answer::Refuse {
                shortfall,
                retirement,
            }) => {
                // Before the demand is refused for the leaving epoch's retirement, nothing of the
                // demanding epoch may hold that retirement back: a lend to its import that lies in
                // host memory is transferred to it, and the next lend no object names is handed
                // over through the host first, after which it is transferred alike.
                if self.transfer_leaving_lends(key) > 0 {
                    let _ = self.note_plan_progress(head, gpu, false);
                    return;
                }
                let next_lend = self.reclaim.plans.plans.get(&key).and_then(|plan| {
                    plan.lends
                        .iter()
                        .find(|request| !plan.lends_handed.contains(request))
                        .copied()
                });
                if let Some(request) = next_lend {
                    if let Some(plan) = self.reclaim.plans.plans.get_mut(&key) {
                        plan.lends_handed.insert(request);
                    }
                    let command = self.command(key, Some(request), true);
                    tracing::info!(
                        deployment = self.store.names.deployment(deployment),
                        epoch,
                        origin = request.origin,
                        request = request.request,
                        "a leaving epoch is told to hand a lent request over through the host"
                    );
                    self.connections.push_event(
                        head,
                        Event::Hand {
                            gpu: gpu_uuid,
                            command,
                            request,
                            host_stage: true,
                        },
                        Vec::new(),
                    );
                    return;
                }
                tracing::info!(
                    deployment = self.store.names.deployment(deployment),
                    epoch,
                    shortfall,
                    retirement,
                    "a leaving epoch's plan gives no more bytes for the demand"
                );
                let _ = self.note_plan_progress(head, gpu, true);
            }
        }
    }

    fn command(&mut self, leaving: Leaving, hand: Option<RequestKey>, lend: bool) -> u64 {
        let plans = &mut self.reclaim.plans;
        plans.next_command += 1;
        let command = plans.next_command;
        plans.commands.insert(
            command,
            Command {
                leaving,
                hand,
                lend,
            },
        );
        command
    }

    /// The one epoch of `deployment` other than `epoch` that does not leave: the epoch a leaving
    /// epoch hands its requests over to.
    fn staying_epoch(&self, deployment: DeploymentId, epoch: u64) -> Option<u64> {
        let dep = self.store.ledger().deployment(deployment)?;
        let mut staying = dep.epochs.iter().copied().filter(|&other| {
            other != epoch
                && !dep.discarded.contains(&other)
                && !leaving(&self.store, self.reclaim.departing(), deployment, other)
        });
        let first = staying.next()?;
        staying.next().is_none().then_some(first)
    }

    /// Transfers to the staying epoch every lend of the leaving epoch of `key` that lies in host
    /// memory as a whole and that nothing reads yet ([`BufferPool::transfer_lend`]): the staying
    /// epoch, which imports those lends, holds their blocks from now on, so the leaving epoch's
    /// retirement waits for none of them. Returns how many lends were transferred.
    ///
    /// [`BufferPool::transfer_lend`]: hlse_core::buffer_pool::BufferPool::transfer_lend
    fn transfer_leaving_lends(&mut self, (_, deployment, epoch): Leaving) -> usize {
        let Some(to) = self.staying_epoch(deployment, epoch) else {
            return 0;
        };
        let name = self.store.names.deployment(deployment).to_owned();
        self.sessions.transfer_host_lends(&name, epoch, to)
    }

    /// The bytes the processes of `(deployment, epoch)` reserved on `gpu`: their private storage
    /// alone (its step pages and other local segments), or every reservation.
    fn reserved_bytes(&self, (gpu, deployment, epoch): Leaving, private_only: bool) -> u64 {
        let private = StorageTag::Private.slot_id();
        let mut total = 0u64;
        for (_, process) in self.store.ledger().list_procs() {
            if process.identity.deployment != deployment || process.epoch != epoch {
                continue;
            }
            for &((location, item), bytes) in &process.reservations {
                if location == gpu && (!private_only || Some(item) == private) {
                    total = total.saturating_add(bytes);
                }
            }
        }
        total
    }

    /// The bytes on the GPU a plan of the leaving epoch can cover: the storages it holds alone
    /// there and the private storage its processes reserved there. Its graph pools and process
    /// storage release only when it retires.
    fn plannable_bytes(&self, key: Leaving) -> u64 {
        let (gpu, deployment, epoch) = key;
        self.store
            .tally()
            .exclusive_bytes(deployment, gpu, epoch)
            .saturating_add(self.reserved_bytes(key, true))
    }

    /// Whether the leaving epoch holds bytes on the GPU beyond its plan's objects not yet released:
    /// what its retirement gives besides the plan.
    fn holds_beyond_plan(&self, key: Leaving) -> bool {
        let (gpu, deployment, epoch) = key;
        let held = self
            .store
            .tally()
            .exclusive_bytes(deployment, gpu, epoch)
            .saturating_add(self.reserved_bytes(key, false));
        let planned = self
            .reclaim
            .plans
            .plans
            .get(&key)
            .map_or(0, |plan| plan.book.planned_bytes());
        held > planned
    }

    /// Handles [`Request::ReleasePlan`](::storage::protocol::Request::ReleasePlan) from the head
    /// `head` of `(deployment, epoch)`.
    pub(super) fn release_plan(
        &mut self,
        head: ClientId,
        (deployment, epoch): (&str, u64),
        gpu_uuid: [u8; 16],
        steps: Vec<ReleaseStep>,
        complete: bool,
        lends: Vec<RequestKey>,
    ) -> Result<Handling, (ErrorKind, String)> {
        let gpu = self
            .store
            .names
            .location_id(::storage::protocol::Location::Device { gpu: gpu_uuid })?;
        let Some(deployment) = self.store.names.find_deployment(deployment) else {
            return Err(invalid(
                "a release plan names a deployment the server does not hold",
            ));
        };
        let key = (gpu, deployment, epoch);
        let held = self.plannable_bytes(key);
        let Some(plan) = self.reclaim.plans.plans.get_mut(&key) else {
            // The demand lifted while the plan was on its way.
            return Ok(Handling::ok(Response::ReclaimNoted));
        };
        plan.asked = false;
        plan.lends = lends;
        if !plan.book.declare(steps, complete, held) {
            let reason = "the release plan does not extend the plan before it, covers more than \
                          the epoch holds alone, or names an object of no bytes";
            self.reclaim.plans.end(key);
            return self.reclaim_failed(head, gpu_uuid, reason);
        }
        self.answer_plan(head, key, gpu_uuid);
        Ok(Handling::ok(Response::ReclaimNoted))
    }

    /// Handles [`Request::CommandDone`](::storage::protocol::Request::CommandDone) from the head
    /// `head`.
    pub(super) fn command_done(
        &mut self,
        head: ClientId,
        gpu_uuid: [u8; 16],
        command: u64,
    ) -> Result<Handling, (ErrorKind, String)> {
        let Some(&Command {
            leaving,
            hand,
            lend,
        }) = self.reclaim.plans.commands.get(&command)
        else {
            // The plan ended while the command was carried out.
            return Ok(Handling::ok(Response::ReclaimNoted));
        };
        if self.store.names.gpu(leaving.0) != Some(gpu_uuid) {
            return Err(invalid(
                "a command is reported done on a GPU it was not sent for",
            ));
        }
        self.reclaim.plans.commands.remove(&command);
        if let Some(plan) = self.reclaim.plans.plans.get_mut(&leaving) {
            match hand {
                // A lend no object names is no holding of the book.
                Some(_) if lend => {}
                Some(request) => {
                    plan.book.handed(request);
                }
                None => {
                    plan.releasing = plan.releasing.saturating_sub(1);
                    plan.book.released();
                }
            }
        }
        // A request handed over through the host lies there as a whole: its lend is transferred
        // to the epoch that imports it, and the leaving epoch no longer waits for it to end.
        self.transfer_leaving_lends(leaving);
        // A command done is a pass that made progress: the waiting requests are judged again,
        // and what still stands is asked of the plan anew.
        self.note_plan_progress(head, leaving.0, false)
    }

    /// Ends the plan of `(gpu, deployment, epoch)`, whose demand lifted or which no longer leaves.
    pub(super) fn end_plan(&mut self, gpu: LocationId, deployment: DeploymentId, epoch: u64) {
        self.reclaim.plans.end((gpu, deployment, epoch));
    }
}
