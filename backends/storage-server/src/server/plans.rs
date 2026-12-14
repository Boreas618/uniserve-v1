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

use std::collections::BTreeMap;

use ::storage::protocol::{
    ErrorKind, Event, RELEASE_PLANS, ReleaseStep, RequestKey, Response, StorageTag,
};
use hlse_core::Machine;
use hlse_core::device_storage::{
    DeploymentId, HandoverBook, HandoverInput, HandoverOutput, LocationId,
};

use super::{ClientId, Handling, Server};
use crate::control::invalid;

/// The leaving epoch of one deployment on one GPU.
type Leaving = (LocationId, DeploymentId, u64);

/// A wire command sent to a leaving epoch's head and not yet done.
///
/// Correlates the wire `command: u64` identifier back to its leaving epoch's [`HandoverBook`] and
/// the request a hand-over command named; all protocol state lives inside [`HandoverBook`].
#[derive(Clone, Copy, Debug)]
struct Command {
    leaving: Leaving,
    /// The request a hand over names, or `None` for a release.
    hand: Option<RequestKey>,
}

/// The release plans of the leaving epochs whose heads speak version 63.
#[derive(Debug, Default)]
pub(super) struct Plans {
    plans: BTreeMap<Leaving, HandoverBook>,
    commands: BTreeMap<u64, Command>,
    next_command: u64,
}

impl Plans {
    /// Whether no command or in-flight `DescribeRelease` reply is outstanding. A plan itself does
    /// not cross a server handover: the next demand asks for it again.
    pub(super) fn is_quiet(&self) -> bool {
        self.commands.is_empty()
            && self
                .plans
                .values()
                .all(|book| !book.is_asking() && !book.has_stale_describes())
    }

    /// Whether a leaving epoch of `deployment` actively answers demands on `gpu` by its plan
    /// (excluding idle tombstones kept only to drop stale `ReleasePlan` / `ReclaimFailed` replies).
    pub(super) fn answers_on(&self, gpu: LocationId, deployment: DeploymentId) -> bool {
        self.plans
            .range((gpu, deployment, 0)..=(gpu, deployment, u64::MAX))
            .any(|(_, book)| book.is_declared() || book.is_asking())
    }

    /// Ends the active plan of `leaving` and the commands not yet done for it.
    ///
    /// If a `DescribeRelease` question was already in flight to the leaving epoch's head, the
    /// book stays in `self.plans` until the stale `ReleasePlan` or `ReclaimFailed` reply arrives
    /// (or the epoch retires / head disconnects) so a subsequent demand's `HandoverBook` drops
    /// the stale reply in FIFO order instead of treating it as a malformed plan or failing a new
    /// demand.
    fn end(&mut self, leaving: Leaving) -> bool {
        self.commands
            .retain(|_, command| command.leaving != leaving);
        let Some(book) = self.plans.get_mut(&leaving) else {
            return false;
        };
        book.take(HandoverInput::End);
        while book.next().is_some() {}
        if !book.has_stale_describes() {
            self.plans.remove(&leaving);
        }
        true
    }

    /// Removes every plan and outstanding command for `(deployment, epoch)` once the epoch has
    /// retired and can send no further `ReleasePlan` or `CommandDone`.
    pub(super) fn drop_epoch(&mut self, deployment: DeploymentId, epoch: u64) {
        self.commands
            .retain(|_, command| command.leaving.1 != deployment || command.leaving.2 != epoch);
        self.plans
            .retain(|&(_, dep, ep), _| dep != deployment || ep != epoch);
    }

    /// Removes the plan (including any stale-describe tombstone) and outstanding commands for
    /// `leaving` once its head connection is gone and can send no further replies.
    pub(super) fn drop_leaving(&mut self, leaving: Leaving) {
        self.commands
            .retain(|_, command| command.leaving != leaving);
        self.plans.remove(&leaving);
    }

    /// Keys of all tracked plans (including stale-describe tombstones).
    pub(super) fn keys(&self) -> Vec<Leaving> {
        self.plans.keys().copied().collect()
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
            && self.reclaim.leaving(&self.store, deployment, epoch)
    }

    /// Asks the head `head` of a leaving epoch for the live standing shortfall on `gpu` through its
    /// release plan: feeds [`HandoverInput::Ask`] into the epoch's [`HandoverBook`] machine and
    /// carries out whatever output it emits.
    pub(super) fn ask_plan(
        &mut self,
        head: ClientId,
        (gpu, gpu_uuid): (LocationId, [u8; 16]),
        deployment: DeploymentId,
        epoch: u64,
    ) {
        let Some(need) = self.standing_plan_need(gpu, deployment, epoch) else {
            return;
        };
        if need == 0 {
            let _ = self.note_plan_progress(head, gpu, false);
            return;
        }
        let key = (gpu, deployment, epoch);
        self.reclaim.plans.plans.entry(key).or_default();
        self.answer_plan(head, key, gpu_uuid, need);
    }

    /// Feeds [`HandoverInput::Ask`] into the leaving epoch's [`HandoverBook`] machine and carries
    /// out every [`HandoverOutput`] it emits.
    fn answer_plan(&mut self, head: ClientId, key: Leaving, gpu_uuid: [u8; 16], need: u64) {
        let (gpu, deployment, epoch) = key;
        // The leaving epoch's retirement gives bytes on the GPU besides the plan when it holds
        // anything there the plan does not list.
        let retires = self.holds_beyond_plan(key);
        let outputs: Vec<HandoverOutput> = {
            let Some(book) = self.reclaim.plans.plans.get_mut(&key) else {
                return;
            };
            book.take(HandoverInput::Ask {
                free: 0,
                need,
                retires,
            });
            hlse_core::machine::drain(book)
        };
        for output in outputs {
            match output {
                HandoverOutput::Describe { need } => {
                    self.connections.push_event(
                        head,
                        Event::DescribeRelease {
                            gpu: gpu_uuid,
                            need,
                        },
                        Vec::new(),
                    );
                }
                HandoverOutput::Granted => {
                    // The free quota holds the demand already: the waiting requests are judged
                    // again.
                    let _ = self.note_plan_progress(head, gpu, false);
                }
                HandoverOutput::Release { objects } => {
                    let command = self.command(key, None);
                    self.connections.push_event(
                        head,
                        Event::Release {
                            gpu: gpu_uuid,
                            command,
                            objects,
                        },
                        Vec::new(),
                    );
                }
                HandoverOutput::Hand {
                    request,
                    host_stage,
                } => {
                    let command = self.command(key, Some(request));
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
                HandoverOutput::Refuse {
                    shortfall,
                    retirement,
                } => {
                    // Before the demand is refused for the leaving epoch's retirement, transfer
                    // any lend of the leaving epoch that already lies in host memory.
                    if self.transfer_leaving_lends(key) > 0 {
                        let _ = self.note_plan_progress(head, gpu, false);
                    } else {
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
                HandoverOutput::StalePlan
                | HandoverOutput::StaleFailure
                | HandoverOutput::Rejected => {}
            }
        }
    }

    fn command(&mut self, leaving: Leaving, hand: Option<RequestKey>) -> u64 {
        let plans = &mut self.reclaim.plans;
        plans.next_command += 1;
        let command = plans.next_command;
        plans.commands.insert(command, Command { leaving, hand });
        command
    }

    /// The one epoch of `deployment` other than `epoch` that does not leave: the epoch a leaving
    /// epoch hands its requests over to.
    fn staying_epoch(&self, deployment: DeploymentId, epoch: u64) -> Option<u64> {
        let dep = self.store.ledger().deployment(deployment)?;
        let mut staying = dep.epochs.iter().copied().filter(|&other| {
            other != epoch
                && !dep.discarded.contains(&other)
                && !self.reclaim.leaving(&self.store, deployment, other)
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
            .map_or(0, HandoverBook::planned_bytes);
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
        let (stale, rejected, remove_idle) = {
            let Some(book) = self.reclaim.plans.plans.get_mut(&key) else {
                // The demand lifted while the plan was on its way.
                return Ok(Handling::ok(Response::ReclaimNoted));
            };
            book.take(HandoverInput::Declare {
                steps,
                complete,
                lends,
                held,
            });
            let outputs = hlse_core::machine::drain(book);
            let stale = outputs
                .iter()
                .any(|output| matches!(output, HandoverOutput::StalePlan));
            let rejected = outputs
                .iter()
                .any(|output| matches!(output, HandoverOutput::Rejected));
            let remove_idle =
                stale && !book.is_declared() && !book.is_asking() && !book.has_stale_describes();
            (stale, rejected, remove_idle)
        };
        if stale {
            if remove_idle {
                self.reclaim.plans.plans.remove(&key);
            }
            return Ok(Handling::ok(Response::ReclaimNoted));
        }
        if rejected {
            let reason = "the release plan does not extend the plan before it, covers more than \
                          the epoch holds alone, or names an object of no bytes";
            // `HandoverBook::do_declare` clears `asking` before validating a requested plan (and
            // `do_ask` never sets `asking` while `releasing > 0`), so `end(key)` here clears the
            // active plan and outstanding commands without recording a phantom `stale_describes`.
            self.reclaim.plans.end(key);
            return self.reclaim_failed(head, gpu_uuid, reason);
        }
        // Judge the newly declared plan against the current live shortfall on `gpu` rather than
        // `book.need()`: a sibling GPU releasing a multi-GPU shared region while `DescribeRelease`
        // was in flight may already have satisfied most (or all) of the original shortfall, so
        // leading unheld objects in the plan cover what remains without handing over active
        // requests.
        let need = self.standing_plan_need(gpu, deployment, epoch).unwrap_or(0);
        self.answer_plan(head, key, gpu_uuid, need);
        Ok(Handling::ok(Response::ReclaimNoted))
    }

    /// Records a wire [`Request::ReclaimFailed`](::storage::protocol::Request::ReclaimFailed)
    /// from the head of `(deployment, epoch)` against its release-plan [`HandoverBook`].
    ///
    /// Returns `true` when the failure answered a stale `DescribeRelease` from a plan that
    /// already ended and was absorbed as [`HandoverOutput::StaleFailure`], so the caller must not
    /// fail any current demand on `gpu_uuid`. Otherwise the failed active plan and its outstanding
    /// commands are cleared immediately so `Plans::is_quiet()` never leaks even if `reclaim_failed`
    /// defers or skips `LiftReclaim`.
    pub(super) fn plan_reclaim_failed(
        &mut self,
        (deployment, epoch): (&str, u64),
        gpu_uuid: [u8; 16],
    ) -> Result<bool, (ErrorKind, String)> {
        let gpu = self
            .store
            .names
            .location_id(::storage::protocol::Location::Device { gpu: gpu_uuid })?;
        let Some(deployment) = self.store.names.find_deployment(deployment) else {
            return Ok(false);
        };
        let key = (gpu, deployment, epoch);
        let (stale, remove_idle) = {
            let Some(book) = self.reclaim.plans.plans.get_mut(&key) else {
                return Ok(false);
            };
            book.take(HandoverInput::Failed);
            let outputs = hlse_core::machine::drain(book);
            let stale = outputs
                .iter()
                .any(|output| matches!(output, HandoverOutput::StaleFailure));
            let remove_idle =
                !book.is_declared() && !book.is_asking() && !book.has_stale_describes();
            (stale, remove_idle)
        };
        if !stale {
            self.reclaim
                .plans
                .commands
                .retain(|_, command| command.leaving != key);
        }
        if remove_idle {
            self.reclaim.plans.plans.remove(&key);
        }
        Ok(stale)
    }

    /// Handles [`Request::CommandDone`](::storage::protocol::Request::CommandDone) from the head
    /// `head`.
    pub(super) fn command_done(
        &mut self,
        head: ClientId,
        gpu_uuid: [u8; 16],
        command: u64,
    ) -> Result<Handling, (ErrorKind, String)> {
        let Some(&Command { leaving, hand }) = self.reclaim.plans.commands.get(&command) else {
            // The plan ended while the command was carried out.
            return Ok(Handling::ok(Response::ReclaimNoted));
        };
        if self.store.names.gpu(leaving.0) != Some(gpu_uuid) {
            return Err(invalid(
                "a command is reported done on a GPU it was not sent for",
            ));
        }
        self.reclaim.plans.commands.remove(&command);
        if let Some(book) = self.reclaim.plans.plans.get_mut(&leaving) {
            match hand {
                Some(request) => book.take(HandoverInput::Handed { request }),
                None => book.take(HandoverInput::Released),
            }
            let outputs = hlse_core::machine::drain(book);
            debug_assert!(
                outputs.is_empty(),
                "Handed/Released emitted unexpected HandoverBook outputs: {outputs:?}"
            );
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
