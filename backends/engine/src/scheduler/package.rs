//! The schedule a scheduler calls: the implementation of
//! `evoserve::schedule::Schedule` registered at `"schedule"`, found through a
//! [`registry::Registry`] of the built-in package `arrival` and the deployment's module, which
//! covers it at the same key when it registers a schedule of its own.
//!
//! Every step the scheduler lends the schedule decisions (`evoserve::decision`), each through the
//! stub the interface macro generates ([`Stub`]), which is the base's only implementation of
//! the schedule: `reject` is lent the waiting requests whose admission has not started, and the
//! ones it picks end with `RejectionKind::Rejected`; `pick` is then lent the step's requests (the
//! running ones, each on the group that holds it, then the waiting ones, each in arrival order)
//! and its worker groups that serve requests, numbered from zero in the order the scheduler lists
//! them, with a [`Budget`]: the step's tokens and calls and the captured buckets. A request's
//! fields (`pending`, `generated`, `priority`, `admitting`, ...) are read back through the
//! registry's host, [`Records`], which holds them, and the step's instant, for the duration of the
//! call. The base applies the answers it accepts exactly: it rejects, admits and computes no
//! request a schedule did not pick.
//!
//! An answer is made of picks of what was lent, so a request or group the step does not hold, one
//! named twice, or a work of no token cannot be answered; the stub refuses a position of no
//! candidate or named twice, which only a module that broke the boundary's encoding can send.
//! What no type states is checked before any of it is used ([`checked`]): a running request
//! computes on the group that holds it, no request computes more tokens than its `pending()`, and
//! the step stays within its budget. A value the interface does not allow is the package's fault,
//! as a trap or exhausted fuel is ([`Fault`]): the step forms nothing, and the scheduler serves the
//! schedule a trial kept, or a fresh instance of the serving one ([`Schedule::recover`]).
//!
//! The schedule lives in a [`Binding`]: a kernel generation that changes the deployment's module
//! or the built-in packages' module switches it at a step boundary and keeps the one it replaced
//! until the commit.
//!
//! The binding's mount point is a resource on the permission map ([`MountTable`]): each side of
//! the binding (a generation's registry) is an implementation mounted at it, the side a switch
//! replaced covered by the one that replaced it. Every call of the serving schedule is a decision
//! that holds a share of the mount point while it runs, within the share of the registration's own
//! mount point its registry lends ([`Registry::lease`]), and a switch, a rollback, a commit and a
//! recovery each need the whole: the permission map refuses a replacement while a decision is in
//! progress (`evoserve_core::ledger::theorems::theorem_composition_in_time`). A call that ends
//! without an answer makes the mount point fall back, to the side a trial kept when there is one.
//! A switch hands the serving schedule's soft state to the one that replaces it
//! (`Schedule::save`, `Schedule::restore`); a side that ends holds nothing in its name.

use std::collections::{HashMap, HashSet};
use std::num::NonZeroU32;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use proto::request::RequestId;
use registry::{Access, Binding, Module, MountTable, Objects, Registry};
use service::lock;
use evoserve::model::Forward;
use evoserve::decision::Brand;
use evoserve::interface::Stub;
use evoserve::objects::{ClockObject, QueueObject, RequestStoreObject};
use evoserve::options::Options;
use evoserve::request::{Request as View, RequestId as ViewId};
use evoserve::schedule::{Block, BlockId, Bucket, Budget, Group, Schedule as _, Shortage};

use crate::package::{Next, Waiting};

use super::cost::{Boundary, Decision};
use super::{Request, RequestStatus, Scheduler};

/// The interface a schedule is registered under, and the key the scheduler calls.
const INTERFACE: &str = "Schedule";
const KEY: &str = "schedule";

/// The memory a schedule's instance may grow to: a step's queue of a few thousand requests and
/// the package's own soft state.
const MEMORY: usize = 256 << 20;

pub use super::types::Fault;

/// A value the stub refuses of a schedule's answer (a position of no candidate or named twice, a
/// reply that does not decode) is outside the interface: the schedule's fault, refused as an
/// illegal value is.
impl From<evoserve::Error> for Fault {
    fn from(error: evoserve::Error) -> Self {
        Self::Illegal(error.to_string())
    }
}

/// A shared block or a running request that gives way in a shortage, as the schedule's
/// `preempt` named it among the candidates lent ([`Scheduler::victims`]).
#[derive(Clone, Copy, Debug)]
pub(crate) enum Victim {
    Request(ViewId),
    Block(BlockId),
}

/// A step's answer: each batch's group and work by the positions their candidates were lent at.
type Answered = Vec<(usize, Vec<(usize, NonZeroU32)>)>;

/// The fields of a request record a schedule reads (`evoserve::base::RequestField`, in its
/// order): priority, arrival, last output, generated tokens, pending tokens, the positions
/// whose results landed and those its steps on the device may commit, and whether its admission
/// is under way.
#[derive(Clone, Copy, Debug, Default)]
struct Fields {
    priority: i32,
    arrived_at: u64,
    emitted_at: u64,
    generated: u32,
    pending: u32,
    computed: u32,
    in_flight: u32,
    admitting: bool,
}

/// The inputs the base serves a schedule's calls from during one call: the fields of every request
/// the queue states, the options that serve, and per group the positions of a request it holds.
#[derive(Debug, Default)]
pub(super) struct Inputs {
    /// The instant of the step on the base's clock (`registry::clock`), as every instant the
    /// fields state: nanoseconds since the UNIX epoch. `None` before the scheduler's first step
    /// (a module's `main`), where a schedule reads the base's clock as it runs.
    now: Option<u64>,
    fields: HashMap<u64, Fields>,
    extras: HashMap<u64, Vec<(String, String)>>,
    options: Vec<u8>,
    hits: HashMap<(u32, u64), u32>,
}

/// The registry's host on a scheduler's thread: [`Inputs`], shared by the built-in packages'
/// side and the module's, which the scheduler fills before each call.
#[derive(Clone, Debug, Default)]
pub(crate) struct Records(Arc<Mutex<Inputs>>);

impl RequestStoreObject for Records {
    fn field(&self, request: u64, field: u32) -> u64 {
        let inputs = lock(&self.0);
        let Some(fields) = inputs.fields.get(&request) else {
            return 0;
        };
        match field {
            // A priority crosses as the bits of its 64-bit extension.
            0 => i64::from(fields.priority) as u64,
            1 => fields.arrived_at,
            2 => fields.emitted_at,
            3 => u64::from(fields.generated),
            4 => u64::from(fields.pending),
            7 => u64::from(fields.computed),
            8 => u64::from(fields.in_flight),
            9 => u64::from(fields.admitting),
            _ => 0,
        }
    }

    fn output(&self, _request: u64, _name: &str) -> Vec<f32> {
        Vec::new()
    }

    fn extra(&self, request: u64, name: &str) -> Option<String> {
        let inputs = lock(&self.0);
        let extras = inputs.extras.get(&request)?;
        extras
            .iter()
            .find(|(field, _)| field == name)
            .map(|(_, value)| value.clone())
    }
}

/// A schedule reads the base's clock at the step's instant: one instant through the whole call,
/// on the clock its requests' instants are stated in.
impl ClockObject for Records {
    fn now(&self) -> u64 {
        lock(&self.0).now.unwrap_or_else(registry::clock::now)
    }
}

impl QueueObject for Records {
    fn options(&self) -> Vec<u8> {
        lock(&self.0).options.clone()
    }

    fn group_hit(&self, group: u32, request: u64) -> u32 {
        lock(&self.0)
            .hits
            .get(&(group, request))
            .copied()
            .unwrap_or(0)
    }
}

/// One registry (the generation's built-in packages' module + optional deployment module) with
/// the model asked for `Model::next` on the scheduler thread.
struct Served {
    registry: Registry,
    builtins: Module,
    module: Option<Module>,
    model: Option<Next>,
    /// The implementation number of this side at the binding's mount point.
    side: u64,
}

/// The schedule a scheduler serves, and the one a switch replaced until its commit.
pub(crate) struct Schedule {
    binding: Binding<Served>,
    /// The binding's mount point on the permission map, each side mounted as an implementation.
    mount_table: MountTable,
    /// The implementation number the next side gets.
    next_side: u64,
    /// What every registry's host serves its calls from: one [`Inputs`] per scheduler.
    records: Records,
    /// The fuel of each call into the deployment's module.
    fuel: u64,
    /// The checkpoint whose model each registry opens to ask `next` of; `None` for a scheduler
    /// that asks no model.
    checkpoint: Option<Arc<nn::Checkpoint>>,
    /// The deployment's speculative draft count, passed to `Model::open` when opening `Next`.
    drafts: u32,
    /// Whether the serving registry was made by [`Schedule::recover`] and has not completed a
    /// `pick` since: a fault of it then ends the scheduler.
    recovering: bool,
    /// Whether a fault made the schedule a switch kept serve again ([`Schedule::recover`]): the
    /// generation's rollback that follows finds it serving already.
    restored: bool,
    /// The calls that reached the schedule.
    pub calls: u64,
    /// The host time and fuel of each decision asked across the module boundary since the
    /// scheduler's last report ([`Schedule::boundary`]).
    boundary: Boundary,
}

impl Schedule {
    /// The schedule of `module`, the deployment's, over `builtins`, the built-in packages'
    /// module of the same generation; the built-in package's alone without one. Each call into
    /// the module runs within `fuel`.
    ///
    /// # Errors
    ///
    /// The module's `main` fails or registers what does not link.
    pub(crate) fn new(builtins: Module, module: Option<Module>, fuel: u64) -> Result<Self, Fault> {
        let records = Records::default();
        let served = served((builtins, module), &records, fuel, None, 0)?;
        let mut mount_table = MountTable::new();
        mount_table
            .mount(INTERFACE, KEY, served.side)
            .map_err(refused)?;

        Ok(Self {
            binding: Binding::new(served),
            mount_table,
            next_side: 1,
            records,
            fuel,
            checkpoint: None,
            drafts: 0,
            recovering: false,
            restored: false,
            calls: 0,
            boundary: Boundary::default(),
        })
    }

    /// The account of the decisions asked since the scheduler's last report, which the report
    /// takes ([`Boundary::samples`]).
    pub(super) fn boundary(&self) -> &Boundary {
        &self.boundary
    }

    /// What a schedule of this scheduler is instantiated over ([`Preparation`]), which another
    /// thread instantiates a schedule with while this one serves.
    pub(crate) fn preparation(&self) -> Preparation {
        Preparation {
            records: self.records.clone(),
            fuel: self.fuel,
            checkpoint: self.checkpoint.clone(),
            drafts: self.drafts,
        }
    }

    /// The schedule `prepared` serves from the next step on; the serving one is kept until
    /// [`Schedule::commit`] or [`Schedule::rollback`]. The switch instantiates nothing: the
    /// schedule was instantiated over this scheduler's records beside serving
    /// ([`Preparation::prepare`]). It takes this scheduler's fuel, and its model is opened again
    /// only when the checkpoint or the drafts this scheduler asks changed since its preparation.
    ///
    /// # Errors
    ///
    /// The serving schedule's state does not save, the switched one does not restore it, the
    /// model's refusal when it is opened again, or the mount point refuses; the serving schedule
    /// is then untouched.
    pub(crate) fn switch(&mut self, prepared: Prepared) -> Result<(), Fault> {
        let Prepared {
            served: mut next,
            checkpoint,
            drafts,
        } = prepared;
        let same_checkpoint = match (&checkpoint, &self.checkpoint) {
            (None, None) => true,
            (Some(prepared), Some(asked)) => Arc::ptr_eq(prepared, asked),
            _ => false,
        };
        if !same_checkpoint || drafts != self.drafts {
            next.model = match &self.checkpoint {
                Some(checkpoint) => opened(
                    &next.builtins,
                    next.module.as_ref(),
                    checkpoint,
                    self.drafts,
                )?,
                None => None,
            };
        }
        next.registry.set_fuel(self.fuel);
        next.side = self.side();

        // The serving schedule's soft state, taken over by the one that replaces it before it
        // serves: a failure of either refuses the switch, the serving schedule untouched. It is
        // taken at the switch, the one step boundary where it is the serving schedule's last.
        service::logging::timed("transfer", || -> Result<(), Fault> {
            let state = self.decide(|schedule| schedule.save())?;
            called(&mut next.registry, |schedule| schedule.restore(state))
        })?;

        // A binding on trial switches no further: the side is prepared and not mounted.
        if !self.binding.on_trial() {
            service::logging::timed("mount", || {
                self.mount_table.mount(INTERFACE, KEY, next.side)
            })
            .map_err(refused)?;
            tracing::info!(
                side = next.side,
                covered = self.binding.serving().side,
                "the schedule's mount point mounts the switched schedule over the serving one"
            );
        }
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
        if !self.binding.on_trial() {
            return Err(super::Error::InvalidRequest(
                "no replaced schedule is kept to roll back to".into(),
            ));
        }

        // Unmounting the side on trial reveals the side it covered.
        self.mount_table
            .unmount(INTERFACE, KEY)
            .map_err(|refusal| super::Error::Schedule(refused(refusal)))?;
        if let Some(ended) = self.binding.rollback() {
            tracing::info!(
                side = self.binding.serving().side,
                unmounted = ended.side,
                "a rollback unmounts the schedule on trial and reveals the one it covered"
            );
            self.ended(&ended);
        }
        self.recovering = false;
        Ok(())
    }

    /// The trial of the last switch ends in its favour: the schedule it replaced is dropped.
    ///
    /// The kept side leaves the mount point's stack with the whole of it: the serving side is
    /// unmounted to reveal it, the kept side is unmounted in turn, and the serving side is
    /// mounted again.
    pub(crate) fn commit(&mut self) {
        if let Some(kept) = self.binding.kept().map(|kept| kept.side) {
            let serving = self.binding.serving().side;
            let left = self
                .mount_table
                .unmount(INTERFACE, KEY)
                .and_then(|_| self.mount_table.unmount(INTERFACE, KEY))
                .and_then(|_| self.mount_table.mount(INTERFACE, KEY, serving));
            match left {
                Ok(()) => tracing::info!(
                    side = serving,
                    released = kept,
                    "a commit releases the schedule the trial kept from its mount point"
                ),
                Err(refusal) => tracing::error!(
                    kept,
                    serving,
                    ?refusal,
                    "the kept schedule did not leave its mount point"
                ),
            }
        }
        if let Some(ended) = self.binding.commit() {
            self.ended(&ended);
            // The scheduler's thread, between two steps, does not wait for its teardown.
            crate::reaper::reap(ended);
        }
        self.restored = false;
    }

    /// The implementation number of a new side.
    fn side(&mut self) -> u64 {
        let side = self.next_side;
        self.next_side += 1;
        side
    }

    /// `side` ended: it is mounted no longer, so nothing is lent in its name; one that still held
    /// a lease would be a defect of the base, which is logged.
    fn ended(&self, side: &Served) {
        let outstanding = self.mount_table.outstanding(side.side);
        if outstanding > 0 {
            tracing::error!(
                side = side.side,
                outstanding,
                "an ended schedule holds leases"
            );
        }
    }

    /// Whether the serving schedule stands a trial: a switch kept the one it replaced.
    pub(crate) fn on_trial(&self) -> bool {
        self.binding.on_trial()
    }

    /// Whether a fault of the serving schedule can be recovered from: unless it was made by a
    /// recovery and has not completed a `pick` since.
    pub(crate) fn recoverable(&self) -> bool {
        !self.recovering
    }

    /// Updates the per-call wasmtime instruction fuel budget from the next `reject` / `pick` /
    /// `preempt` call onward without re-instantiating the serving schedule
    /// (`scheduler_config.schedule_fuel`).
    pub(crate) fn set_fuel(&mut self, fuel: u64) {
        if self.fuel == fuel {
            return;
        }
        self.fuel = fuel;
        self.binding.serving_mut().registry.set_fuel(fuel);
    }

    /// After a fault of the serving schedule:
    /// - On trial: roll back to the kept schedule.
    /// - Committed: call `Registry::unregister("Schedule", "schedule")` so what the faulted
    ///   implementation covered (typically `evoserve-builtins` `arrival`) takes over immediately
    ///   without failing any in-flight request. If nothing remained underneath, reload a fresh
    ///   registry instance.
    ///
    /// The mount point decides which: a fault that ended a call without an answer made it fall
    /// back already (to the kept side on trial, and to nothing otherwise, while the
    /// registration's own mount point in the serving registry fell back to what it covered); any
    /// other fault (an answer refused on trial, a stall, the model's) replaces the serving side
    /// now, with the whole of the mount point.
    pub(crate) fn recover(&mut self) -> Result<(), Fault> {
        let serving = self.binding.serving().side;
        // Whether the serving registry still serves: after a call's expiry, where the
        // registration's mount point covered an implementation; after any other fault outside a
        // trial, never, since the registration that faulted is the one it serves.
        let mut serves = true;
        if self.mount_table.mounted(INTERFACE, KEY) == Some(serving) {
            if !self.binding.on_trial() {
                let registry = &mut self.binding.serving_mut().registry;
                if registry.resolves_in_deployment(INTERFACE, KEY)
                    && registry.unregister(INTERFACE, KEY)
                {
                    tracing::warn!(
                        "unregistered faulted schedule; built-in `arrival` takes over seamlessly"
                    );
                    self.recovering = true;
                    return Ok(());
                }
            }
            // The kept side, or a fresh instance, replaces the serving one.
            self.mount_table
                .unmount(INTERFACE, KEY)
                .map_err(refused)?;
            serves = false;
        }

        if self.binding.on_trial() {
            if let Some(ended) = self.binding.rollback() {
                self.ended(&ended);
            }
            self.restored = true;
        } else {
            let side = self.side();
            let serving = self.binding.serving_mut();
            if !serves || !serving.registry.resolves(INTERFACE, KEY) {
                let modules = (serving.builtins.clone(), serving.module.clone());
                let mut fresh = served(
                    modules,
                    &self.records,
                    self.fuel,
                    self.checkpoint.as_ref(),
                    self.drafts,
                )?;
                fresh.side = side;
                let ended = std::mem::replace(serving, fresh);
                self.ended(&ended);
            }
            let side = self.binding.serving().side;
            self.mount_table
                .mount(INTERFACE, KEY, side)
                .map_err(refused)?;
        }
        self.recovering = true;
        Ok(())
    }

    /// Asks every registry from here on what a request computes next of the model `checkpoint`
    /// is opened as under `drafts` speculative drafts: the serving one now, and each a switch or
    /// recovery makes.
    pub(crate) fn ask_model(
        &mut self,
        checkpoint: Arc<nn::Checkpoint>,
        drafts: u32,
    ) -> Result<(), Fault> {
        let serving = self.binding.serving();
        let model = opened(
            &serving.builtins,
            serving.module.as_ref(),
            &checkpoint,
            drafts,
        )?;
        self.binding.serving_mut().model = model;
        self.checkpoint = Some(checkpoint);
        self.drafts = drafts;
        Ok(())
    }

    /// Updates the speculative draft count seen by the scheduler's `Next` model when a generation
    /// switch changes `num_draft_tokens`.
    pub(crate) fn set_drafts(&mut self, drafts: u32) {
        if self.drafts == drafts {
            return;
        }
        self.drafts = drafts;
        let Some(checkpoint) = self.checkpoint.clone() else {
            return;
        };
        let serving = self.binding.serving();
        match opened(
            &serving.builtins,
            serving.module.as_ref(),
            &checkpoint,
            drafts,
        ) {
            Ok(model) => self.binding.serving_mut().model = model,
            Err(error) => {
                tracing::error!(%error, drafts, "reopening scheduler model after draft count change failed");
            }
        }
    }

    /// What the serving module's model says a request computes next (`Model::next`); `None`
    /// when the scheduler asks no model.
    fn next(&mut self, waiting: Waiting) -> Option<Result<Option<Forward>, Fault>> {
        let model = self.binding.serving_mut().model.as_mut()?;
        let started = Instant::now();
        // What the model's registry ran before (its `open`) is not this decision's fuel.
        model.take_fuel();
        let next = model
            .next(waiting)
            .map_err(|error| Fault::Model(error.to_string()));
        self.boundary
            .add(Decision::Next, model.take_fuel(), started);
        Some(next)
    }

    /// Responds the schedule's calls from `inputs`, the fields of the queue they are asked on,
    /// until the next `serve`: what every `reject`, `pick` and `preempt` reads its requests
    /// through.
    fn serve(&mut self, inputs: Inputs) {
        *lock(&self.records.0) = inputs;
    }

    /// The stub of the serving schedule, called through the serving registry under a share of
    /// the binding's mount point: each call's failure is a [`Fault::Package`], each value
    /// outside the interface a [`Fault::Illegal`]. A call that ended without an answer expires
    /// the share, and the mount point falls back.
    fn decide<R>(
        &mut self,
        decide: impl FnOnce(&mut Stub<'_, dyn evoserve::schedule::Schedule, Fault>) -> R,
    ) -> Result<R, Fault> {
        self.calls += 1;

        let lease = self.mount_table.lease(INTERFACE, KEY).map_err(refused)?;
        let answer = called(&mut self.binding.serving_mut().registry, decide);

        let revealed = match &answer {
            Err(Fault::Package(registry::Error::Fault(_) | registry::Error::Ended(_))) => {
                self.mount_table.expired(lease)
            }
            _ => self.mount_table.returned(lease),
        };
        for (_, _, side) in revealed {
            tracing::warn!(
                revealed = ?side,
                "the schedule's call ended without an answer: its mount point falls back"
            );
        }
        answer
    }

    /// [`Self::decide`] as the decision `decision`, its host time and the fuel the serving
    /// registry's calls consumed for it added to the boundary's account. Observation only: the
    /// answer is the decision's.
    fn accounted<R>(
        &mut self,
        decision: Decision,
        decide: impl FnOnce(&mut Stub<'_, dyn evoserve::schedule::Schedule, Fault>) -> R,
    ) -> Result<R, Fault> {
        let started = Instant::now();
        // What the registry ran outside a decision (a switch's `restore`) is not this one's fuel.
        self.binding.serving_mut().registry.take_fuel();
        let answer = self.decide(decide);
        let fuel = self.binding.serving_mut().registry.take_fuel();
        self.boundary.add(decision, fuel, started);
        answer
    }

    /// `reject` of the serving schedule, lent `requests`, its fields responded from the inputs
    /// last served: the positions of the requests it ends among those lent.
    fn reject(&mut self, requests: Vec<View>) -> Result<Vec<usize>, Fault> {
        self.accounted(Decision::Reject, |schedule| {
            Brand::new(|brand| {
                let rejected = schedule.reject(brand.lend(requests));
                rejected
                    .into_iter()
                    .map(|request| brand.index(request))
                    .collect()
            })
        })
    }

    /// `pick` of the serving schedule, lent `requests` and `groups` within `budget`, its fields
    /// responded from the inputs last served: each batch's group and work by the positions they
    /// were lent at.
    fn pick(
        &mut self,
        requests: Vec<View>,
        groups: Vec<Group>,
        budget: Budget,
    ) -> Result<Answered, Fault> {
        self.accounted(Decision::Pick, |schedule| {
            Brand::new(|brand| {
                let batches = schedule.pick(brand.lend(requests), brand.lend(groups), budget);
                batches
                    .into_iter()
                    .map(|batch| {
                        let work = batch
                            .work
                            .into_iter()
                            .map(|work| (brand.index(work.request), work.tokens))
                            .collect();
                        (brand.index(batch.group), work)
                    })
                    .collect()
            })
        })
    }

    /// The serving schedule decided a step within the interface: a fault from here on can be
    /// recovered from again.
    fn decided(&mut self) {
        self.recovering = false;
    }

    /// `preempt` of the serving schedule, lent the running `requests` and the shared `blocks` in
    /// `shortage`, its fields responded from the inputs last served: each victim by the position
    /// it was lent at, a request's `Ok` and a block's `Err`.
    fn preempt(
        &mut self,
        requests: Vec<View>,
        blocks: Vec<Block>,
        shortage: Shortage,
    ) -> Result<Vec<Result<usize, usize>>, Fault> {
        self.accounted(Decision::Preempt, |schedule| {
            Brand::new(|brand| {
                let victims = schedule.preempt(brand.lend(requests), brand.lend(blocks), shortage);
                victims
                    .into_iter()
                    .map(|victim| match victim {
                        evoserve::schedule::Victim::Request(request) => Ok(brand.index(request)),
                        evoserve::schedule::Victim::Block(block) => Err(brand.index(block)),
                    })
                    .collect()
            })
        })
    }
}

/// The stub of the schedule `registry` serves at [`KEY`], called under a share of the
/// registration's mount point there ([`Registry::lease`]): each call's failure is a
/// [`Fault::Package`], each value outside the interface a [`Fault::Illegal`].
fn called<R>(
    registry: &mut Registry,
    decide: impl FnOnce(&mut Stub<'_, dyn evoserve::schedule::Schedule, Fault>) -> R,
) -> Result<R, Fault> {
    let mut call = |method: u32, input: &[u8]| {
        registry
            .lease(INTERFACE, KEY, method, input)
            .map_err(Fault::Package)
    };
    let mut stub = Stub::new(&mut call);
    let answer = decide(&mut stub);
    match stub.failure() {
        Some(fault) => Err(fault),
        None => Ok(answer),
    }
}

/// The permission map refused a change of the binding's mount point, or a share of it: a
/// decision holds a share of it, or nothing is mounted there.
fn refused(refusal: evoserve_core::ledger::Refusal) -> Fault {
    Fault::Package(registry::Error::Ended(format!(
        "the schedule's mount point refused: {refusal:?}"
    )))
}

/// What a scheduler's schedule is instantiated over: the records every call reads its requests
/// through, the fuel of each call, and the checkpoint and drafts of the model it asks. A
/// scheduler hands it out ([`Schedule::preparation`]) so that a schedule is instantiated on
/// another thread, beside serving, and the scheduler's switch to it instantiates nothing.
#[derive(Clone)]
pub struct Preparation {
    records: Records,
    fuel: u64,
    checkpoint: Option<Arc<nn::Checkpoint>>,
    drafts: u32,
}

impl Preparation {
    /// The schedule of `module`, a generation's deployment's module, over `builtins`, its
    /// built-in packages' module, instantiated over the scheduler's records with its `main`s
    /// run, and the model it asks opened: what the scheduler switches to ([`Schedule::switch`]).
    ///
    /// # Errors
    ///
    /// A module's `main` fails or registers what does not link, or the model does not open.
    pub fn prepare(
        &self,
        builtins: Module,
        module: Option<Module>,
    ) -> Result<Prepared, Fault> {
        let served = served(
            (builtins, module),
            &self.records,
            self.fuel,
            self.checkpoint.as_ref(),
            self.drafts,
        )?;
        Ok(Prepared {
            served,
            checkpoint: self.checkpoint.clone(),
            drafts: self.drafts,
        })
    }
}

/// A schedule instantiated beside serving for one scheduler ([`Preparation::prepare`]), with
/// the checkpoint and the drafts its model was opened for.
pub struct Prepared {
    served: Served,
    checkpoint: Option<Arc<nn::Checkpoint>>,
    drafts: u32,
}

impl std::fmt::Debug for Prepared {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Prepared")
            .field("drafts", &self.drafts)
            .finish_non_exhaustive()
    }
}

/// The model of `module` for `checkpoint` as [`Next`] opens it, or the one of the built-in
/// packages' module `builtins`; `None` when neither registers one.
fn opened(
    builtins: &Module,
    module: Option<&Module>,
    checkpoint: &Arc<nn::Checkpoint>,
    drafts: u32,
) -> Result<Option<Next>, Fault> {
    Next::open(builtins, module, Arc::clone(checkpoint), drafts)
        .map_err(|error| Fault::Model(error.to_string()))
}

/// The object table of a schedule's instance: what every host lends (`crate::stats::objects`),
/// with the scheduler's queue and the requests it states (`Queue`, `RequestStore`), and the
/// clock at the step's instant.
pub(crate) fn objects(records: &Records) -> Objects {
    let mut objects = crate::stats::objects();
    objects.register_service::<dyn QueueObject>(Box::new(records.clone()), Access::Read);
    objects.register_service::<dyn RequestStoreObject>(Box::new(records.clone()), Access::Read);
    objects.register_service::<dyn ClockObject>(Box::new(records.clone()), Access::Read);
    objects
}

/// The registry of the built-in packages' module `builtins` (its package `arrival`) and
/// `module`, a generation's modules, each side responded from `records`, and the model of
/// `module` for the checkpoint at `checkpoint` when one is named.
fn served(
    (builtins, module): (Module, Option<Module>),
    records: &Records,
    fuel: u64,
    checkpoint: Option<&Arc<nn::Checkpoint>>,
    drafts: u32,
) -> Result<Served, Fault> {
    let budget = registry::Budget {
        fuel,
        memory: MEMORY,
        deadline_ms: registry::Budget::SCHEDULE.deadline_ms,
    };
    let objects = objects(records);
    let registry = Registry::with_builtins(&builtins, module.as_ref(), objects, budget)
        .map_err(Fault::Package)?;
    let model = match checkpoint {
        Some(checkpoint) => opened(&builtins, module.as_ref(), checkpoint, drafts)?,
        None => None,
    };

    Ok(Served {
        registry,
        builtins,
        module,
        model,
        side: 0,
    })
}

/// The extra field a schedule reads of `request` (`Request::extra`): the isolation key of its
/// cache, which names its tenant, in decimal.
fn extras(inputs: &mut Inputs, request: &Request) {
    let key = request
        .generation()
        .and_then(|input| input.cache.isolation_key);
    if let Some(key) = key {
        inputs
            .extras
            .insert(request.id.0, vec![(ISOLATION_KEY.to_owned(), key.to_string())]);
    }
}

/// The extra field of a request that states the isolation key of its cache.
pub(crate) const ISOLATION_KEY: &str = "isolation_key";

/// One piece of a step's work as the scheduler applies it: the request, the group by its index
/// in the scheduler's groups, and the tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Work {
    pub request: RequestId,
    pub group: usize,
    pub tokens: u32,
}

/// What a step's candidates state beside their views: the requests in the order they are lent,
/// the scheduler's index of each group the step numbers, and the fields of each request.
pub(super) struct Stated {
    /// The requests, in the order the step lends them: the running ones, then the waiting ones.
    requests: Vec<RequestId>,
    /// By the step's group number, the index of the group in the scheduler's groups.
    groups: Vec<usize>,
    /// The requests that run, with the step's number of the group that holds each.
    running: HashMap<RequestId, Option<usize>>,
    /// The waiting requests whose admission is under way: the step that names them again asks
    /// their next round, and they are past rejection.
    admitting: HashSet<RequestId>,
    fields: HashMap<u64, Fields>,
}

/// `answer`, a schedule's answer to a step that stated `stated`, its groups and requests by the
/// positions they were lent at, held to what no type states: a running request computes on the
/// group that holds it; no work computes more tokens than the request's `pending()`; the tokens of
/// the running requests' work are within `budget.tokens` and that work within `budget.requests`.
/// A waiting request's work starts its admission, which computes nothing in this step, so the
/// budget does not count it. The work, the batches' in turn: the first of every batch in the
/// order of the batches, then the second of every batch, and so on, so that the order a schedule
/// iterates in holds across groups, the admissions' among them.
///
/// Every position is one the step lent and none is named twice: the answer is made of picks
/// (`evoserve::decision`).
///
/// # Errors
///
/// [`Fault::Illegal`] naming the first value the interface does not allow.
pub(super) fn checked(
    answer: Answered,
    stated: &Stated,
    budget: &Budget,
) -> Result<Vec<Work>, Fault> {
    let illegal = |reason: String| Err(Fault::Illegal(reason));
    let mut work = Vec::new();
    let (mut tokens, mut computed) = (0u64, 0usize);

    for (number, (group, entries)) in answer.into_iter().enumerate() {
        let index = stated.groups[group];
        for (position, (request, count)) in entries.into_iter().enumerate() {
            let id = stated.requests[request];
            let runs = match stated.running.get(&id) {
                Some(&held) if held != Some(group) => {
                    return illegal(format!(
                        "request {} in group {group}, which runs on group {held:?}",
                        id.0
                    ));
                }
                Some(_) => true,
                None => false,
            };
            let pending = stated.fields.get(&id.0).map_or(0, |fields| fields.pending);
            if count.get() > pending {
                return illegal(format!(
                    "{count} tokens of request {}, which has {pending} pending",
                    id.0
                ));
            }
            if runs {
                tokens += u64::from(count.get());
                computed += 1;
            }
            let work_of = Work {
                request: id,
                group: index,
                tokens: count.get(),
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

/// The step's queue and budget, and the schedule's calls on them.
impl Scheduler {
    /// Whether the `main` of `builtins`, a generation's built-in packages' module, and of
    /// `module`, its deployment's, register what links: what a generation checks before its
    /// switch, so that a module that fails fails its preparation.
    ///
    /// # Errors
    ///
    /// The registry's refusal of either module.
    pub(crate) fn check_schedule(builtins: &Module, module: Option<&Module>) -> Result<(), Fault> {
        let fuel = proto::config::DEFAULT_SCHEDULE_FUEL.get();
        Schedule::new(builtins.clone(), module.cloned(), fuel).map(drop)
    }

    /// The groups a schedule sees: those whose workers serve an ingest function (falling back to
    /// any group serving a function when none serves an ingest function, such as a decode-only
    /// test fixture), by their index in the scheduler's groups.
    fn scheduled_groups(&self) -> Vec<usize> {
        let primary: Vec<usize> = (0..self.groups.len())
            .filter(|&index| self.groups[index].capacity.ingest_function().is_some())
            .collect();
        if !primary.is_empty() {
            return primary;
        }
        (0..self.groups.len())
            .filter(|&index| !self.groups[index].capacity.functions.is_empty())
            .collect()
    }

    /// The tokens `request`'s next call computes, as the schedule reads them (`pending()`): the
    /// prompt left for an ingest call, one for a decode, one and its drafts for a verification,
    /// one for an image encoding; none while the step cannot form its call (its blocks or its
    /// consumer's window, [`Request::callable`]) or it has no call ready.
    fn pending(&self, request: &Request) -> u32 {
        let prompt_left = request
            .num_prompt_tokens
            .saturating_sub(request.num_computed_tokens.max(request.num_cached_tokens));

        if request.queued {
            return prompt_left.max(1);
        }
        // A request that waits for its transfer computes nothing.
        if request.status != RequestStatus::Running || !request.callable {
            return 0;
        }
        let Some(function) = request.ready_functions(&self.groups).next() else {
            return 0;
        };
        let group = request
            .groups
            .get(function)
            .and_then(|id| self.group(*id));
        match group {
            Some(group) if group.capacity.is_ingest(function) => prompt_left.max(1),
            Some(group) if group.capacity.is_verify(function) => 1 + request.drafts(),
            // A decode or an image encoding.
            _ => 1,
        }
    }

    /// The fields of `request` a schedule reads: its `pending()` the tokens the base can compute
    /// of it this step, within those the model's `next` said wait.
    fn fields(&self, request: &Request) -> Fields {
        let pending = match self.next.get(&request.id) {
            Some((_, Some(call))) => self.pending(request).min(call.positions()),
            _ => self.pending(request),
        };
        let (computed, in_flight) = self.progress_of(request);
        Fields {
            priority: request.input.priority(),
            arrived_at: registry::clock::at(request.arrival),
            emitted_at: registry::clock::at(request.last_progress),
            generated: request.generated(),
            pending,
            computed,
            in_flight,
            // A waiting request leaves `Waiting` when its admission's first round starts.
            admitting: request.queued && request.status != RequestStatus::Waiting,
        }
    }

    /// The queue number of the group that holds running `request`: the group of its ingest
    /// function, falling back to any placed group.
    fn holder(request: &Request, groups: &[usize], all: &[super::WorkerGroup]) -> Option<usize> {
        if let Some(held) = request.groups.iter().find_map(|(function, &group)| {
            all.iter()
                .any(|entry| entry.id() == group && entry.capacity.is_ingest(function))
                .then_some(group)
        }) && let Some(position) = groups.iter().position(|&index| all[index].id() == held)
        {
            return Some(position);
        }
        request
            .groups
            .values()
            .find_map(|held| groups.iter().position(|&index| all[index].id() == *held))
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

    /// Whether the scheduler has room to admit waiting `request` now, as it states its room to
    /// the schedule: its running requests and admissions under way are fewer than
    /// `max_running_requests`, and a group the schedule sees has free positions (`Group::free`)
    /// for the request's `pending()`. Only while it has is a schedule that leaves the request out
    /// at fault for its wait (`Scheduler::update_stats_wait`).
    pub(super) fn admissible(&self, request: &Request) -> bool {
        let admitted = self.running.len().saturating_add(self.admitting());
        if admitted >= self.config.max_running_requests {
            return false;
        }

        let pending = self.fields(request).pending;
        self.scheduled_groups()
            .into_iter()
            .any(|index| self.free_positions(&self.groups[index]) >= pending)
    }

    /// The step's candidates (its running requests, each on the group that holds it, then its
    /// waiting ones, each in arrival order; and its groups, numbered from zero), what they state,
    /// and what the schedule's calls are responded to from.
    pub(super) fn queue(&self) -> (Vec<View>, Vec<Group>, Stated, Inputs) {
        let groups = self.scheduled_groups();
        let mut inputs = Inputs {
            options: evoserve::abi::encode(&self.options()).unwrap_or_default(),
            ..Inputs::default()
        };
        let mut stated = Stated {
            requests: Vec::new(),
            groups: groups.clone(),
            running: HashMap::new(),
            admitting: HashSet::new(),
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
            extras(&mut inputs, request);
            if let Some(group) = group {
                held[group].push(View::new(ViewId(request.id.0), Some(group)));
                // The positions a running request reads that its group holds: what it computed.
                let positions = request.num_computed_tokens.max(request.num_cached_tokens);
                inputs.hits.insert((group as u32, request.id.0), positions);
            }
            views.push(View::new(ViewId(request.id.0), group));
            stated.requests.push(request.id);
        }
        let mut queued = Vec::with_capacity(waiting.len());
        for request in waiting {
            let fields = self.fields(request);
            if fields.admitting {
                stated.admitting.insert(request.id);
            }
            stated.fields.insert(request.id.0, fields);
            extras(&mut inputs, request);
            queued.push(View::new(ViewId(request.id.0), None));
            stated.requests.push(request.id);
        }
        inputs.fields.clone_from(&stated.fields);

        let groups: Vec<Group> = groups
            .iter()
            .zip(held)
            .enumerate()
            .map(|(number, (&index, running))| {
                Group::new(number, self.free_positions(&self.groups[index]), running)
            })
            .collect();
        inputs.now = Some(registry::clock::now());
        views.extend(queued);
        (views, groups, stated, inputs)
    }

    /// The shapes the groups a schedule sees serve, as the runners' warm-up returned them
    /// (`Capacity::buckets`), each once, smallest first; their step times unmeasured.
    fn served_shapes(&self) -> Vec<Bucket> {
        let mut shapes: Vec<Bucket> = Vec::new();
        for index in self.scheduled_groups() {
            for shape in &self.groups[index].capacity.buckets {
                let Some(shape) = crate::runner::policy::batch_shape(shape) else {
                    continue;
                };
                if !shapes
                    .iter()
                    .any(|known| crate::runner::policy::same(known, &shape))
                {
                    shapes.push(shape);
                }
            }
        }

        shapes.sort_by(|one, other| {
            (one.function.as_ref(), one.tokens, one.requests).cmp(&(
                other.function.as_ref(),
                other.tokens,
                other.requests,
            ))
        });
        shapes
    }

    /// Takes in the device time of `batch`, which `output` measured, as the step time of the
    /// smallest shape its groups' runners serve that holds it: the shape its step ran at. The
    /// step time of a shape is smoothed over its batches, a quarter of the weight to each new
    /// one, so one slow batch moves it little. A batch of no runner function (a media call, a
    /// refill, an expert join) or one that measured nothing is not taken in.
    pub(super) fn measure_step(
        &mut self,
        batch: &crate::batch::Batch,
        output: &crate::batch::BatchOutput,
    ) {
        if batch.shape.is_media() || batch.shape.is_expert_join() {
            return;
        }
        let measured = output.timing.device_us;
        if measured == 0 || output.calls.is_empty() {
            return;
        }

        let call = evoserve::model::Forward::named(
            batch.function.as_ref().to_owned(),
            batch.columns.tokens() as u32,
        );
        let requests = u32::try_from(batch.requests.len()).unwrap_or(u32::MAX);
        let Some(shape) = Bucket::fit(&self.served_shapes(), &call, requests) else {
            return;
        };

        let key = (shape.function.into_owned(), shape.tokens, shape.requests);
        if !self.step_times.contains_key(&key) {
            tracing::info!(
                function = %key.0,
                tokens = key.1,
                requests = key.2,
                micros = measured,
                "a served shape's step time is measured"
            );
        }
        let time = self.step_times.entry(key).or_insert(measured);
        *time = (*time * 3 + measured) / 4;
    }

    /// Asks the model of `checkpoint` (as the deployment's family reads it) what each request
    /// computes next, from the next step on: the model the deployment's module registers for the checkpoint's
    /// architecture, or the built-in package's, which switches with the schedule's module.
    ///
    /// # Errors
    ///
    /// The model does not open on the scheduler's thread.
    pub fn serve_model(&mut self, checkpoint: Arc<nn::Checkpoint>) -> Result<(), super::Error> {
        let drafts = u32::try_from(self.config.draft_tokens).unwrap_or(u32::MAX);
        self.schedule
            .ask_model(checkpoint, drafts)
            .map_err(super::Error::Schedule)
    }

    /// The step's budget: its tokens and calls, and the shapes the groups' runners serve, each
    /// with the step time measured at it (zero for a shape no batch ran at yet).
    pub(super) fn step_budget(&self) -> Budget {
        let buckets = self
            .served_shapes()
            .into_iter()
            .map(|shape| {
                let key = (shape.function.to_string(), shape.tokens, shape.requests);
                Bucket {
                    micros: self.step_times.get(&key).copied().unwrap_or(0),
                    ..shape
                }
            })
            .collect();
        Budget {
            tokens: self.budget.tokens,
            requests: u32::try_from(self.budget.calls).unwrap_or(u32::MAX),
            buckets,
        }
    }

    /// The options a schedule reads (`evoserve::options::Options`), as this scheduler holds them.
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
            extra: std::collections::BTreeMap::new(),
        }
    }

    /// Asks the model the scheduler serves what each request computes next, of every request that
    /// arrived or computed a step since it was last asked: a
    /// request's `pending()` is what `next` says waits, within what the base can compute of it
    /// this step, and a request `next` ends is finished as stopped. A scheduler that asks no
    /// model leaves its requests unasked.
    ///
    /// # Errors
    ///
    /// The model's fault, which faults the serving schedule's registry.
    pub(super) fn ask_next(&mut self) -> Result<(), Fault> {
        let requests = &self.requests;
        self.next.retain(|id, _| requests.contains_key(id));

        let unasked: Vec<RequestId> = self
            .running
            .iter()
            .chain(self.waiting.iter())
            .copied()
            .filter(|id| {
                self.requests.get(id).is_some_and(|request| {
                    request.status != RequestStatus::Finished
                        && self.next.get(id).is_none_or(|(asked, _)| {
                            *asked != (request.computed(), self.progress_of(request))
                        })
                })
            })
            .collect();

        let mut ended = Vec::new();
        for id in unasked {
            let Some(request) = self.requests.get(&id) else {
                continue;
            };
            let progress = self.progress_of(request);
            let asked = (request.computed(), progress);
            let waiting = Waiting {
                prompt: request.num_prompt_tokens,
                generated: if request.queued {
                    0
                } else {
                    request.generated()
                },
                computed: progress.0,
                in_flight: progress.1,
                uncomputed: self.uncomputed(request),
                extra: HashMap::new(),
            };
            let Some(next) = self.schedule.next(waiting) else {
                return Ok(());
            };
            let next = next?;

            if next.is_none() {
                ended.push(id);
            }
            self.next.insert(id, (asked, next));
        }

        for id in ended {
            let terminal = self.finished(id, proto::request::FinishReason::Stop, None);
            self.finish(id, terminal);
        }
        Ok(())
    }

    /// `(computed, in_flight)` of `request` as the core's record states them: the positions whose
    /// results reached the host, and those its steps on the device may still commit. A request
    /// the core does not hold yet (one waiting for its admission) has computed what it landed and
    /// has nothing in flight.
    fn progress_of(&self, request: &Request) -> (u32, u32) {
        self.core
            .progress(request.id)
            .unwrap_or((request.landed_tokens(), request.num_tokens_in_flight))
    }

    /// The tokens of `request` the base has not computed: the rest of its prompt, or the token it
    /// sampled last with the drafts that follow it.
    fn uncomputed(&self, request: &Request) -> u32 {
        let prompt_left = request
            .num_prompt_tokens
            .saturating_sub(request.num_computed_tokens.max(request.num_cached_tokens));
        if prompt_left > 0 {
            return prompt_left;
        }

        1 + request.drafts()
    }

    /// The step's work: the schedule's `reject`, lent the waiting requests whose admission has
    /// not started, whose picks end with `RejectionKind::Rejected`; then its `pick`, lent the
    /// step's requests without them and its groups, checked. The candidates are formed again only
    /// when a request was rejected.
    ///
    /// # Errors
    ///
    /// The schedule's fault. A failed `reject` ends no request and asks no `pick`.
    pub(super) fn pick(&mut self) -> Result<Vec<Work>, Fault> {
        self.ask_next()?;
        let (mut requests, mut groups, mut stated, inputs) = self.views();
        self.schedule.serve(inputs);

        // Only a waiting request whose admission has not started may be rejected.
        let (rejectable, ids): (Vec<View>, Vec<RequestId>) = requests
            .iter()
            .zip(&stated.requests)
            .filter(|(_, id)| !stated.running.contains_key(id) && !stated.admitting.contains(id))
            .map(|(view, &id)| (view.clone(), id))
            .unzip();
        let rejected: Vec<RequestId> = self
            .schedule
            .reject(rejectable)?
            .into_iter()
            .map(|position| ids[position])
            .collect();
        if !rejected.is_empty() {
            self.reject_named(&rejected);
            let inputs;
            (requests, groups, stated, inputs) = self.views();
            self.schedule.serve(inputs);
        }

        let budget = self.step_budget();
        let answer = self.schedule.pick(requests, groups, budget.clone())?;
        let started = Instant::now();
        let work = checked(answer, &stated, &budget);
        self.schedule.boundary.add(Decision::Answers, 0, started);
        let work = work?;
        self.schedule.decided();
        Ok(work)
    }

    /// [`Self::queue`], its time charged to the boundary's views (`cost::Decision::Views`).
    fn views(&self) -> (Vec<View>, Vec<Group>, Stated, Inputs) {
        let started = Instant::now();
        let views = self.queue();
        self.schedule.boundary.add(Decision::Views, 0, started);
        views
    }

    /// The victims of a shortage of `positions` positions of the group at `group` (its index in
    /// the scheduler's groups) over the shared blocks `blocks` no request holds: the schedule's
    /// `preempt`, lent the running requests and `blocks`.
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
        let (requests, _, stated, inputs) = self.views();
        let number = stated
            .groups
            .iter()
            .position(|&index| index == group)
            .unwrap_or(0);
        let (running, ids): (Vec<View>, Vec<RequestId>) = requests
            .into_iter()
            .zip(&stated.requests)
            .filter(|(_, id)| stated.running.contains_key(id))
            .map(|(view, &id)| (view, id))
            .unzip();
        let named: Vec<BlockId> = blocks.iter().map(Block::id).collect();
        self.schedule.serve(inputs);

        let victims = self
            .schedule
            .preempt(running, blocks, Shortage::new(number, positions))?;
        Ok(victims
            .into_iter()
            .map(|victim| match victim {
                Ok(request) => Victim::Request(ViewId(ids[request].0)),
                Err(block) => Victim::Block(named[block]),
            })
            .collect())
    }

    /// A fault of the serving schedule (SD §5.2 "Faults"): the schedule a trial kept serves again,
    /// or with none kept a fresh instance of the serving one, and the engine is told; a fault of
    /// a fresh instance before it completed a `pick`, or one whose recovery faults, fails the
    /// scheduler.
    ///
    /// A value the interface refused is counted (`SchedulerStats::schedule_refusals`) and leaves
    /// the instance whole: the step formed nothing of it, and outside a trial the serving schedule
    /// is asked again at the next step; on trial the schedule it replaced serves again.
    pub(super) fn schedule_failed(&mut self, fault: Fault) {
        tracing::warn!(scheduler = self.index, %fault, "the schedule faulted");
        if matches!(fault, Fault::Illegal(_)) {
            self.stats.schedule_refusals = self.stats.schedule_refusals.saturating_add(1);
        }
        self.schedule_refused(fault);
    }

    /// The tail of [`Self::schedule_failed`] for a fault already counted: a refused value leaves
    /// the serving schedule in place outside a trial, and on trial the schedule it replaced serves
    /// again; any other fault recovers the schedule or fails the scheduler.
    pub(super) fn schedule_refused(&mut self, fault: Fault) {
        if matches!(fault, Fault::Illegal(_)) && !self.schedule.on_trial() {
            return;
        }
        if self.schedule.recoverable() && self.schedule.recover().is_ok() {
            return self.emit(super::Output::ScheduleRolledBack(fault.to_string()));
        }
        self.fail(super::Error::Schedule(fault));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Requests 1 and 2 run on the step's groups 0 and 1 (the scheduler's 0 and 2); request 3
    /// waits, and so does request 4, whose admission is under way. They are lent in that order.
    fn stated() -> Stated {
        let fields = |pending| Fields {
            pending,
            ..Fields::default()
        };
        Stated {
            requests: [1, 2, 3, 4].map(RequestId).to_vec(),
            groups: vec![0, 2],
            running: HashMap::from([(RequestId(1), Some(0)), (RequestId(2), Some(1))]),
            admitting: HashSet::from([RequestId(4)]),
            fields: HashMap::from([
                (1, fields(1)),
                (2, fields(5)),
                (3, fields(100)),
                (4, fields(100)),
            ]),
        }
    }

    /// The batch of the step's group `group`, its work by the requests' positions as lent.
    fn batch(group: usize, work: &[(usize, u32)]) -> (usize, Vec<(usize, NonZeroU32)>) {
        let work = work
            .iter()
            .map(|&(request, tokens)| (request, NonZeroU32::new(tokens).unwrap()))
            .collect();
        (group, work)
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
        let answer = vec![batch(0, &[(0, 1), (2, 64)]), batch(1, &[(1, 5)])];

        // The waiting request's tokens are not the step's: 6 tokens of a budget of 6.
        let work = checked(answer, &stated(), &budget(6, 2)).unwrap();

        let entries: Vec<(u64, usize, u32)> = work
            .iter()
            .map(|work| (work.request.0, work.group, work.tokens))
            .collect();
        // The batches in turn: the first of each, then the second.
        assert_eq!(entries, [(1, 0, 1), (2, 2, 5), (3, 0, 64)]);
    }

    #[test]
    fn what_no_type_states_outside_the_interface_is_the_packages_fault() {
        let refused = [
            ("tokens beyond pending", vec![batch(1, &[(1, 6)])]),
            (
                "a running request on another group",
                vec![batch(1, &[(0, 1)])],
            ),
            (
                "more tokens than the budget",
                vec![batch(1, &[(1, 5)]), batch(0, &[(0, 1)])],
            ),
        ];
        for (what, answer) in refused {
            let result = checked(answer, &stated(), &budget(5, 2));
            assert!(
                matches!(result, Err(Fault::Illegal(_))),
                "{what}: {result:?}"
            );
        }
    }

    #[test]
    fn the_running_requests_stay_within_the_budget_of_requests() {
        let answer = vec![batch(0, &[(0, 1), (2, 1)]), batch(1, &[(1, 1)])];
        let result = checked(answer, &stated(), &budget(100, 1));
        assert!(matches!(result, Err(Fault::Illegal(_))), "{result:?}");
    }
}
