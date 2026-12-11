//! The schedule a scheduler calls: the implementation of
//! `hlse::schedule::Schedule` registered at `"schedule"`, found through a
//! [`registry::Registry`] of the built-in package `arrival` and the deployment's module, which
//! covers it at the same key when it registers a schedule of its own.
//!
//! Every step the scheduler lends the schedule decisions (`hlse::decision`), each through the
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
//! A decision's fuel scales with the work the base asks of it: one schedule's fuel
//! (`scheduler_config.schedule_fuel`) for every [`FETCH_SIZE`] candidates it is lent, and one at
//! least. `preempt` is lent every published block of the cache, which grows with the load, and
//! `pick` every request of the step, so a fixed budget per call would fault a schedule under a
//! load it serves; a budget per candidate keeps every call bounded.
//!
//! The schedule lives in a [`Binding`]: a kernel generation that changes the deployment's module
//! or the built-in packages' module switches it at a step boundary and keeps the one it replaced
//! until the commit.
//!
//! Every call of the serving schedule borrows `&mut self` (Rust's borrow rules prevent replacing
//! the binding while a decision is in progress, and `hlse_core::registry::refinement` proves
//! `Binding`'s switch/rollback/commit transitions against the permission ledger), while
//! `Registry::lease` tracks active calls and deferred fault fallback on the underlying mount
//! point in `hlse_core::Registry`. A switch hands the serving schedule's soft state to the one
//! that replaces it (`Schedule::save`, `Schedule::restore`).

use std::collections::HashMap;
use std::num::NonZeroU32;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use hlse::Checkpointable;
use hlse::decision::Brand;
use hlse::interface::Stub;
use hlse::model::Forward;
use hlse::objects::Scheduler as SchedulerHost;
use hlse::options::Options;
use hlse::request::Request as View;
use hlse::schedule::{Block, Bucket, Budget, Group, Schedule as _, Shortage};
use registry::{Access, Binding, Module, Objects, Registry};
use service::lock;

use crate::package::{Next, Waiting};

use super::Scheduler;
use super::cost::{Boundary, Decision};
use super::entry::Entry;

/// The interface a schedule is registered under, and the key the scheduler calls.
const INTERFACE: &str = "Schedule";
const KEY: &str = "schedule";

/// The fetch size of a decision's fuel (JDBC's `fetchSize`, the `n` of SQL's `FETCH FORWARD n`):
/// the candidates a decision is lent per schedule's fuel (`scheduler_config.schedule_fuel`). At the
/// 10,000,000 instructions of the default, a call's share is about 39,000 a candidate. The built-in
/// `arrival`, through the built-in packages' module, spends about 650 a block lent to `preempt`
/// (13,500,000 for 96 running requests and 20,000 published blocks) and about 7,900 a request lent
/// to `pick` (1,550,000 for 96 running and 100 waiting).
const FETCH_SIZE: u64 = 256;

pub use super::types::Fault;

/// A value the stub refuses of a schedule's answer (a position of no candidate or named twice, a
/// reply that does not decode) is outside the interface: the schedule's fault, refused as an
/// illegal value is.
impl From<hlse::Error> for Fault {
    fn from(error: hlse::Error) -> Self {
        Self::Illegal(error.to_string())
    }
}

/// A step's answer: each batch's group and work by the positions their candidates were lent at.
pub(super) type Answered = Vec<(usize, Vec<(usize, NonZeroU32)>)>;

/// The fields of a request record a schedule reads (`hlse::base::RequestField`, in its
/// order): priority, arrival, last output, generated tokens, pending tokens, the positions
/// whose results landed and those its steps on the device may commit, whether its admission
/// is under way, and its typed cache isolation key (never sourced from client `extras`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Fields {
    priority: i32,
    arrived_at: u64,
    emitted_at: u64,
    generated: u32,
    pending: u32,
    computed: u32,
    in_flight: u32,
    admitting: bool,
    isolation_key: Option<u64>,
}

/// The inputs the base serves a schedule's calls from during one call: the fields of every request
/// the queue states, the options that serve, and per group the positions of a request it holds.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Inputs {
    /// The instant of the step on the base's clock (`registry::clock`), as every instant the
    /// fields state: nanoseconds since the UNIX epoch. `None` before the scheduler's first step
    /// (a module's `main`), where a schedule reads the base's clock as it runs.
    now: Option<u64>,
    fields: HashMap<u64, Fields>,
    extras: HashMap<u64, Arc<[(String, String)]>>,
    options: Vec<u8>,
    hits: HashMap<(u32, u64), u32>,
}

impl Inputs {
    /// Marks request `id` as a hypothetical decode-ready view (`computed = prompt_len`,
    /// `generated = 1`, `pending = 1`, `in_flight = 0`) for intra-engine multi-group decode
    /// prediction, returning the previous [`Fields`] snapshot so the caller can restore it.
    pub(super) fn set_decode_probe(&mut self, id: u64, prompt_len: u32) -> Option<Fields> {
        let fields = self.fields.get_mut(&id)?;
        let previous = *fields;
        fields.computed = prompt_len;
        fields.generated = 1;
        fields.pending = 1;
        fields.in_flight = 0;
        Some(previous)
    }

    /// Restores a previously saved [`Fields`] snapshot after a temporary decode probe.
    pub(super) fn restore_fields(&mut self, id: u64, fields: Fields) {
        self.fields.insert(id, fields);
    }
}

/// The registry's host on a scheduler's thread: [`Inputs`], shared by the built-in packages'
/// side and the module's, which the scheduler fills before each call.
#[derive(Clone, Debug, Default)]
pub(crate) struct Records(Arc<Mutex<Inputs>>);

impl Records {
    /// A schedule reads the base's clock at the step's instant: one instant through the whole
    /// call, on the clock its requests' instants are stated in.
    pub(super) fn now(&self) -> u64 {
        lock(&self.0).now.unwrap_or_else(registry::clock::now)
    }

    #[cfg(test)]
    pub(super) fn snapshot(&self) -> Inputs {
        lock(&self.0).clone()
    }
}

impl SchedulerHost for Records {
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

    fn request_field(&self, request: u64, field: u32) -> u64 {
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

    fn request_output(&self, _request: u64, _name: &str) -> Vec<f32> {
        Vec::new()
    }

    fn request_extra(&self, request: u64, name: &str) -> Option<String> {
        let inputs = lock(&self.0);
        // The cache isolation key is served strictly from the typed `Fields::isolation_key`
        // (sourced from `CachePolicy::isolation_key`) so client-supplied `extras` can never
        // spoof another tenant's isolation domain.
        if name == ISOLATION_KEY {
            return inputs
                .fields
                .get(&request)
                .and_then(|fields| fields.isolation_key)
                .map(|key| key.to_string());
        }
        let extras = inputs.extras.get(&request)?;
        extras
            .iter()
            .find(|(field, _)| field == name)
            .map(|(_, value)| value.clone())
    }
}

/// One registry (the generation's built-in packages' module + optional deployment module) with
/// the model asked for `Model::next` on the scheduler thread.
struct Served {
    registry: Registry,
    builtins: Module,
    module: Option<Module>,
    model: Option<Next>,
}

/// The schedule a scheduler serves, and the one a switch replaced until its commit.
pub(crate) struct Schedule {
    binding: Binding<Served>,
    /// What every registry's host serves its calls from: one [`Inputs`] per scheduler.
    records: Records,
    /// The fuel of each call into the deployment's module.
    fuel: u64,
    /// The checkpoint whose model each registry opens to ask `next` of; `None` for a scheduler
    /// that asks no model.
    checkpoint: Option<Arc<weights::Checkpoint>>,
    /// The deployment's speculative draft count, passed to `Model::open` when opening `Next`.
    drafts: u32,
    /// Whether the serving registry was made by [`Schedule::recover`] and has not completed a
    /// `pick` since: a fault of it then ends the scheduler.
    recovering: bool,
    /// Whether a fault made the schedule a switch kept serve again ([`Schedule::recover`]): the
    /// generation's rollback that follows finds it serving already.
    restored: bool,
    /// Whether the last decision expired a deployment schedule inside `serving.registry`, falling
    /// back to the built-in `arrival` underneath so [`Schedule::recover`] can keep serving it.
    fell_back: bool,
    /// The calls that reached the schedule.
    pub calls: u64,
    /// The host time and fuel of each decision asked across the module boundary since the
    /// scheduler's last report ([`Schedule::boundary`]).
    boundary: Boundary,
    store: Arc<crate::stats::Store>,
    egress: Arc<dyn registry::Egress>,
}

impl Schedule {
    /// The schedule of `module`, the deployment's, over `builtins`, the built-in packages'
    /// module of the same generation; the built-in package's alone without one. Each call into
    /// the module runs within `fuel`.
    ///
    /// # Errors
    ///
    /// The module's `main` fails or registers what does not link.
    #[cfg(test)]
    pub(crate) fn new(builtins: Module, module: Option<Module>, fuel: u64) -> Result<Self, Fault> {
        Self::with_store(
            builtins,
            module,
            fuel,
            Arc::new(crate::stats::Store::new()),
            Arc::new(registry::Unreachable),
        )
    }

    /// Like [`Self::new`], wiring schedule instances and subsequent preparations to `store` and
    /// `egress`.
    pub(crate) fn with_store(
        builtins: Module,
        module: Option<Module>,
        fuel: u64,
        store: Arc<crate::stats::Store>,
        egress: Arc<dyn registry::Egress>,
    ) -> Result<Self, Fault> {
        let records = Records::default();
        let served = served((builtins, module), &records, fuel, None, 0, &store, &egress)?;

        Ok(Self {
            binding: Binding::new(served),
            records,
            fuel,
            checkpoint: None,
            drafts: 0,
            recovering: false,
            restored: false,
            fell_back: false,
            calls: 0,
            boundary: Boundary::default(),
            store,
            egress,
        })
    }

    /// The checkpoint path/name currently opened for `Model::next`, or empty when no checkpoint
    /// has been bound to this schedule yet.
    pub(super) fn model_name(&self) -> String {
        self.checkpoint
            .as_ref()
            .map(|checkpoint| checkpoint.root().to_string_lossy().into_owned())
            .unwrap_or_default()
    }

    /// What every registry's host serves its calls from, which the allocator's registry reads
    /// too.
    pub(super) fn records(&self) -> Records {
        self.records.clone()
    }

    /// The counter samples of the decisions asked since the scheduler's last report, leaving the
    /// account empty ([`Boundary::samples`]).
    pub(super) fn boundary_samples(&self) -> Vec<proto::report::Sample> {
        self.boundary.samples()
    }

    /// Runs a policy-checkpoint registry operation without advancing `self.calls`, updating
    /// `self.fell_back` if a deployment-module schedule faulted and fell back to the built-in.
    fn policy_call<R>(
        &mut self,
        op: impl FnOnce(&mut Registry) -> Result<R, registry::Error>,
    ) -> Result<R, Fault> {
        let was_deployment = self
            .binding
            .serving()
            .registry
            .resolves_in_deployment(INTERFACE, KEY);
        let result = op(&mut self.binding.serving_mut().registry).map_err(Fault::Package);
        let registry = &self.binding.serving().registry;
        self.fell_back = was_deployment
            && !registry.resolves_in_deployment(INTERFACE, KEY)
            && registry.resolves(INTERFACE, KEY);
        result
    }

    /// Saves the serving schedule's opaque [`hlse::Checkpointable`] soft state via the unified
    /// [`registry::PolicyKind::Schedule`] registry path without advancing `self.calls`.
    pub(crate) fn save_state(&mut self) -> Result<Vec<u8>, Fault> {
        self.policy_call(|registry| registry.save_policy(registry::PolicyKind::Schedule, KEY))
    }

    /// Restores opaque [`hlse::Checkpointable`] soft state into the serving schedule via the
    /// unified [`registry::PolicyKind::Schedule`] registry path without advancing `self.calls`.
    ///
    /// Empty state bytes are a no-op.
    pub(crate) fn restore_state(&mut self, state: Vec<u8>) -> Result<(), Fault> {
        if state.is_empty() {
            return Ok(());
        }
        self.policy_call(|registry| {
            registry.restore_policy(registry::PolicyKind::Schedule, KEY, state)
        })
    }

    /// What a schedule of this scheduler is instantiated over ([`Preparation`]), which another
    /// thread instantiates a schedule with while this one serves.
    pub(crate) fn preparation(&self) -> Preparation {
        Preparation {
            records: self.records.clone(),
            fuel: self.fuel,
            checkpoint: self.checkpoint.clone(),
            drafts: self.drafts,
            store: Arc::clone(&self.store),
            egress: Arc::clone(&self.egress),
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
    /// model's refusal when it is opened again, or a trial is already active; the serving schedule
    /// is then untouched.
    pub(crate) fn switch(&mut self, prepared: Prepared) -> Result<(), Fault> {
        if self.binding.on_trial() {
            crate::reaper::reap(prepared);
            return Err(Fault::Illegal(
                "a schedule switch is already on trial".into(),
            ));
        }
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
                    &self.store,
                    Arc::clone(&self.egress),
                )?,
                None => None,
            };
        }
        next.registry.set_fuel(self.fuel);

        // The serving schedule's soft state, taken over by the one that replaces it before it
        // serves: a failure of either refuses the switch, the serving schedule untouched. It is
        // taken at the switch, the one step boundary where it is the serving schedule's last.
        service::logging::timed("transfer", || -> Result<(), Fault> {
            let state = self.decide(|schedule| schedule.save())?;
            called(&mut next.registry, |schedule| schedule.restore(state))
        })?;

        self.binding.prepare(next);
        let switched = self.binding.switch();
        debug_assert!(switched);
        self.recovering = false;
        self.restored = false;
        self.fell_back = false;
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

        if let Some(ended) = self.binding.rollback() {
            tracing::info!("a rollback restores the schedule kept before the trial");
            crate::reaper::reap(ended);
        }
        self.recovering = false;
        self.fell_back = false;
        Ok(())
    }

    /// The trial of the last switch ends in its favour: the schedule it replaced is dropped.
    pub(crate) fn commit(&mut self) {
        if let Some(ended) = self.binding.commit() {
            tracing::info!("a commit releases the schedule the trial kept");
            // The scheduler's thread, between two steps, does not wait for its teardown.
            crate::reaper::reap(ended);
        }
        self.restored = false;
        self.fell_back = false;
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
    /// - Committed: if the deployment schedule already fell back to built-in `arrival` inside
    ///   `serving.registry` (or can now be unregistered to reveal it), keep serving `arrival`
    ///   without failing any in-flight request. Otherwise reload a fresh registry instance.
    pub(crate) fn recover(&mut self) -> Result<(), Fault> {
        let fell_back = std::mem::take(&mut self.fell_back);
        if self.binding.on_trial() {
            if let Some(ended) = self.binding.rollback() {
                crate::reaper::reap(ended);
            }
            self.restored = true;
            self.recovering = true;
            return Ok(());
        }

        let serving = self.binding.serving_mut();
        if fell_back && serving.registry.resolves(INTERFACE, KEY) {
            tracing::warn!(
                "faulted deployment schedule fell back; built-in `arrival` takes over seamlessly"
            );
            self.recovering = true;
            return Ok(());
        }
        if serving.registry.resolves_in_deployment(INTERFACE, KEY)
            && serving.registry.unregister(INTERFACE, KEY)
        {
            tracing::warn!(
                "unregistered faulted schedule; built-in `arrival` takes over seamlessly"
            );
            self.recovering = true;
            return Ok(());
        }

        let modules = (serving.builtins.clone(), serving.module.clone());
        let fresh = served(
            modules,
            &self.records,
            self.fuel,
            self.checkpoint.as_ref(),
            self.drafts,
            &self.store,
            &self.egress,
        )?;
        let ended = std::mem::replace(serving, fresh);
        crate::reaper::reap(ended);
        self.recovering = true;
        Ok(())
    }

    /// Asks every registry from here on what a request computes next of the model `checkpoint`
    /// is opened as under `drafts` speculative drafts: the serving one now, and each a switch or
    /// recovery makes.
    pub(crate) fn ask_model(
        &mut self,
        checkpoint: Arc<weights::Checkpoint>,
        drafts: u32,
    ) -> Result<(), Fault> {
        let serving = self.binding.serving();
        let model = opened(
            &serving.builtins,
            serving.module.as_ref(),
            &checkpoint,
            drafts,
            &self.store,
            Arc::clone(&self.egress),
        )?;
        self.binding.serving_mut().model = model;
        self.checkpoint = Some(checkpoint);
        self.drafts = drafts;
        Ok(())
    }

    /// Asks every registry from here on what a request computes next of the model `checkpoint`
    /// is opened as under `drafts` speculative drafts, a generation's graphs' (`None` asks no
    /// model): the serving registry's model is opened again only when the checkpoint is another
    /// opening than the one asked, as a generation that composes another drafter reads, or the
    /// drafts differ. A model that does not open is logged and the one asked stays, as the
    /// scheduler has no answer to give its generation's switch.
    pub(crate) fn follow_model(
        &mut self,
        checkpoint: Option<&Arc<weights::Checkpoint>>,
        drafts: u32,
    ) {
        let same_checkpoint = match (checkpoint, &self.checkpoint) {
            (None, None) => true,
            (Some(next), Some(asked)) => Arc::ptr_eq(next, asked),
            _ => false,
        };
        if same_checkpoint && self.drafts == drafts {
            return;
        }

        let Some(checkpoint) = checkpoint else {
            self.checkpoint = None;
            self.drafts = drafts;
            self.binding.serving_mut().model = None;
            return;
        };
        let serving = self.binding.serving();
        match opened(
            &serving.builtins,
            serving.module.as_ref(),
            checkpoint,
            drafts,
            &self.store,
            Arc::clone(&self.egress),
        ) {
            Ok(model) => {
                self.binding.serving_mut().model = model;
                self.checkpoint = Some(Arc::clone(checkpoint));
                self.drafts = drafts;
            }
            Err(error) => {
                tracing::error!(
                    %error,
                    drafts,
                    "the scheduler's model did not open for a generation's graphs"
                );
            }
        }
    }

    /// What the serving module's model says a request computes next (`Model::next`) given its
    /// progress `waiting` and opaque request `extras`; `None` when the scheduler asks no model.
    pub(super) fn next(
        &mut self,
        waiting: Waiting,
        extras: &std::collections::BTreeMap<String, String>,
    ) -> Option<Result<Option<Forward>, Fault>> {
        let model = self.binding.serving_mut().model.as_mut()?;
        let started = Instant::now();
        // What the model's registry ran before (its `open`) is not this decision's fuel.
        model.take_fuel();
        let next = model
            .next(waiting, extras)
            .map_err(|error| Fault::Model(error.to_string()));
        self.boundary
            .add(Decision::Next, model.take_fuel(), started);
        Some(next)
    }

    /// Responds the schedule's calls from `inputs`, the fields of the queue they are asked on,
    /// until the next `serve`: what every `reject`, `pick` and `preempt` reads its requests
    /// through.
    #[cfg(test)]
    pub(super) fn serve(&mut self, inputs: Inputs) {
        *lock(&self.records.0) = inputs;
    }

    /// Updates the persistent host [`Inputs`] in place without rebuilding unchanged request
    /// records, option encodings, or shared extras.
    pub(super) fn update_inputs(&mut self, update: impl FnOnce(&mut Inputs)) {
        let mut inputs = lock(&self.records.0);
        update(&mut inputs);
    }

    /// The stub of the serving schedule, called through the serving registry (`&mut self` prevents
    /// any concurrent replacement of the binding while the decision runs): each call's failure is
    /// a [`Fault::Package`], each value outside the interface a [`Fault::Illegal`].
    fn decide<R>(
        &mut self,
        decide: impl FnOnce(&mut Stub<'_, dyn hlse::schedule::Schedule, Fault>) -> R,
    ) -> Result<R, Fault> {
        self.calls += 1;

        let was_deployment = self
            .binding
            .serving()
            .registry
            .resolves_in_deployment(INTERFACE, KEY);
        let answer = called(&mut self.binding.serving_mut().registry, decide);
        let registry = &self.binding.serving().registry;
        self.fell_back = was_deployment
            && !registry.resolves_in_deployment(INTERFACE, KEY)
            && registry.resolves(INTERFACE, KEY);
        answer
    }

    /// [`Self::decide`] as the decision `decision`, its host time and the fuel the serving
    /// registry's calls consumed for it added to the boundary's account. Observation only: the
    /// answer is the decision's.
    ///
    /// The decision is lent `candidates` candidates, and runs within one fuel for every
    /// [`FETCH_SIZE`] of them, one at least.
    fn accounted<R>(
        &mut self,
        decision: Decision,
        candidates: usize,
        decide: impl FnOnce(&mut Stub<'_, dyn hlse::schedule::Schedule, Fault>) -> R,
    ) -> Result<R, Fault> {
        let started = Instant::now();
        let budgets = (candidates as u64).div_ceil(FETCH_SIZE).max(1);
        let registry = &mut self.binding.serving_mut().registry;
        // What the registry ran outside a decision (a switch's `restore`) is not this one's fuel.
        registry.take_fuel();
        registry.set_fuel(self.fuel.saturating_mul(budgets));

        let answer = self.decide(decide);

        let registry = &mut self.binding.serving_mut().registry;
        registry.set_fuel(self.fuel);
        let fuel = registry.take_fuel();
        self.boundary.add(decision, fuel, started);
        answer
    }

    /// `reject` of the serving schedule, lent `requests`, its fields responded from the inputs
    /// last served: the positions of the requests it ends among those lent.
    pub(super) fn reject(&mut self, requests: Vec<View>) -> Result<Vec<usize>, Fault> {
        let candidates = requests.len();
        self.accounted(Decision::Reject, candidates, |schedule| {
            Brand::new(|brand| {
                let rejected = schedule.reject(brand.lease(requests));
                rejected
                    .into_iter()
                    .map(|request| brand.integer(request))
                    .collect()
            })
        })
    }

    /// `pick` of the serving schedule, lent `requests` and `groups` within `budget`, its fields
    /// responded from the inputs last served: each batch's group and work by the positions they
    /// were lent at.
    pub(super) fn pick(
        &mut self,
        requests: Vec<View>,
        groups: Vec<Group>,
        budget: Budget,
    ) -> Result<Answered, Fault> {
        let candidates = requests.len() + groups.len();
        self.accounted(Decision::Pick, candidates, |schedule| {
            Brand::new(|brand| {
                let batches = schedule.pick(brand.lease(requests), brand.lease(groups), budget);
                batches
                    .into_iter()
                    .map(|batch| {
                        let work = batch
                            .work
                            .into_iter()
                            .map(|work| (brand.integer(work.request), work.tokens))
                            .collect();
                        (brand.integer(batch.group), work)
                    })
                    .collect()
            })
        })
    }

    /// The serving schedule decided a step within the interface: a fault from here on can be
    /// recovered from again.
    pub(super) fn decided(&mut self) {
        self.recovering = false;
        self.fell_back = false;
    }

    /// `preempt` of the serving schedule, lent the running `requests` and the shared `blocks` in
    /// `shortage`, its fields responded from the inputs last served: each victim by the position
    /// it was lent at, a request's `Ok` and a block's `Err`.
    pub(super) fn preempt(
        &mut self,
        requests: Vec<View>,
        blocks: Vec<Block>,
        shortage: Shortage,
    ) -> Result<Vec<Result<usize, usize>>, Fault> {
        let candidates = requests.len() + blocks.len();
        self.accounted(Decision::Preempt, candidates, |schedule| {
            Brand::new(|brand| {
                let victims =
                    schedule.preempt(brand.lease(requests), brand.lease(blocks), shortage);
                victims
                    .into_iter()
                    .map(|victim| match victim {
                        hlse::schedule::Victim::Request(request) => Ok(brand.integer(request)),
                        hlse::schedule::Victim::Block(block) => Err(brand.integer(block)),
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
    decide: impl FnOnce(&mut Stub<'_, dyn hlse::schedule::Schedule, Fault>) -> R,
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

/// What a scheduler's schedule is instantiated over: the records every call reads its requests
/// through, the fuel of each call, and the checkpoint and drafts of the model it asks. A
/// scheduler hands it out ([`Schedule::preparation`]) so that a schedule is instantiated on
/// another thread, beside serving, and the scheduler's switch to it instantiates nothing.
#[derive(Clone)]
pub struct Preparation {
    records: Records,
    fuel: u64,
    checkpoint: Option<Arc<weights::Checkpoint>>,
    drafts: u32,
    store: Arc<crate::stats::Store>,
    egress: Arc<dyn registry::Egress>,
}

impl Preparation {
    /// The schedule of `module`, a generation's deployment's module, over `builtins`, its
    /// built-in packages' module, instantiated over the scheduler's records with its `main`s
    /// run, and the model it asks opened: what the scheduler switches to ([`Schedule::switch`]).
    ///
    /// # Errors
    ///
    /// A module's `main` fails or registers what does not link, or the model does not open.
    pub fn prepare(&self, builtins: Module, module: Option<Module>) -> Result<Prepared, Fault> {
        let served = served(
            (builtins, module),
            &self.records,
            self.fuel,
            self.checkpoint.as_ref(),
            self.drafts,
            &self.store,
            &self.egress,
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
    checkpoint: Option<Arc<weights::Checkpoint>>,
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
    checkpoint: &Arc<weights::Checkpoint>,
    drafts: u32,
    store: &Arc<crate::stats::Store>,
    egress: Arc<dyn registry::Egress>,
) -> Result<Option<Next>, Fault> {
    Next::open(
        builtins,
        module,
        Arc::clone(checkpoint),
        drafts,
        store,
        egress,
    )
    .map_err(|error| Fault::Model(error.to_string()))
}

/// The object table of a schedule's instance: `store` and `egress`, with the scheduler's queue
/// and requests (`Scheduler`), and the clock at the step's instant.
pub(crate) fn objects(
    records: &Records,
    store: &Arc<crate::stats::Store>,
    egress: Arc<dyn registry::Egress>,
) -> Objects {
    let mut objects = store.objects(egress);
    objects.register_service::<dyn SchedulerHost>(Box::new(records.clone()), Access::Read);
    let clock = records.clone();
    objects.set_clock(move || clock.now());
    objects
}

/// The registry of the built-in packages' module `builtins` (its package `arrival`) and
/// `module`, a generation's modules, each side responded from `records`, and the model of
/// `module` for the checkpoint at `checkpoint` when one is named.
fn served(
    (builtins, module): (Module, Option<Module>),
    records: &Records,
    fuel: u64,
    checkpoint: Option<&Arc<weights::Checkpoint>>,
    drafts: u32,
    store: &Arc<crate::stats::Store>,
    egress: &Arc<dyn registry::Egress>,
) -> Result<Served, Fault> {
    let budget = registry::Budget {
        fuel,
        ..registry::Budget::SCHEDULE
    };
    let objects = objects(records, store, Arc::clone(egress));
    let registry = Registry::with_builtins(&builtins, module.as_ref(), objects, budget)
        .map_err(Fault::Package)?;
    let model = match checkpoint {
        Some(checkpoint) => opened(
            &builtins,
            module.as_ref(),
            checkpoint,
            drafts,
            store,
            Arc::clone(egress),
        )?,
        None => None,
    };

    Ok(Served {
        registry,
        builtins,
        module,
        model,
    })
}

/// Attaches pre-normalized shared extras of `entry` to `inputs` without cloning any strings.
/// `ISOLATION_KEY` is excluded on `Entry::new` and served strictly from `Fields::isolation_key`.
#[cfg(test)]
fn attach_extras(inputs: &mut Inputs, entry: &Entry) {
    if !entry.extras.is_empty() {
        inputs
            .extras
            .insert(entry.input.request_id.0, Arc::clone(&entry.extras));
    }
}

/// The extra field of a request that states the isolation key of its cache.
pub(crate) const ISOLATION_KEY: &str = "isolation_key";

/// The schedule's inputs and budget, and its faults.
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
        Schedule::with_store(
            builtins.clone(),
            module.cloned(),
            fuel,
            Arc::new(crate::stats::Store::new()),
            Arc::new(registry::Unreachable),
        )
        .map(drop)
    }

    /// Computes the schedule-visible [`Fields`] for a single live request `id`.
    fn request_fields(&self, id: proto::request::RequestId, entry: &Entry) -> Fields {
        let view = self.serving.view(id);
        let count = |value: usize| u32::try_from(value).unwrap_or(u32::MAX);
        let prompt = count(entry.prompt.len());
        // A preempted request holds no position: admitted again, it computes its whole record,
        // the tokens it generated included, before it samples on. Derived directly from `Serving`
        // (admitted, not ended, not currently running) rather than a duplicated host set.
        let record = self
            .serving
            .requests()
            .get(id)
            .filter(|_| !entry.delivery.ended);
        let (computed, in_flight, generated) = match (view, record) {
            (Some(view), _) => (
                count(view.computed),
                count(view.in_flight),
                count(view.generated),
            ),
            (None, Some(record)) => (0, 0, count(record.generated.len())),
            (None, None) => (0, 0, 0),
        };
        let pending = match (view, record) {
            (Some(_), _) => self.serving.stated(id).unwrap_or(0),
            (None, Some(record)) => count(record.prompt.len() + record.generated.len()),
            (None, None) => prompt,
        };
        Fields {
            priority: entry.input.priority,
            arrived_at: registry::clock::at(entry.timing.arrival),
            emitted_at: registry::clock::at(entry.timing.emitted),
            generated,
            pending,
            computed,
            in_flight,
            admitting: false,
            isolation_key: entry.input.cache.isolation_key,
        }
    }

    /// Synchronizes only changed requests, home-group hit entries, step timestamp, and (only
    /// when configuration or model changed) encoded options into the persistent host [`Inputs`]
    /// shared by schedule and custom allocator calls.
    pub(super) fn sync_schedule_inputs(&mut self) {
        let now = registry::clock::at(self.clock.now());
        let encoded_options = if self.policy.options_dirty {
            self.policy.options_dirty = false;
            Some(hlse::abi::encode(&self.options()).unwrap_or_default())
        } else {
            None
        };
        let delta = self.requests.take_record_delta();
        if delta.full_resync {
            let mut fields = HashMap::with_capacity(self.requests.len());
            let mut extras = HashMap::new();
            let mut hits = HashMap::new();
            for (&id, entry) in &self.requests {
                let f = self.request_fields(id, entry);
                fields.insert(id.0, f);
                if !entry.extras.is_empty() {
                    extras.insert(id.0, Arc::clone(&entry.extras));
                }
                if let Some(&home) = self.requests.homes.get(&id) {
                    hits.insert((u32::try_from(home).unwrap_or(u32::MAX), id.0), f.computed);
                }
            }
            self.schedule.update_inputs(|inputs| {
                inputs.now = Some(now);
                if let Some(options) = encoded_options {
                    inputs.options = options;
                }
                inputs.fields = fields;
                inputs.extras = extras;
                inputs.hits = hits;
            });
            return;
        }

        struct RequestRecordUpdate {
            id: u64,
            fields: Fields,
            extras: Option<Arc<[(String, String)]>>,
            home: Option<u32>,
        }

        let mut dirty = delta.dirty;
        let mut stale_hits: Vec<(u32, u64)> = Vec::new();
        for (id, prev_home) in delta.home_changes {
            if let Some(home) = prev_home {
                stale_hits.push((u32::try_from(home).unwrap_or(u32::MAX), id.0));
            }
            dirty.insert(id);
        }
        for &id in &delta.removed {
            if let Some(&home) = self.requests.homes.get(&id) {
                stale_hits.push((u32::try_from(home).unwrap_or(u32::MAX), id.0));
            }
        }

        let mut updates: Vec<RequestRecordUpdate> = Vec::with_capacity(dirty.len());
        let mut missing_from_dirty: Vec<u64> = Vec::new();
        for id in dirty {
            if let Some(entry) = self.requests.get(&id) {
                let fields = self.request_fields(id, entry);
                let extras = (!entry.extras.is_empty()).then(|| Arc::clone(&entry.extras));
                let home = self
                    .requests
                    .homes
                    .get(&id)
                    .map(|&h| u32::try_from(h).unwrap_or(u32::MAX));
                updates.push(RequestRecordUpdate {
                    id: id.0,
                    fields,
                    extras,
                    home,
                });
            } else {
                missing_from_dirty.push(id.0);
            }
        }
        let removed = delta.removed;

        self.schedule.update_inputs(|inputs| {
            inputs.now = Some(now);
            if let Some(options) = encoded_options {
                inputs.options = options;
            }
            for key in stale_hits {
                inputs.hits.remove(&key);
            }
            for id in removed {
                inputs.fields.remove(&id.0);
                inputs.extras.remove(&id.0);
            }
            for id in missing_from_dirty {
                inputs.fields.remove(&id);
                inputs.extras.remove(&id);
            }
            for update in updates {
                inputs.fields.insert(update.id, update.fields);
                match update.extras {
                    Some(extras) => {
                        inputs.extras.insert(update.id, extras);
                    }
                    None => {
                        inputs.extras.remove(&update.id);
                    }
                }
                if let Some(home) = update.home {
                    inputs
                        .hits
                        .insert((home, update.id), update.fields.computed);
                }
            }
        });
    }

    /// Builds a fresh full [`Inputs`] snapshot for tests verifying incremental sync equivalence.
    #[cfg(test)]
    pub(super) fn inputs(&self) -> Inputs {
        let mut inputs = Inputs {
            now: Some(registry::clock::at(self.clock.now())),
            options: hlse::abi::encode(&self.options()).unwrap_or_default(),
            ..Inputs::default()
        };
        for (&id, entry) in &self.requests {
            let f = self.request_fields(id, entry);
            inputs.fields.insert(id.0, f);
            attach_extras(&mut inputs, entry);
            if let Some(&home) = self.requests.homes.get(&id) {
                inputs
                    .hits
                    .insert((u32::try_from(home).unwrap_or(u32::MAX), id.0), f.computed);
            }
        }
        inputs
    }

    /// Computes the deduplicated sorted shapes the groups' runners serve (`Capacity::buckets`),
    /// cached on [`Scheduler::served_shapes`] and refreshed only when group buckets change.
    pub(super) fn compute_served_shapes(groups: &[super::WorkerGroup]) -> Vec<Bucket> {
        let mut shapes: Vec<Bucket> = Vec::new();
        for group in groups {
            for shape in &group.capacity.buckets {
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
    /// smallest shape its groups' runners serve that holds it, smoothed over its batches (a
    /// quarter of the weight to each new one). The first measurement of each shape is stated in
    /// the engine's log.
    pub(super) fn measure_step(
        &mut self,
        batch: &crate::batch::ScheduleOutput,
        output: &crate::batch::BatchOutput,
    ) {
        if batch.shape.is_media() || batch.shape.is_expert_join() {
            return;
        }
        let measured = output.timing.device_us;
        if measured == 0 || output.calls.is_empty() {
            return;
        }
        let call = hlse::model::Forward::named(
            batch.function.as_ref().to_owned(),
            batch.columns.tokens() as u32,
        );
        let requests = u32::try_from(batch.requests.len()).unwrap_or(u32::MAX);
        let Some(shape) = Bucket::fit(&self.served_shapes, &call, requests) else {
            return;
        };
        let key = (shape.function.into_owned(), shape.tokens, shape.requests);
        if !self.exec.step_times.contains_key(&key) {
            tracing::info!(
                function = %key.0,
                tokens = key.1,
                requests = key.2,
                micros = measured,
                "a served shape's step time is measured"
            );
        }
        let time = self.exec.step_times.entry(key).or_insert(measured);
        *time = (*time * 3 + measured) / 4;
    }

    /// Asks the model of `checkpoint` what each request computes next, from the next step on: the
    /// model the deployment's module registers for the checkpoint's architecture, or the built-in
    /// package's.
    ///
    /// # Errors
    ///
    /// The model does not open on the scheduler's thread.
    pub fn serve_model(
        &mut self,
        checkpoint: Arc<weights::Checkpoint>,
    ) -> Result<(), super::Error> {
        let drafts = u32::try_from(self.policy.config.draft_tokens).unwrap_or(u32::MAX);
        self.schedule
            .ask_model(checkpoint, drafts)
            .map_err(super::Error::Schedule)?;
        self.policy.options_dirty = true;
        Ok(())
    }

    /// The step's budget: its tokens and calls, and the shapes the groups' runners serve, each
    /// with the step time measured at it (zero for a shape no batch ran at yet).
    pub(super) fn step_budget(&self) -> Budget {
        let buckets = self
            .served_shapes
            .iter()
            .map(|shape| {
                let key = (shape.function.to_string(), shape.tokens, shape.requests);
                Bucket {
                    micros: self.exec.step_times.get(&key).copied().unwrap_or(0),
                    ..shape.clone()
                }
            })
            .collect();
        Budget {
            tokens: self.policy.budget.tokens,
            requests: u32::try_from(self.policy.budget.calls).unwrap_or(u32::MAX),
            buckets,
        }
    }

    /// The options a schedule reads (`hlse::options::Options`), populated from real worker-group
    /// tensor parallelism, session data parallelism, and the opened checkpoint model name.
    pub(super) fn options(&self) -> Options {
        let count = |value: usize| u32::try_from(value).unwrap_or(u32::MAX);
        let tensor_parallel_size = self
            .groups
            .iter()
            .map(|group| count(group.config.ranks.len()))
            .max()
            .unwrap_or(1)
            .max(1);
        Options {
            model: self.schedule.model_name(),
            max_model_len: count(self.policy.max_len),
            max_num_batched_tokens: self.policy.budget.tokens,
            max_running_requests: count(self.policy.config.max_running_requests),
            chunked_prefill_size: self.policy.budget.chunk,
            tensor_parallel_size,
            data_parallel_size: self.policy.data_parallel_size.max(1),
            balance_abs_threshold: count(self.policy.config.balance_abs_threshold),
            balance_rel_threshold: self.policy.config.balance_rel_threshold,
            extra: std::collections::BTreeMap::new(),
        }
    }

    /// A fault of the serving schedule: the schedule a trial kept serves again, or with none kept a
    /// fresh instance of the serving one, and the engine is told; a fault of a fresh instance
    /// before it completed a `pick`, or one whose recovery faults, fails the scheduler. A value the
    /// interface refused is counted and, outside a trial, leaves the instance serving.
    pub(super) fn schedule_failed(&mut self, fault: Fault) {
        tracing::warn!(scheduler = self.policy.index, %fault, "the schedule faulted");
        if matches!(fault, Fault::Illegal(_)) {
            self.obs.stats.schedule_refusals = self.obs.stats.schedule_refusals.saturating_add(1);
            if !self.schedule.on_trial() {
                return;
            }
        }
        if self.schedule.recoverable() && self.schedule.recover().is_ok() {
            return self.emit(super::Output::ScheduleRolledBack(fault.to_string()));
        }
        self.fail(super::Error::Schedule(fault));
    }
}

#[cfg(test)]
mod tests {
    use hlse::request::RequestId as ViewId;
    use hlse::schedule::BlockId;
    use hlse::time::Instant as At;

    use super::*;

    /// The built-in schedule within a schedule's default fuel, serving `running` requests that
    /// each decode on group 0.
    fn built_in(running: u64) -> Schedule {
        let builtins = registry::tree_builtins().expect("the built-in packages build");
        let mut schedule = Schedule::new(
            builtins.clone(),
            None,
            proto::config::DEFAULT_SCHEDULE_FUEL.get(),
        )
        .expect("the built-in schedule instantiates");

        let mut inputs = Inputs::default();
        for id in 1..=running {
            let fields = Fields {
                arrived_at: id,
                generated: 100,
                pending: 1,
                computed: 4900,
                ..Fields::default()
            };
            inputs.fields.insert(id, fields);
        }
        schedule.serve(inputs);

        schedule
    }

    /// A shortage under the load of 96 streams of prompts of about 4,800 tokens: the schedule is
    /// lent the group's 96 running requests and every block the cache published, 20,000 of them,
    /// half held by a request. The built-in schedule spends about 650 instructions a block, more
    /// than one schedule's fuel; the call is given fuel for its candidates and answers: the
    /// unheld blocks, the least recently read first, then the requests, the latest arrival first.
    #[test]
    fn a_shortage_over_a_full_cache_is_answered_within_the_fuel_its_candidates_bring() {
        const RUNNING: u64 = 96;
        const BLOCKS: u64 = 20_000;

        let mut schedule = built_in(RUNNING);
        let requests: Vec<View> = (1..=RUNNING)
            .map(|id| View::new(ViewId(id), Some(0)))
            .collect();
        // Block `i` was last read at `BLOCKS - i`: the later a block, the less recently read.
        let blocks: Vec<Block> = (0..BLOCKS)
            .map(|id| {
                Block::new(
                    BlockId(id),
                    u32::from(id % 2 == 0),
                    At::from_nanos(BLOCKS - id),
                    64,
                )
            })
            .collect();

        let victims = schedule
            .preempt(requests, blocks, Shortage::new(0, 128))
            .expect("the built-in schedule answers");

        let unheld = (0..BLOCKS)
            .rev()
            .filter(|id| id % 2 == 1)
            .map(|id| Err(id as usize));
        let latest = (0..RUNNING as usize).rev().map(Ok);
        assert_eq!(victims, unheld.chain(latest).collect::<Vec<_>>());
    }

    /// Resolves a checkpoint path from `env_var` for ignored checkpoint tests without pinning
    /// host-specific `/workspace/models/...` locations in source.
    fn checkpoint_dir_env(env_var: &str) -> std::path::PathBuf {
        std::path::PathBuf::from(
            std::env::var_os(env_var)
                .unwrap_or_else(|| panic!("set {env_var} to the checkpoint directory")),
        )
    }

    /// A generation that states a drafter released as a checkpoint of its own where the serving
    /// epoch stated none, and drafts with it, is asked of the model of the generation's
    /// checkpoint once the scheduler takes the generation's graphs: a decoding Ergo request's next
    /// step is then a verification of its token and the drafter's eight drafts, as the ranks'
    /// model computes it. The serving epoch's checkpoint holds no drafter, over which the model
    /// does not draft, and the scheduler would ask it for a decode of one token.
    #[test]
    #[ignore = "[hw:checkpoint] reads HLSE_ERGO_CHECKPOINT and HLSE_ERGO_DRAFTER_CHECKPOINT and builds \
                the package tests/deployments/ergo for wasm32"]
    fn a_generation_of_another_drafter_is_asked_of_its_checkpoints_model() {
        const DRAFTS: u32 = 8;

        let ergo = checkpoint_dir_env("HLSE_ERGO_CHECKPOINT");
        let drafter_path = checkpoint_dir_env("HLSE_ERGO_DRAFTER_CHECKPOINT");
        let builtins = registry::tree_builtins().expect("the built-in packages build");
        let deployment = proto::config::Package {
            directory: std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/deployments/ergo")
                .to_string_lossy()
                .into_owned(),
            digest: String::new(),
            kernels: proto::config::Kernels::new(),
        };
        let module = crate::package::module(&deployment).expect("the Ergo package builds");
        let mut schedule = Schedule::new(
            builtins.clone(),
            Some(module),
            proto::config::DEFAULT_SCHEDULE_FUEL.get(),
        )
        .expect("the Ergo schedule instantiates");

        // The serving epoch: Ergo alone, no drafts.
        let open = |drafter: Option<&std::path::Path>| {
            let checkpoint = crate::package::open_checkpoint(&ergo, None, drafter)
                .expect("the checkpoint opens");
            Arc::new(checkpoint)
        };
        schedule
            .ask_model(open(None), 0)
            .expect("the serving epoch's model opens");

        // A request that has computed its prompt and the token it sampled last.
        let decoding = || Waiting {
            prompt: 16,
            generated: 1,
            computed: 16,
            in_flight: 0,
            uncomputed: 1,
            media: None,
        };
        let next = |schedule: &mut Schedule| {
            schedule
                .next(decoding(), &std::collections::BTreeMap::new())
                .expect("the scheduler asks a model")
                .expect("the model answers")
                .expect("the request computes a step")
        };
        assert_eq!(next(&mut schedule), Forward::new("forward", 1));

        // The generation composes the drafter into the checkpoint and drafts with it.
        schedule.follow_model(Some(&open(Some(&drafter_path))), DRAFTS);
        assert_eq!(
            next(&mut schedule),
            Forward::new("verify", DRAFTS + 1),
            "a decoding request verifies its token and the drafter's drafts"
        );
    }

    #[test]
    fn scheduler_records_expose_arbitrary_request_extras_and_typed_isolation_key() {
        let mut req = proto::request::GenerationRequest {
            request_id: proto::request::RequestId(42),
            trace: 0,
            prompt_token_ids: vec![1, 2, 3],
            multimodal_inputs: Default::default(),
            sampling: Default::default(),
            max_und_tokens: 4,
            priority: 0,
            cache: proto::request::CachePolicy {
                isolation_key: Some(77),
                ..Default::default()
            },
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: None,
            extras: std::collections::BTreeMap::from([
                ("tenant_tier".to_owned(), "gold".to_owned()),
                ("step_width".to_owned(), "2".to_owned()),
            ]),
        };
        let entry = Entry::new(req.clone(), 1, Instant::now(), 16, false);
        let mut inputs = Inputs::default();
        inputs.fields.insert(
            42,
            Fields {
                isolation_key: entry.input.cache.isolation_key,
                ..Fields::default()
            },
        );
        attach_extras(&mut inputs, &entry);

        let records = Records::default();
        *service::lock(&records.0) = inputs;
        assert_eq!(
            hlse::objects::Scheduler::request_extra(&records, 42, "tenant_tier").as_deref(),
            Some("gold")
        );
        assert_eq!(
            hlse::objects::Scheduler::request_extra(&records, 42, "step_width").as_deref(),
            Some("2")
        );
        assert_eq!(
            hlse::objects::Scheduler::request_extra(&records, 42, ISOLATION_KEY).as_deref(),
            Some("77")
        );
        assert_eq!(
            hlse::objects::Scheduler::request_extra(&records, 42, "missing"),
            None
        );

        // Even if a request carried a forged `isolation_key` entry in `extras`, the typed
        // `Fields::isolation_key` always wins and `Entry::extras` strips the reserved key.
        req.extras
            .insert(ISOLATION_KEY.to_owned(), "forged".to_owned());
        let entry = Entry::new(req, 1, Instant::now(), 16, false);
        let mut inputs = Inputs::default();
        inputs.fields.insert(
            42,
            Fields {
                isolation_key: entry.input.cache.isolation_key,
                ..Fields::default()
            },
        );
        attach_extras(&mut inputs, &entry);
        *service::lock(&records.0) = inputs;
        assert_eq!(
            hlse::objects::Scheduler::request_extra(&records, 42, ISOLATION_KEY).as_deref(),
            Some("77")
        );
    }

    #[test]
    fn schedule_switch_rollback_commit_and_committed_fault_fallback_to_builtin() {
        // Minimal deployment schedule module covering built-in `arrival` at `Schedule/schedule`:
        // answers `save` and `restore` cleanly so step-boundary `switch` succeeds, and traps on
        // `reject` so committed post-fault recovery must fall back to built-in `arrival`.
        let save_reply = hlse::abi::pack(32, 2);
        let restore_reply = hlse::abi::pack(32, 1);
        let wat = format!(
            r#"(module
                (@custom "hlse_abi" "{identity}")
                (import "hlse" "register"
                    (func $register (param i32 i32 i32 i32 i32 i32) (result i32)))
                (memory (export "memory") 1)
                (data (i32.const 0) "Schedule")
                (data (i32.const 16) "schedule")
                ;; `Ok(Vec::new())` (`[0, 0]`) and `Ok(())` (`[0]`) share prefix at offset 32.
                (data (i32.const 32) "\00\00")
                (func (export "hlse_alloc") (param i32) (result i32) i32.const 1024)
                (func (export "hlse_free") (param i32 i32))
                (func (export "hlse_invoke")
                    (param $dispatch i32) (param $entry i32) (param $method i32)
                    (param $input i32) (param $len i32) (result i64)
                    (if (i32.eq (local.get $method) (i32.const {save}))
                        (then (return (i64.const {save_reply}))))
                    (if (i32.eq (local.get $method) (i32.const {restore}))
                        (then (return (i64.const {restore_reply}))))
                    (unreachable))
                (func (export "main") (param i32 i32) (result i32)
                    (drop (call $register
                        (i32.const 0) (i32.const 8)
                        (i32.const 16) (i32.const 8)
                        (i32.const 1) (i32.const 0)))
                    i32.const 0))"#,
            identity = hlse::abi::IDENTITY,
            save = <dyn hlse::schedule::Schedule>::SAVE,
            restore = <dyn hlse::schedule::Schedule>::RESTORE,
        );
        let trapping = Module::new(&wat::parse_str(&wat).expect("wat parses"))
            .expect("trapping schedule module compiles");
        let builtins = registry::tree_builtins().expect("built-in packages build");
        let fuel = proto::config::DEFAULT_SCHEDULE_FUEL.get();

        let mut schedule =
            Schedule::new(builtins.clone(), None, fuel).expect("built-in schedule instantiates");
        assert!(!schedule.on_trial());
        assert_eq!(schedule.reject(Vec::new()).unwrap(), Vec::<usize>::new());

        // Trial switch -> second concurrent switch refused -> rollback restores built-in schedule.
        let prep1 = schedule
            .preparation()
            .prepare(builtins.clone(), Some(trapping.clone()))
            .expect("prepare trapping deployment");
        schedule.switch(prep1).expect("switch enters trial");
        assert!(schedule.on_trial());
        let prep_dup = schedule
            .preparation()
            .prepare(builtins.clone(), None)
            .expect("prepare duplicate while on trial");
        assert!(
            matches!(schedule.switch(prep_dup), Err(Fault::Illegal(_))),
            "a second switch while on trial must be refused"
        );
        schedule.rollback().expect("rollback ends trial");
        assert!(!schedule.on_trial());
        assert_eq!(schedule.reject(Vec::new()).unwrap(), Vec::<usize>::new());

        // Switch -> commit -> committed deployment faults -> recover falls back seamlessly to
        // covered built-in `arrival`.
        let prep2 = schedule
            .preparation()
            .prepare(builtins.clone(), Some(trapping))
            .expect("prepare trapping deployment for commit");
        schedule.switch(prep2).expect("switch enters trial");
        schedule.commit();
        assert!(!schedule.on_trial());

        let faulted = schedule.reject(Vec::new());
        assert!(
            matches!(faulted, Err(Fault::Package(_))),
            "committed trapping deployment must fault: {faulted:?}"
        );
        schedule
            .recover()
            .expect("committed fault falls back to built-in arrival");
        assert!(!schedule.on_trial());
        assert_eq!(schedule.reject(Vec::new()).unwrap(), Vec::<usize>::new());
    }

    /// `Schedule::{save_state, restore_state}` round-trips soft state across two independent
    /// `Schedule` instances (simulating an epoch switch where the daemon hands saved schedule
    /// state to the successor epoch).
    #[test]
    fn schedule_save_and_restore_state_crosses_independent_instances() {
        let builtins = registry::tree_builtins().expect("built-in packages build");
        let fuel = proto::config::DEFAULT_SCHEDULE_FUEL.get();
        let mut sched1 = Schedule::new(builtins.clone(), None, fuel).expect("sched1 opens");
        let saved = sched1.save_state().expect("sched1 saves state");

        let mut sched2 = Schedule::new(builtins.clone(), None, fuel).expect("sched2 opens");
        sched2
            .restore_state(saved.clone())
            .expect("sched2 restores state");
        assert_eq!(sched2.save_state().expect("sched2 re-saves state"), saved);
    }
}
