//! The deployment updater: pure state machine moving a deployment to a new generation, epoch or
//! program.
//!
//! Holds no channels, threads, locks, or clocks: time arrives as monotonic nanoseconds (`now_ns`),
//! every engine event and operator decision arrives through [`crate::machine::Machine::take`], and every effect
//! on the deployment and every record or notice leaves in order through [`crate::machine::Machine::next`].
//!
//! # Only the updater decides what the deployment does, and every end is reported as it was
//!
//! Every effect on the deployment is a value only the updater constructs: starting an engine
//! ([`Spawn`], [`Relaunch`], [`Restart`]), stopping one ([`Stop`]), commanding one ([`Command`],
//! a rollback among its commands), claiming and reclaiming storage ([`Claim`], [`KeepWeights`]),
//! publishing an epoch ([`Publish`]), copying a module's source ([`CopySource`]), asking for
//! room ([`Room`]) and replacing an engine's host program ([`Program`]). Their fields are private
//! and they have no public constructor, so a backend carries out what the updater asked for and
//! nothing else. None is `Clone`, and every report of how one
//! ended is made by consuming it ([`Stop::exited`], [`Stop::unknown`], [`Spawn::started`],
//! [`Relaunch::failed`], ...), so a backend cannot report an end of an effect it was not handed,
//! nor report one twice. The updater still checks each [`Done`] against the effects it awaits, and
//! a response to nothing it awaits changes nothing but [`Updater::refusals`].
//!
//! Storage is reclaimed only by a [`Claim`] the updater gives once every engine that used the
//! storage was proven ended: its node reaped it ([`Stop::exited`], or the engine's exit). A stop
//! whose end is unknown leaves the storage held, and the update's report says so.
//!
//! A backend that reclaims storage the updater did not ask to reclaim does not compile:
//!
//! ```compile_fail,E0451
//! use evoserve_core::updater::Claim;
//! let forged = Claim {
//!     ticket: 1,
//!     host: "host-0".to_owned(),
//!     epoch: 2,
//!     scopes: Vec::new(),
//!     retire: vec![1],
//!     release: Vec::new(),
//! };
//! ```
//!
//! Nor does one that has a replica's engine take a program the updater did not ask it to take:
//!
//! ```compile_fail,E0451
//! use evoserve_core::updater::Program;
//! let forged = Program {
//!     ticket: 1,
//!     host: "host-0".to_owned(),
//!     launch: 4,
//!     build: true,
//!     restore: false,
//! };
//! ```
//!
//! A program update ([`UpdateForm::Program`]) is a generation update whose replicas first take
//! the target's program in place: the first replica's engine builds the modules and every other
//! installs them, each end an input ([`Program::swapped`], [`Program::declined`],
//! [`Program::failed`]). The update commits once every replica executes the target's program;
//! a replica that does not take it takes the update back, restoring every replica that did, and
//! a restore that does not end in the serving program is named in the update's failure. A first
//! replica that declines the program as a generation's change has the update go on as one.
//! Before any replica takes the program, the update has every host of its engines (its nodes'
//! and its parked standbys') hold the deployment package's source, one [`CopySource`] at a time,
//! as a generation update does before its engines prepare: an engine builds or installs a module
//! of the source's digest from its own node's copy, and a copy that fails abandons the update.
//!
//! A recovery ([`UpdateForm::Recovery`]) starts replicas whose engines are gone directly at a new
//! epoch: each replica's start is an effect ([`Restart`]) whose end is an input
//! ([`Restart::started`], [`Restart::failed`]), and the epoch is recorded from those ends alone:
//! serving once a replica started, then published on every host, each publication's end an
//! input; released, the recovery abandoned, when none did. A start that failed leaves its
//! replica serving nothing and is the recovery's failure. Nothing else moves a recovery: it has
//! no trial, and the operator's decisions and the engines' events leave it as it is.
//!
//! A program update's parked standbys install the target's program once it committed, and a
//! promoted standby executes its replica's serving program ([`Input::PromoteStandby`]): each a
//! [`Program`] effect whose end is an input, as the replicas' engines' are.
//!
//! A backend that reports an end the updater did not ask about does not compile either:
//!
//! ```compile_fail,E0451
//! use evoserve_core::updater::{Done, Effect, Outcome};
//! let forged = Done { ticket: 1, effect: Effect::Stop { launch: 4 }, outcome: Outcome::Done };
//! ```
//!
//! Nor does one that reports the end of one stop twice:
//!
//! ```compile_fail,E0382
//! use evoserve_core::Machine;
//! use evoserve_core::updater::{Stop, Updater};
//!
//! fn reaped(updater: &mut Updater, stop: Stop) {
//!     updater.take(stop.exited(1));
//!     updater.take(stop.exited(2));
//! }
//! ```
//!
//! What the types allow, through the one loop that joins a machine and its backend
//! ([`crate::machine::run`]): a generation update of one serving engine, whose backend sends
//! each command and plays the engine's reports.
//!
//! ```
//! use std::collections::VecDeque;
//! use evoserve_core::machine::{Backend, run};
//! use evoserve_core::updater::{
//!     EngineCommand, EngineEvent, EngineReport, Input, Node, Output, Stage, UpdateForm,
//!     UpdateSpec, Updater,
//! };
//!
//! /// One serving engine of launch 4 on `host-0`, which takes every command at once.
//! struct Engine {
//!     events: VecDeque<Input>,
//!     ended: Option<Stage>,
//! }
//!
//! impl Backend<Updater> for Engine {
//!     fn perform(&mut self, output: Output) {
//!         let report = match output {
//!             Output::Command(command) => match command.command() {
//!                 EngineCommand::Prepare { update, generation } => EngineReport::Prepared {
//!                     generation: *generation,
//!                     uncompared: Vec::new(),
//!                     update: *update,
//!                 },
//!                 EngineCommand::Switch { generation, update } => EngineReport::Switched {
//!                     generation: *generation,
//!                     update: *update,
//!                 },
//!                 _ => return,
//!             },
//!             Output::UpdateEnded { stage, .. } => {
//!                 self.ended = Some(stage);
//!                 return;
//!             }
//!             _ => return,
//!         };
//!         self.events.push_back(Input::Events {
//!             events: vec![EngineEvent::Report {
//!                 host: "host-0".to_owned(),
//!                 launch: 4,
//!                 report,
//!             }],
//!             now_ns: 2,
//!         });
//!     }
//!
//!     fn wait(&mut self) -> Option<Input> {
//!         self.events.pop_front()
//!     }
//! }
//!
//! let spec = UpdateSpec {
//!     number: 1,
//!     digest: "next".to_owned(),
//!     serving_epoch: 1,
//!     group: "engine".to_owned(),
//!     target_modules: "next".to_owned(),
//!     has_package_source: false,
//!     nodes: vec![Node::new("host-0".to_owned(), 0, 4, 4, Vec::new(), "L".to_owned(), 1)],
//!     trial_ns: 10,
//!     form: UpdateForm::Generation,
//! };
//! let mut updater = Updater::new();
//! let mut engine = Engine {
//!     events: VecDeque::from([
//!         Input::Apply { spec, now_ns: 1 },
//!     ]),
//!     ended: None,
//! };
//! run(&mut updater, &mut engine);
//! assert_eq!(updater.in_flight(), Some((1, Stage::Trial)));
//!
//! // The trial's end commits the update.
//! engine.events.push_back(Input::Tick { now_ns: 100 });
//! run(&mut updater, &mut engine);
//! assert_eq!(engine.ended, Some(Stage::Committed));
//! assert_eq!(updater.refusals(), 0);
//! ```
//!
//! Fully verified in place with Verus without trusted axioms or unverified escapes:
//! - Internal state uses `Vec`-backed sorted sets/maps and `crate::collections::FifoQueue<Output>`.
//! - `Machine::take` preserves `Updater::inv()` and is a step of `spec_step`: one step of the 1-to-1
//!   TLA+ transition system on the abstract view, the output sequence only extended by the step's
//!   outputs, every effect among them awaited, and a response to nothing awaited refused with no
//!   other change.
//! - The TLA+ specification (`spec_init`, `spec_next`, `spec_inv`) proves inductive preservation
//!   and all safety properties in `tools/verification/convergence/README.md`:
//!   - C1 (`CurrentConverged`, `CurrentCommitted`, `ServesCurrent`),
//!   - C2 (`OneGeneration`, `HeldGraphs`, `NoNewAfterRollback`, `ReleasedAfterCommit`),
//!   - C3 (`Faithful`, `Holding`),
//!   - E1–E4 (`RoleOnly`, `SwitchMovesNoBlock`, `KeptEpoch`, `OneAtATime`).


mod effects;
mod helpers;
mod spec;
#[cfg(test)]
mod tests;
mod transitions;
mod types;

// The helpers' public items are specification items, erased outside Verus.
#[cfg(any(test, feature = "verification"))]
pub use effects::replayed;
#[cfg(verus_keep_ghost)]
pub use helpers::*;
pub use spec::*;
#[cfg(verus_keep_ghost)]
pub use transitions::*;
pub use types::*;
