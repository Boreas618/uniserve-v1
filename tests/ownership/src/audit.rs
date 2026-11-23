//! Defects of the EvoServe audit (`specs/core-audit.md` §4) that the rules make unwritable, in
//! whole or in the part an interface of the core types.
//!
//! Each item is one finding, numbered as the audit numbers it; its doctests are the defect,
//! which does not compile, and the same code without the defect, which compiles and runs. Where
//! the defect's own act still compiles (its outcome then rests on the trusted base, or waits for
//! the interface to reach the serving path), the item says so and shows that code as well.

/// Finding 1: the engine advanced its requests' progress and launched a step before the core's
/// scheduler refused it.
///
/// In the serving machine ([`Serving`]) a batch reaches a group's ranks only as a [`Launch`],
/// which the machine makes once its scheduler accepted the step and the pool placed every
/// position the step writes. Launching a step the core did not accept means forging one, whose
/// fields are private (E0451):
///
/// ```compile_fail,E0451
/// use evoserve_core::serving::Launch;
///
/// fn run(_: Launch) {}
///
/// // The scheduler refused the step; the backend launches it anyway.
/// run(Launch { launch: todo!(), rows: Vec::new() });
/// ```
///
/// Without the defect: the backend runs the launches the machine hands it, and reports each one's
/// end by consuming it.
///
/// ```
/// use evoserve_core::serving::{Input, Launch, Output};
///
/// fn perform(output: Output, running: &mut Vec<Launch>) {
///     if let Output::Launch(launch) = output {
///         running.push(launch);
///     }
/// }
///
/// fn ended(launch: Launch) -> Input {
///     launch.finished(Vec::new())
/// }
///
/// let mut running = Vec::new();
/// perform(Output::Fault(evoserve_core::Fault::NoHandle(1)), &mut running);
/// assert!(running.into_iter().map(ended).next().is_none());
/// ```
///
/// The serving path does not run this machine yet: the engine launches its own batches
/// (`defects.toml`).
///
/// [`Serving`]: evoserve_core::serving::Serving
/// [`Launch`]: evoserve_core::serving::Launch
pub mod u01 {}

/// Finding 12: the daemon consumed the received bytes of a commit the `Connections` machine
/// refused, and started the response stream for them, so the client received a response body
/// without its head and the request ran twice.
///
/// Acting on committed request bytes takes a [`Delivered`], which only the machine constructs
/// and only for a commit it accepted. Starting a response for bytes the machine did not commit
/// therefore means forging one, whose fields are private (E0451):
///
/// ```compile_fail,E0451
/// use evoserve_core::connections::Delivered;
///
/// fn start_response(_: Delivered) {}
///
/// // The commit of these bytes was refused; the daemon starts their response anyway.
/// start_response(Delivered { connection: 1, offset: 0, bytes: b"GET / HTTP/1.1\r\n\r\n".to_vec() });
/// ```
///
/// Nor can the daemon go on to consume the bytes it handed the handler once it reported the
/// handler's commit, refused or not: the report consumed the call (E0382).
///
/// ```compile_fail,E0382
/// use evoserve_core::Machine;
/// use evoserve_core::connections::{Connections, Input, Output};
/// use evoserve_core::machine::drain;
///
/// fn consume(_: &[u8]) {}
///
/// let mut machine = Connections::new([0]);
/// machine.take(Input::Take { listener: 0 });
/// let Some(Output::Grant(grant)) = machine.next() else { panic!("no take granted") };
/// machine.take(grant.accepted(1));
/// machine.take(Input::Read { connection: 1, bytes: b"GET / HTTP/1.1\r\n\r\n".to_vec() });
/// machine.take(Input::AcceptStart { connection: 1, len: 18 });
/// for output in drain(&mut machine) {
///     if let Output::Call(call) = output {
///         machine.take(call.commit(18));
///         consume(call.bytes());
///     }
/// }
/// ```
///
/// Without the defect: the daemon acts only on the [`Delivered`] a commit yields. A commit that
/// answers a call of an engine lost before the answer arrived is refused, and yields none.
///
/// ```
/// use evoserve_core::Machine;
/// use evoserve_core::connections::{Connections, Input, Output};
/// use evoserve_core::machine::drain;
///
/// let mut machine = Connections::new([0]);
/// machine.take(Input::Take { listener: 0 });
/// let Some(Output::Grant(grant)) = machine.next() else { panic!("no take granted") };
/// machine.take(grant.accepted(1));
/// machine.take(Input::Read { connection: 1, bytes: b"GET / HTTP/1.1\r\n\r\n".to_vec() });
/// machine.take(Input::AcceptStart { connection: 1, len: 18 });
/// let call = drain(&mut machine)
///     .into_iter()
///     .find_map(|output| match output {
///         Output::Call(call) => Some(call),
///         _ => None,
///     })
///     .expect("the machine hands the unread bytes to the handler");
///
/// // The engine that ran the handler is lost and replaced before the handler's answer arrives.
/// machine.take(Input::LoseEngine);
/// machine.take(Input::RestartEngine);
/// drain(&mut machine);
/// let refusals = machine.refusals();
///
/// machine.take(call.commit(18));
/// let answered = drain(&mut machine);
/// assert!(matches!(answered.as_slice(), [Output::Fault(_)]), "{answered:?}");
/// assert_eq!(machine.refusals(), refusals + 1);
/// assert_eq!(machine.rx_off(1), 0);
/// ```
///
/// [`Delivered`]: evoserve_core::connections::Delivered
pub mod u12 {}

/// Finding 7: positions whose step failed or was discarded were published as a shared prefix.
/// The same act publishes a recurrent-state snapshot under a boundary its content does not
/// match (finding 8; KVGuard B15 and B22).
///
/// In the serving machine a block is published only as a [`Publish`], which the machine makes
/// when a launched step's end commits the block, under the key the context layer computed from
/// the request's record. Publishing anything else means forging one, whose fields are private
/// (E0451):
///
/// ```compile_fail,E0451
/// use evoserve_core::serving::Publish;
///
/// fn publish(_: Publish) {}
///
/// // The step was discarded; the backend publishes its positions anyway.
/// publish(Publish { request: 1, slot: 0, group: 0, blocks: Vec::new() });
/// ```
///
/// Without the defect: the backend publishes the blocks the machine names and answers with the
/// identities the pool gave them, by consuming the [`Publish`].
///
/// ```
/// use evoserve_core::serving::{Input, Publish};
///
/// fn published(publish: Publish, first: usize) -> Input {
///     let count = publish.blocks().len();
///     publish.learned((first..first + count).collect())
/// }
/// ```
///
/// The serving path does not run this machine yet: the engine's own tables publish what the
/// engine states (`defects.toml`).
///
/// [`Publish`]: evoserve_core::serving::Publish
pub mod u07 {}

/// Finding 13: the daemon reported a relaunch under the previous instance's number when nothing
/// started.
///
/// Every end of an effect the updater asked for is made by consuming the effect, so a report the
/// updater did not ask for does not compile (E0451):
///
/// ```compile_fail,E0451
/// use evoserve_core::updater::{Done, Effect, Outcome};
///
/// let forged = Done { ticket: 1, effect: Effect::Relaunch { launch: 4 }, outcome: Outcome::Started(4) };
/// ```
///
/// The defect's own act compiles: the [`Relaunch`] the updater handed the daemon is reported as
/// started at a launch number the daemon states. Stated at the previous one, the launch it
/// replaces, it is no start and ends the relaunch as failed, so the replica serves nothing (the
/// daemon's test `a_relaunch_stated_at_the_launch_it_replaces_is_no_start`). That any other
/// number is the launch the node actually started rests on the daemon's supervision, which
/// allocates launch numbers to every start, the updater's and its own replacements' alike
/// (`defects.toml`).
///
/// ```
/// use evoserve_core::updater::{Input, Relaunch};
///
/// fn report(relaunch: Relaunch, started: Option<u64>, now_ns: u64) -> Input {
///     let launch = started.unwrap_or(relaunch.launch());
///     relaunch.started(launch, now_ns)
/// }
/// ```
///
/// [`Relaunch`]: evoserve_core::updater::Relaunch
pub mod u13 {}

/// Finding 14: host programs were swapped on a replica outside the update machine.
///
/// A replica's engine takes a program only as a [`Program`] the updater asked for, whose end is
/// reported by consuming it; a swap the updater did not ask for does not compile (E0451):
///
/// ```compile_fail,E0451
/// use evoserve_core::updater::Program;
///
/// fn take(_: Program) {}
///
/// take(Program { ticket: 1, host: "rank-0".to_owned(), launch: 4, build: true, restore: false });
/// ```
///
/// Without the defect: the daemon carries out the program the updater asked for and reports how
/// it ended.
///
/// ```
/// use evoserve_core::updater::{Input, Program};
///
/// fn ended(program: Program, swapped: bool, now_ns: u64) -> Input {
///     if swapped {
///         program.swapped(now_ns)
///     } else {
///         program.failed("the engine did not take it".to_owned(), now_ns)
///     }
/// }
/// ```
///
/// The daemon's command that has an engine take a program carries the updater's [`Program`]
/// (`daemon::engine::client::EngineClient::take_program`, whose doctests show that a take without
/// it, and the daemon's former operation of its own, do not compile: E0061, E0599), and hands it
/// back with the engine's reply, so the daemon's leader issues one only for a [`Program`] the
/// updater asked for.
///
/// [`Program`]: evoserve_core::updater::Program
pub mod u14 {}

/// Finding 15: the backend that carried out the updater's commands dropped their results, and
/// answered every stop as done.
///
/// A result the updater did not ask for does not compile (E0451), nor does one reported twice
/// (E0382):
///
/// ```compile_fail,E0451
/// use evoserve_core::updater::{Done, Effect, Outcome};
///
/// let forged = Done { ticket: 1, effect: Effect::Stop { launch: 4 }, outcome: Outcome::Done };
/// ```
///
/// ```compile_fail,E0382
/// use evoserve_core::Machine;
/// use evoserve_core::updater::{Stop, Updater};
///
/// fn reaped(updater: &mut Updater, stop: Stop) {
///     updater.take(stop.exited(1));
///     updater.take(stop.exited(2));
/// }
/// ```
///
/// Every effect is `#[must_use]`: an effect the backend is handed and leaves unused is a
/// diagnostic, an error under the workspace's lints:
///
/// ```compile_fail
/// #![deny(unused_must_use)]
/// use evoserve_core::updater::Stop;
///
/// fn dropped(handed: impl FnOnce() -> Stop) {
///     handed();
/// }
/// ```
///
/// The defect's own act still compiles: Rust's types are affine, so a [`Stop`] moved into a
/// binding and dropped without its result compiles, and so does one answered as exited although
/// the node never reaped the process. A drop guard would make every daemon's end with an effect in
/// flight (its exit, or its exec handing the deployment over) a fault, and the proof of a reaping
/// is the node's reply, a value of another process that no type of the core can certify; reporting
/// each result as it was rests on the backend (`defects.toml`).
///
/// ```
/// use evoserve_core::updater::{Input, Stop};
///
/// fn dropped(_: Stop) {}
///
/// fn answered(stop: Stop, now_ns: u64) -> Input {
///     stop.exited(now_ns)
/// }
/// ```
///
/// [`Stop`]: evoserve_core::updater::Stop
pub mod u15 {}
