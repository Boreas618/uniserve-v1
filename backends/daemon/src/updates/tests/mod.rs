//! The update's phase machine against the fake engines at the process
//! interface (`testkit::process`): every transition, failure and rollback
//! path of both forms, as the commands the engines were sent, the requests
//! the nodes were asked, the epoch records and the status report state them.

use std::sync::Arc;
use std::time::{Duration, Instant};

use proto::admin::{EpochState, Failure, FailureKind, Phase, PreviousEpoch};
use proto::process::{self, command};
use proto::report::SchedulerStats;
use testkit::process::Refusals;

use crate::config::{Config, UpdateConfig};
use crate::epoch::{Epoch, EpochId, EpochRecord, Epochs};
use crate::supervision::processes::Processes;
use crate::test_support::{Engines, Seen};
use crate::updates::change::{Serving, Sides};
use crate::updates::observe::Observer;
use crate::updates::observe::{Baseline, Trial};
use crate::updates::update::{EpochSwitch, Node, Recovery, Update};
use crate::updates::{Transition, Updater};

/// A trial long enough that no test reaches its end, so only a decision ends it.
const LONG: Duration = Duration::from_secs(3600);

/// The epoch that serves when a test begins, and the epoch form's target.
const SERVING: u64 = 1;
const TARGET: u64 = 2;

/// The launch generations of the serving engine, of a second serving engine
/// and of the epoch form's targets.
const PREVIOUS: u64 = 4;
const SECOND: u64 = 5;
const SPAWNED: u64 = 9;
const SPAWNED_PEER: u64 = 10;

/// The build the fake engines greet with.
const BUILD: &str = "2.0.0+target";

const HOST: &str = "host-0";
const OTHER: &str = "host-1";

/// A deployment whose engines and nodes are fakes: the updater under test,
/// its epoch records and the fakes it commands.
struct Deployment {
    epochs: Arc<Epochs>,
    updater: Updater,
    engines: Engines,
    transitions: tokio::sync::mpsc::UnboundedReceiver<Transition>,
    /// What the deployment serves, and what the update under test moves it to.
    serving: Epoch,
    target: Epoch,
    /// The serving epoch's record.
    recorded: EpochId,
}

impl Deployment {
    /// A deployment that serves epoch [`SERVING`] on one engine, whose nodes
    /// refuse what `refusals` names.
    fn new(refusals: Refusals) -> Self {
        let epochs = Arc::new(Epochs::default());
        let (mut engines, link) = Engines::link(refusals);
        engines.serve(PREVIOUS);
        let processes = Processes::new(
            Arc::clone(&epochs),
            "deployment".to_owned(),
            link,
            crate::test_support::recorder(),
        );
        let updater = Updater::new(Arc::clone(&epochs), processes);
        let transitions = updater.transitions().expect("the log is read once");

        let serving = Epoch::of(Config::default()).expect("the configuration resolves");
        let recorded = epochs.record(
            SERVING,
            EpochRecord {
                config: serving.engine.clone(),
                previous: None,
                status: EpochState::Serving,
                generation: Some(1),
            },
        );
        // The updater takes the serving epoch's record as a daemon's next image does.
        updater.adopt_records(Vec::new());
        // The target serves another module of the deployment's root package.
        let mut target = serving.clone();
        target.engine.package = Some(proto::config::Package {
            directory: "/deployment".to_owned(),
            digest: "next".to_owned(),
            kernels: proto::config::Kernels::new(),
        });
        Self {
            epochs,
            updater,
            engines,
            transitions,
            serving,
            target,
            recorded,
        }
    }

    /// The serving engines a generation update moves: one, or two.
    fn nodes(&mut self, engines: usize) -> Vec<Node> {
        let mut nodes = vec![Node::new(
            HOST.to_owned(),
            0,
            PREVIOUS,
            PREVIOUS,
            scopes(0..1),
            self.layout(),
            SERVING,
        )];
        if engines == 2 {
            self.engines.serve(SECOND);
            nodes.push(Node::new(
                HOST.to_owned(),
                1,
                SECOND,
                SECOND,
                scopes(1..2),
                self.layout(),
                SERVING,
            ));
        }
        nodes
    }

    /// The layout the serving engines and, unless a test moves them across layouts
    /// ([`Self::across_layouts`]), the targets lay their device memory out in.
    fn layout(&self) -> proto::config::Layout {
        self.target.engine.layout()
    }

    /// Moves `switch`'s targets to another layout than the serving engines' (another slot
    /// count): their regions are their own, so the serving engines give their memory back as
    /// they drain and the targets grow into it.
    fn across_layouts(&self, switch: &mut EpochSwitch) {
        for (launch, _) in &mut switch.launches {
            launch.engine_config.max_running_requests = launch
                .engine_config
                .max_running_requests
                .checked_add(1)
                .expect("a slot count below the maximum");
        }
        switch.target_layouts = switch
            .launches
            .iter()
            .map(|(launch, _)| launch.engine_config.layout())
            .collect();
    }

    /// A generation update numbered `number` over `engines` serving engines.
    fn generation(&mut self, number: u64, engines: usize, trial: Duration) -> Update {
        let nodes = self.nodes(engines);
        Update::generation(
            number,
            self.target.clone(),
            self.recorded,
            "engine".to_owned(),
            nodes,
            trial,
        )
    }

    /// An epoch update numbered `number` from the one serving engine to one
    /// target engine on the same node, whose previous epoch keeps `keeps` and
    /// which rolls back on a lost target.
    fn epoch(&self, number: u64, keeps: PreviousEpoch, trial: Duration) -> Update {
        self.epoch_losing(number, keeps, trial, false)
    }

    /// [`Self::epoch`] whose plan starts a target lost once the switch began
    /// again in its place when `relaunch` (`EpochSwitch::relaunch`, what the
    /// serving controllers state of a lost target).
    fn epoch_losing(
        &self,
        number: u64,
        keeps: PreviousEpoch,
        trial: Duration,
        relaunch: bool,
    ) -> Update {
        let mut switch = self.switch(vec![(target_launch(HOST, 0, SPAWNED), Vec::new())]);
        switch.keeps = keeps;
        switch.relaunch = relaunch;
        let nodes = vec![Node::new(
            HOST.to_owned(),
            0,
            PREVIOUS,
            PREVIOUS,
            scopes(0..1),
            self.layout(),
            SERVING,
        )];
        self.epoch_over(number, nodes, switch, trial)
    }

    /// The epoch form's target: epoch [`TARGET`], started from `launches`,
    /// with the previous epoch keeping its weights, the default drain and the
    /// layout unchanged.
    fn switch(&self, launches: Vec<(proto::config::EngineArgs, Vec<u64>)>) -> EpochSwitch {
        let mut record = self.epochs.get(SERVING).expect("the serving record");
        record.generation = None;
        let launches = launches
            .into_iter()
            .map(|(mut launch, inherit)| {
                launch.engine_config = self.target.engine.clone();
                (launch, inherit)
            })
            .collect();
        EpochSwitch {
            epoch: TARGET,
            record,
            launches,
            keeps: PreviousEpoch::Weights,
            recompute: false,
            drain: Duration::from_secs_f64(UpdateConfig::default().drain_s),
            complete: false,
            share: hlse_core::updater::WHOLE,
            relaunch: false,
            target_layouts: vec![self.layout()],
            bystanders: Vec::new(),
        }
    }

    /// An epoch update numbered `number` from the serving engines `nodes` to
    /// `switch`'s targets.
    fn epoch_over(
        &self,
        number: u64,
        nodes: Vec<Node>,
        switch: EpochSwitch,
        trial: Duration,
    ) -> Update {
        Update::epoch(
            number,
            self.target.clone(),
            self.recorded,
            "engine".to_owned(),
            nodes,
            switch,
            trial,
        )
    }

    /// The deployment's `count` serving replicas on [`HOST`], as an epoch change finds them:
    /// replica `i` is one engine of launch generation [`PREVIOUS`]` + i` holding group rank `i`,
    /// serving the serving epoch's launch.
    fn serving_replicas(&mut self, count: u32) -> Vec<Serving> {
        (0..count)
            .map(|index| {
                let generation = PREVIOUS + u64::from(index);
                if generation != PREVIOUS {
                    self.engines.serve(generation);
                }
                let mut launch = target_launch(HOST, index, generation);
                launch.engine_config = self.serving.engine.clone();
                launch.epoch = SERVING;
                launch.predecessor = None;
                launch.replica = index;
                Serving {
                    launch: Some(launch),
                    nodes: vec![Node::new(
                        HOST.to_owned(),
                        index,
                        generation,
                        generation,
                        scopes(index..index + 1),
                        self.layout(),
                        SERVING,
                    )],
                }
            })
            .collect()
    }

    /// The launches of `count` target replicas on [`HOST`]: target `j` is one engine of launch
    /// generation [`SPAWNED`]` + j` holding group rank `j`, running the target's package.
    fn target_replicas(&self, count: u32) -> Vec<proto::config::EngineArgs> {
        (0..count)
            .map(|index| {
                let mut launch = target_launch(HOST, index, SPAWNED + u64::from(index));
                launch.engine_config = self.target.engine.clone();
                launch.replica = index;
                launch
            })
            .collect()
    }

    /// An epoch update numbered `number` from the `serving` replicas to the `targets`, over the
    /// sides the update's entry gives the change ([`Sides::of`]), whose drains are complete when
    /// `complete` (the target's model files process requests otherwise).
    fn change(
        &self,
        number: u64,
        serving: Vec<Serving>,
        targets: Vec<proto::config::EngineArgs>,
        complete: bool,
    ) -> Update {
        let sides = Sides::of(serving, targets);
        let mut switch = self.switch(Vec::new());
        switch.complete = complete;
        switch.launches = sides
            .targets
            .into_iter()
            .map(|(_, launch)| (launch, Vec::new()))
            .collect();
        switch.target_layouts = switch
            .launches
            .iter()
            .map(|(launch, _)| launch.engine_config.layout())
            .collect();
        switch.bystanders = sides.bystanders;
        self.epoch_over(number, sides.draining, switch, LONG)
    }

    /// Sends what the engine of launch generation `launch` withheld, and runs
    /// the update on.
    fn release(&mut self, launch: u64) {
        for report in self.engines.engine(launch).release() {
            self.engines.report(launch, report);
        }
        self.run();
    }

    /// Applies `update` and runs it as far as the fakes take it; returns the update as it
    /// stood when it started, as the admin API serializes it.
    fn apply(&mut self, update: Update) -> serde_json::Value {
        let report = self.updater.apply(update).expect("no update is in flight");
        self.run();
        serde_json::to_value(report).expect("a report serializes")
    }

    /// Runs the update as far as the fakes take it.
    fn run(&mut self) {
        self.engines.run(&self.updater, BUILD);
    }

    /// Lets the nodes reply to every request the update sent, as they do at once, and nothing
    /// more: no engine starts and no command is delivered.
    fn settle(&mut self) {
        self.engines.settle(&self.updater);
    }

    /// Plays the owner of the previous epoch's replicas: it starts again the engine of launch
    /// `previous` the update asks it to, at launch `started` or not at all for the reason stated,
    /// and reports it by consuming the update's relaunch of it.
    fn relaunch(&mut self, previous: u64, started: Result<u64, &str>) {
        let asked = self.updater.relaunches();
        let launches: Vec<u64> = asked.iter().map(|relaunch| relaunch.launch()).collect();
        assert_eq!(
            launches,
            [previous],
            "the update asks to start launch {previous} again"
        );
        for relaunch in asked {
            match started {
                Ok(launch) => {
                    self.engines.start_controlled(HOST, launch, BUILD);
                    self.updater.done(|now_ns| relaunch.started(launch, now_ns));
                }
                Err(reason) => self
                    .updater
                    .done(|now_ns| relaunch.failed(reason.to_owned(), now_ns)),
            }
        }
    }

    /// Plays the owner of every previous-epoch engine the update asks to start again: each starts
    /// on [`HOST`] at the launch generation `started` names for the launch it replaces. Returns
    /// the launches started, in the order asked.
    fn relaunch_all(&mut self, started: impl Fn(u64) -> u64) -> Vec<u64> {
        let mut launches = Vec::new();
        for relaunch in self.updater.relaunches() {
            let launch = started(relaunch.launch());
            self.engines.start_controlled(HOST, launch, BUILD);
            self.updater.done(|now_ns| relaunch.started(launch, now_ns));
            launches.push(launch);
        }
        launches
    }

    /// The engines the update asked their nodes to stop, each once, in the order first asked:
    /// the trial stops the previous epoch once it drained and the commit stops it again, so which
    /// engines were stopped, not how often, is what an update states.
    fn stopped(&self) -> Vec<Option<u64>> {
        let mut stopped = Vec::new();
        for launch in self.engines.stops() {
            if !stopped.contains(&launch) {
                stopped.push(launch);
            }
        }
        stopped
    }

    /// The phases updates entered since the last call, in order.
    fn entered(&mut self) -> Vec<&'static str> {
        let mut entered = Vec::new();
        while let Ok(transition) = self.transitions.try_recv() {
            if transition.lost.is_none() {
                entered.push(transition.phase.name());
            }
        }
        entered
    }

    /// The update as the status reports it, serialized as the admin API does.
    fn status(&self) -> serde_json::Value {
        serde_json::to_value(self.updater.status().expect("an update ran"))
            .expect("a report serializes")
    }

    /// The record of epoch `epoch`.
    fn record(&self, epoch: u64) -> EpochRecord {
        self.epochs.get(epoch).expect("the epoch's record")
    }
}

/// The storage scopes of the deployment's ranks `ranks` of its group `model`.
fn scopes(ranks: std::ops::Range<u32>) -> Vec<process::Scope> {
    ranks
        .map(|rank| process::Scope {
            group: "model".to_owned(),
            rank,
        })
        .collect()
}

/// The launch file of the target engine `launch` on `host`, whose first rank
/// is group rank `rank`: it starts parked, succeeding the serving epoch.
fn target_launch(host: &str, rank: u32, launch: u64) -> proto::config::EngineArgs {
    let options = Config::default();
    let mut args = proto::config::EngineArgs::new(
        crate::config::engine_config(&options).expect("the configuration resolves"),
    );
    args.epoch = TARGET;
    args.host = host.to_owned();
    args.rank = rank;
    args.engine = launch;
    args.predecessor = Some(proto::request::wire::Predecessor {
        epoch: SERVING,
        lent: 0.0,
    });
    args
}

/// The kinds of `commands`, by name, for an order a test states.
fn names(commands: &[command::Kind]) -> Vec<&'static str> {
    commands
        .iter()
        .map(|kind| match kind {
            command::Kind::Prepare(_) => "prepare",
            command::Kind::Switch(_) => "switch",
            command::Kind::Commit(_) => "commit",
            command::Kind::Rollback(_) => "rollback",
            command::Kind::Drain(_) => "drain",
            command::Kind::Promote(_) => "promote",
            command::Kind::Pause(_) => "pause",
            command::Kind::Grow(_) => "grow",
            command::Kind::Room(_) => "room",
            command::Kind::Dialed(_) => "dialed",
            command::Kind::Sent(_) => "sent",
            command::Kind::Received(_) => "received",
            command::Kind::HungUp(_) => "hung_up",
            command::Kind::Listened(_) => "listened",
            command::Kind::Accepted(_) => "accepted",
            command::Kind::Unlistened(_) => "unlistened",
        })
        .collect()
}

fn decision(reason: &str) -> Failure {
    Failure::new(FailureKind::Decision, reason.to_owned())
}

// --- the generation form ------------------------------------------------------------------------

/// A generation update prepares, switches and serves on trial; a commit
/// records the new modules as the epoch's and tells the engine to release
/// the kept generation.
#[test]
fn a_generation_update_serves_on_trial_and_a_commit_keeps_it() {
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.generation(1, 1, LONG);
    let report = deployment.apply(update);
    assert_eq!(report["change"], "generation");
    assert_eq!(report["phase"], "preparing");

    assert_eq!(deployment.entered(), ["preparing", "switching", "trial"]);
    assert_eq!(
        names(&deployment.engines.received(PREVIOUS)),
        ["prepare", "switch"]
    );
    // The switch names the generation the engine numbered when it prepared.
    assert_eq!(
        deployment.engines.received(PREVIOUS)[1],
        command::Kind::Switch(process::Switch {
            generation: 2,
            update: 1
        })
    );
    let status = deployment.status();
    assert_eq!(status["phase"], "trial");
    assert_eq!(status["generation"], 2);

    // On trial the record names the new modules and keeps the previous ones.
    let record = deployment.record(SERVING);
    assert_eq!(record.status, EpochState::Trial);
    assert_eq!(record.config, deployment.target.engine);
    assert_eq!(record.previous, Some(deployment.serving.engine.clone()));

    assert!(deployment.updater.commit().is_some());
    deployment.run();
    assert_eq!(deployment.entered(), ["committed"]);
    assert_eq!(
        names(&deployment.engines.received(PREVIOUS)),
        ["prepare", "switch", "commit"]
    );
    let record = deployment.record(SERVING);
    assert_eq!(record.status, EpochState::Serving);
    assert_eq!(record.config, deployment.target.engine);
    assert_eq!(record.previous, None);
    assert_eq!(deployment.updater.in_flight(), None);
    assert_eq!(deployment.status()["phase"], "committed");
}

/// A generation update converges only once every engine its commit reached released the
/// generation its trial kept and reported `Committed`: until then it stays in flight in its
/// committed phase, unsettled, and a change waits for it; then it leaves the flight, and the next
/// update's prepare reaches the engines.
#[test]
fn a_generation_update_converges_once_every_engine_released_what_it_kept() {
    use futures::FutureExt as _;

    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.generation(1, 2, LONG);
    deployment.apply(update);
    assert_eq!(deployment.entered(), ["preparing", "switching", "trial"]);

    // The second engine's release of the kept generation is slow: its `Committed` is late.
    deployment.engines.engine(SECOND).withhold();
    deployment.updater.commit().expect("an update is on trial");
    deployment.run();
    assert_eq!(deployment.entered(), ["committed"]);
    assert_eq!(
        names(&deployment.engines.received(SECOND)),
        ["prepare", "switch", "commit"]
    );
    assert_eq!(deployment.updater.in_flight(), Some((1, Phase::Committed)));
    let mut settled = Box::pin(deployment.updater.settled(1));
    let mut waiting = Box::pin(deployment.updater.committed_ended());
    assert!(
        (&mut settled).now_or_never().is_none(),
        "settled while an engine still releases what the update kept"
    );
    assert!(
        (&mut waiting).now_or_never().is_none(),
        "a change began while an engine still releases what the update kept"
    );

    for report in deployment.engines.engine(SECOND).release() {
        deployment.engines.report(SECOND, report);
    }
    deployment.engines.run(&deployment.updater, BUILD);
    assert_eq!(deployment.updater.in_flight(), None);
    assert_eq!(settled.now_or_never(), Some(Some(Phase::Committed)));
    assert!(matches!(waiting.now_or_never(), Some(Ok(()))));

    // The next update prepares on both engines.
    let next = deployment.generation(2, 1, LONG);
    deployment.apply(next);
    assert_eq!(
        names(&deployment.engines.received(PREVIOUS)),
        ["prepare", "switch", "commit", "prepare", "switch"]
    );
}

/// An engine that exits before it reported its commit's end releases nothing more: the update
/// leaves the flight without it.
#[test]
fn an_engine_that_exits_during_its_commit_is_awaited_no_more() {
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.generation(1, 2, LONG);
    deployment.apply(update);
    deployment.engines.engine(SECOND).withhold();
    deployment.updater.commit().expect("an update is on trial");
    deployment.run();
    assert_eq!(deployment.updater.in_flight(), Some((1, Phase::Committed)));

    deployment.engines.exit(HOST, SECOND, "signal: 9 (SIGKILL)");
    deployment.run();
    assert_eq!(deployment.updater.in_flight(), None);
}

/// An update's end stays known however many updates end after it: a rolled-back update is
/// still read as rolled back once seventeen later updates ended, so neither a revision's converge
/// nor a follower decides from an end that is gone.
#[test]
fn an_updates_end_stays_known_after_many_later_ends() {
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.generation(1, 1, LONG);
    deployment.apply(update);
    deployment
        .updater
        .rollback(decision("the target responds worse"))
        .expect("an update is on trial");
    deployment.run();
    assert_eq!(deployment.updater.phase_of(1), Some(Phase::RolledBack));

    for number in 2..=18 {
        let update = deployment.generation(number, 1, LONG);
        deployment.apply(update);
        deployment
            .updater
            .rollback(decision("the operator"))
            .expect("an update is in flight");
        deployment.run();
        assert_eq!(
            deployment.updater.in_flight(),
            None,
            "update {number} ended"
        );
    }
    assert_eq!(deployment.updater.phase_of(1), Some(Phase::RolledBack));
}

/// A preparation that fails abandons the update: nothing that serves
/// changed, the record is the serving one's, and the target stays available.
#[test]
fn a_failed_preparation_abandons_the_update_and_nothing_changed() {
    let mut deployment = Deployment::new(Refusals::default());
    deployment
        .engines
        .engine(PREVIOUS)
        .refuse_prepare("the package has no module for this key");
    let update = deployment.generation(1, 1, LONG);
    deployment.apply(update);

    assert_eq!(deployment.entered(), ["preparing", "abandoned"]);
    assert_eq!(deployment.engines.engine(PREVIOUS).generation(), 1);
    let record = deployment.record(SERVING);
    assert_eq!(record.status, EpochState::Serving);
    assert_eq!(record.config, deployment.serving.engine);
    let status = deployment.status();
    assert_eq!(status["phase"], "abandoned");
    assert_eq!(status["failure"]["kind"], "prepare_failed");
    assert_eq!(
        deployment.updater.unavailable(&deployment.target),
        None,
        "an abandoned update marks nothing unavailable"
    );
}

/// A target whose start fails before it parks abandons the epoch update as a
/// failed preparation with the engine's reason, the kind the leader states
/// when the same target does not join: the serving epoch serves on, and grows into what the
/// target's retired storage freed.
#[test]
fn a_target_that_does_not_start_abandons_the_update_as_a_failed_preparation() {
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.epoch(1, PreviousEpoch::Weights, LONG);
    deployment
        .updater
        .apply(update)
        .expect("no update is in flight");
    deployment.settle();

    let reason = "the GPU's quota cannot hold the rank's graph pool";
    deployment.engines.report(
        SPAWNED,
        process::Report {
            kind: Some(process::report::Kind::Fault(process::Fault {
                kind: process::FaultKind::Start.into(),
                reason: reason.to_owned(),
                device: None,
            })),
        },
    );
    deployment.run();

    let status = deployment.status();
    assert_eq!(status["phase"], "abandoned");
    assert_eq!(status["failure"]["kind"], "prepare_failed");
    assert_eq!(status["failure"]["reason"], reason);
    assert_eq!(
        names(&deployment.engines.received(PREVIOUS)),
        ["grow"],
        "the serving engine is sent nothing but its growth"
    );
}

/// With two serving engines the switch begins only once both prepared, and
/// one that cannot prepare abandons the update for both.
#[test]
fn every_engine_acknowledges_before_the_phase_moves() {
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.generation(1, 2, LONG);
    deployment
        .updater
        .apply(update)
        .expect("no update is in flight");
    deployment.settle();
    // Only the first engine prepares.
    let prepared = deployment
        .engines
        .engine(PREVIOUS)
        .command(process::Command {
            kind: Some(command::Kind::Prepare(process::Prepare::default())),
        });
    deployment.engines.report(PREVIOUS, prepared[0].clone());
    deployment.updater.advance();
    assert_eq!(deployment.updater.in_flight(), Some((1, Phase::Preparing)));

    deployment.run();
    assert_eq!(deployment.updater.in_flight(), Some((1, Phase::Trial)));
    assert_eq!(
        names(&deployment.engines.received(SECOND)),
        ["prepare", "switch"]
    );

    // A second deployment whose second engine refuses.
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.generation(1, 2, LONG);
    deployment
        .engines
        .engine(SECOND)
        .refuse_prepare("no module");
    deployment.apply(update);
    assert_eq!(deployment.status()["phase"], "abandoned");
    // The engine that prepared is told to discard what it prepared.
    assert_eq!(
        names(&deployment.engines.received(PREVIOUS)),
        ["prepare", "rollback"]
    );
    assert_eq!(deployment.engines.engine(PREVIOUS).generation(), 1);
}

/// An update's status states how many times its engines opened a model to prepare its
/// generation, summed over the engines, and a later update counts its own opens alone.
#[test]
fn an_updates_status_sums_the_model_opens_its_engines_prepared_with() {
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.generation(1, 2, LONG);
    deployment.engines.engine(PREVIOUS).open_models(3);
    deployment.engines.engine(SECOND).open_models(2);
    deployment.apply(update);
    assert_eq!(deployment.status()["phase"], "trial");
    assert_eq!(deployment.status()["opens"], 5);
    assert!(deployment.updater.commit().is_some());
    deployment.run();
    assert_eq!(deployment.status()["opens"], 5);

    deployment.engines.engine(PREVIOUS).open_models(0);
    let update = deployment.generation(2, 1, LONG);
    deployment.apply(update);
    assert_eq!(deployment.status()["phase"], "trial");
    assert_eq!(deployment.status()["opens"], 0);
}

/// A fault on trial rolls the update back: the engine that went back by
/// itself is not commanded again, the record returns to the previous modules
/// and the target is unavailable with the first failure.
#[test]
fn a_fault_on_trial_rolls_a_generation_update_back() {
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.generation(1, 1, LONG);
    deployment.apply(update);
    deployment.entered();

    let rolled = deployment
        .engines
        .engine(PREVIOUS)
        .rolled_back("non-finite logits for request 7");
    deployment.engines.report(PREVIOUS, rolled);
    deployment.run();

    assert_eq!(deployment.entered(), ["switching", "rolled_back"]);
    assert_eq!(
        names(&deployment.engines.received(PREVIOUS)),
        ["prepare", "switch"],
        "the engine rolled back by itself"
    );
    let record = deployment.record(SERVING);
    assert_eq!(record.status, EpochState::Serving);
    assert_eq!(record.config, deployment.serving.engine);
    assert_eq!(record.previous, None);
    let mark = deployment
        .updater
        .unavailable(&deployment.target)
        .expect("a rollback marks the target");
    assert_eq!(mark.reason, "non-finite logits for request 7");
}

/// A stalled job an engine reports on trial rolls every engine back.
#[test]
fn a_stalled_job_on_trial_rolls_every_engine_back() {
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.generation(1, 2, LONG);
    deployment.apply(update);

    deployment.engines.report(
        SECOND,
        process::Report {
            kind: Some(process::report::Kind::Stalled(process::Stalled {
                generation: 2,
                batch: "batch-3".to_owned(),
                job: "replay".to_owned(),
                elapsed_ms: 900,
            })),
        },
    );
    deployment.run();
    assert_eq!(deployment.status()["phase"], "rolled_back");
    assert_eq!(deployment.status()["failure"]["kind"], "stalled");
    for generation in [PREVIOUS, SECOND] {
        assert_eq!(
            names(&deployment.engines.received(generation)),
            ["prepare", "switch", "rollback"]
        );
        assert_eq!(deployment.engines.engine(generation).generation(), 1);
    }
}

/// A rollback by decision returns to the kept generation and records the
/// reason; applying the target again is refused until forced.
#[test]
fn a_rollback_by_decision_returns_to_the_kept_generation() {
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.generation(1, 1, LONG);
    deployment.apply(update);

    let report = deployment
        .updater
        .rollback(decision("the responses got worse"))
        .expect("an update is on trial");
    assert_eq!(report.phase, Phase::Switching);
    assert!(report.rollback);
    deployment.run();

    assert_eq!(deployment.status()["phase"], "rolled_back");
    assert_eq!(
        deployment.engines.received(PREVIOUS).last(),
        Some(&command::Kind::Rollback(process::Rollback {
            reason: "the responses got worse".to_owned(),
            update: 1,
        }))
    );
    assert_eq!(deployment.engines.engine(PREVIOUS).generation(), 1);
    assert_eq!(
        deployment
            .updater
            .unavailable(&deployment.target)
            .map(|mark| mark.reason),
        Some("the responses got worse".to_owned())
    );
    // Another target is not marked.
    assert_eq!(deployment.updater.unavailable(&deployment.serving), None);
}

/// A trial that reached its end with nothing rolling it back commits; one that has not reached
/// it decides nothing.
#[test]
fn a_trial_commits_at_its_end() {
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.generation(1, 1, Duration::ZERO);
    deployment.apply(update);
    assert_eq!(deployment.status()["phase"], "trial");

    deployment.updater.conclude(1);
    deployment.run();
    assert_eq!(deployment.status()["phase"], "committed");

    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.generation(2, 1, LONG);
    deployment.apply(update);
    deployment.updater.conclude(2);
    assert_eq!(deployment.updater.in_flight(), Some((2, Phase::Trial)));
    assert!(deployment.updater.ends(2).is_some());
}

/// One update is in flight at a time, and a commit asked before the trial is
/// applied when the trial begins.
#[test]
fn one_update_is_in_flight_and_an_early_commit_is_kept() {
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.generation(1, 1, LONG);
    deployment
        .updater
        .apply(update)
        .expect("no update is in flight");
    deployment.settle();
    let second = deployment.generation(2, 1, LONG);
    assert!(matches!(
        deployment.updater.apply(second),
        Err(crate::leader::UpdateError::InProgress)
    ));

    assert!(deployment.updater.commit().is_some(), "kept for the trial");
    deployment.run();
    assert_eq!(
        deployment.entered(),
        ["preparing", "switching", "trial", "committed"]
    );
    // The slot is free again, and the update's follower still reads how
    // it ended once another is in flight.
    assert_eq!(deployment.updater.phase_of(1), Some(Phase::Committed));
    let third = deployment.generation(3, 1, LONG);
    assert!(deployment.updater.apply(third).is_ok());
    assert_eq!(deployment.updater.phase_of(1), Some(Phase::Committed));
    assert_eq!(deployment.updater.phase_of(3), Some(Phase::Preparing));
    assert_eq!(deployment.updater.phase_of(2), None, "it never ran");
}

/// A serving engine that exits during the trial ends it: the record returns
/// to the kept modules, which a relaunch or a standby runs.
#[test]
fn an_engine_lost_on_trial_rolls_the_record_back() {
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.generation(1, 1, LONG);
    deployment.apply(update);

    deployment.engines.exit(HOST, PREVIOUS, "signal: 11");
    deployment.run();
    assert_eq!(deployment.status()["phase"], "rolled_back");
    assert_eq!(deployment.status()["failure"]["kind"], "process_exit");
    assert_eq!(deployment.record(SERVING).config, deployment.serving.engine);
}

// --- the epoch form -----------------------------------------------------------------------------

/// An epoch update to model files that process requests otherwise drains the serving engine
/// completely: its `Drain` states `complete`, so every request it holds runs there to its end and
/// none migrates to the target, whatever `update_config.drain_s` states.
#[test]
fn a_switch_to_files_that_process_requests_otherwise_drains_completely() {
    let mut deployment = Deployment::new(Refusals::default());
    let mut switch = deployment.switch(vec![(target_launch(HOST, 0, SPAWNED), Vec::new())]);
    switch.complete = true;
    let nodes = vec![Node::new(
        HOST.to_owned(),
        0,
        PREVIOUS,
        PREVIOUS,
        scopes(0..1),
        deployment.layout(),
        SERVING,
    )];
    let update = deployment.epoch_over(1, nodes, switch, LONG);
    deployment
        .updater
        .apply(update)
        .expect("no update is in flight");
    deployment.settle();
    deployment.engines.start_spawned(BUILD);
    deployment.run();
    assert_eq!(*deployment.epochs.served().borrow(), TARGET);
    assert_eq!(
        deployment.engines.received(PREVIOUS),
        [command::Kind::Drain(process::Drain {
            epoch: SERVING,
            deadline_ms: 5_000,
            shrink: false,
            complete: true,
            lend: false,
        })]
    );
}

/// An epoch update starts the target from a launch file that states the
/// epoch's module set and the engine it succeeds, and switches once it
/// parked: the target is promoted first, and new requests go to it from its
/// `Serving`; then the serving engine drains beside it, with the deadline
/// `update_config.drain_s` states. The trial stops the previous epoch once it
/// drained and keeps its weights, and a commit retires its storage.
#[test]
fn an_epoch_update_promotes_the_target_and_then_drains_the_serving_engine() {
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.epoch(1, PreviousEpoch::Weights, LONG);
    deployment
        .updater
        .apply(update)
        .expect("no update is in flight");
    deployment.settle();
    assert_eq!(deployment.status()["change"], "epoch");

    // Preparing: one spawn, whose launch states the target's configuration, and the claim.
    let spawns = deployment.engines.spawns();
    assert_eq!(spawns.len(), 1);
    assert_eq!(
        (spawns[0].host.as_str(), spawns[0].generation),
        (HOST, SPAWNED)
    );
    let launch: proto::config::EngineArgs =
        serde_json::from_slice(&spawns[0].launch).expect("a launch file");
    assert_eq!((launch.engine, launch.epoch), (SPAWNED, TARGET));
    assert!(launch.parked());
    assert_eq!(deployment.engines.claims()[0].epoch, TARGET);

    // The target is slow to acknowledge its promotion: until it serves,
    // requests stay with the serving epoch, which is not drained.
    deployment.engines.start_spawned(BUILD);
    deployment.engines.engine(SPAWNED).withhold();
    deployment.run();
    assert_eq!(deployment.updater.in_flight(), Some((1, Phase::Switching)));
    assert_eq!(names(&deployment.engines.received(SPAWNED)), ["promote"]);
    assert!(deployment.engines.received(PREVIOUS).is_empty());
    assert_eq!(*deployment.epochs.served().borrow(), 0);

    // Its `Serving` routes new requests to it, and the serving engine
    // drains: both epochs step until it drained.
    deployment.release(SPAWNED);
    assert_eq!(*deployment.epochs.served().borrow(), TARGET);
    assert_eq!(
        deployment.engines.received(SPAWNED),
        [command::Kind::Promote(process::Promote {
            recompute: false,
            grow: false,
        })]
    );
    assert_eq!(
        deployment.engines.received(PREVIOUS),
        [command::Kind::Drain(process::Drain {
            epoch: SERVING,
            deadline_ms: 5_000,
            shrink: false,
            complete: false,
            lend: false,
        })]
    );

    // Trial: the drained previous epoch is stopped, and keeps its weights.
    assert_eq!(deployment.entered(), ["preparing", "switching", "trial"]);
    assert_eq!(deployment.record(TARGET).status, EpochState::Trial);
    assert_eq!(deployment.record(TARGET).generation, Some(1));
    assert_eq!(deployment.record(TARGET).config.executable, BUILD);
    assert_eq!(deployment.engines.stops(), vec![Some(PREVIOUS)]);
    let status = deployment.status();
    assert_eq!(status["phase"], "trial");
    assert_eq!(status["previous_epoch_kept"], "weights");
    assert!(status["switch_ms"].is_number());

    assert!(deployment.updater.commit().is_some());
    deployment.run();
    assert_eq!(deployment.entered(), ["committed"]);
    assert_eq!(deployment.record(TARGET).status, EpochState::Serving);
    assert_eq!(deployment.stopped(), vec![Some(PREVIOUS)]);
    let retiring = deployment
        .engines
        .claims()
        .pop()
        .expect("the commit's claim");
    assert_eq!((retiring.epoch, retiring.retire), (TARGET, vec![SERVING]));
    assert_eq!(
        deployment.epochs.serving().map(|(epoch, _)| epoch.number()),
        Some(TARGET)
    );
}

/// The drain states the deadline `update_config.drain_s` sets, and when the
/// target's layout differs the serving engines give their device memory
/// back as they drain while the targets grow into it. The option's default
/// is five seconds.
#[test]
fn the_drain_states_its_deadline_and_shrinks_across_layouts() {
    assert_eq!(UpdateConfig::default().drain_s, 5.0);

    let mut deployment = Deployment::new(Refusals::default());
    let mut switch = deployment.switch(vec![(target_launch(HOST, 0, SPAWNED), Vec::new())]);
    switch.drain = Duration::from_millis(2_500);
    deployment.across_layouts(&mut switch);
    let nodes = deployment.nodes(1);
    let update = deployment.epoch_over(1, nodes, switch, LONG);
    deployment.apply(update);

    assert_eq!(
        deployment.engines.received(PREVIOUS),
        [command::Kind::Drain(process::Drain {
            epoch: SERVING,
            deadline_ms: 2_500,
            shrink: true,
            complete: false,
            lend: true,
        })]
    );
    assert_eq!(
        deployment.engines.received(SPAWNED),
        [command::Kind::Promote(process::Promote {
            recompute: false,
            grow: true,
        })]
    );
    let status = deployment.status();
    assert_eq!(
        (status["drain_s"].as_f64(), status["shrink"].as_bool()),
        (Some(2.5), Some(true))
    );
}

/// A drain lends the requests it still runs at its deadline only to a target that holds its
/// pages in regions of its own and keeps the state of the requests in flight: across layouts it
/// lends unless the update recomputes them, and to a target of the serving engine's regions it
/// never lends (its requests continue from the blocks they published).
#[test]
fn a_drain_lends_only_to_a_target_of_other_regions_that_keeps_the_state() {
    for (across, recompute, lend) in [
        (true, false, true),
        (true, true, false),
        (false, false, false),
    ] {
        let case = format!("across layouts: {across}, recompute: {recompute}");
        let mut deployment = Deployment::new(Refusals::default());
        let mut switch = deployment.switch(vec![(target_launch(HOST, 0, SPAWNED), Vec::new())]);
        switch.recompute = recompute;
        if across {
            deployment.across_layouts(&mut switch);
        }
        let nodes = deployment.nodes(1);
        let update = deployment.epoch_over(1, nodes, switch, LONG);
        deployment.apply(update);

        assert_eq!(
            deployment.engines.received(PREVIOUS),
            [command::Kind::Drain(process::Drain {
                epoch: SERVING,
                deadline_ms: 5_000,
                shrink: across,
                complete: false,
                lend,
            })],
            "{case}"
        );
    }
}

/// A release of `bytes` on device 0 of `host`, as a draining engine reports it.
fn shrunk(host: &str) -> process::Report {
    process::Report {
        kind: Some(process::report::Kind::Shrunk(process::Shrunk {
            devices: vec![0],
            bytes: 1 << 30,
            host: host.to_owned(),
        })),
    }
}

/// A serving engine that gives its device memory back as it drains across layouts reports
/// each release, and the target engines on its host are sent `Grow` for it; without `shrink`
/// nothing is relayed.
#[test]
fn a_release_of_a_draining_engine_grows_the_targets_on_its_host() {
    for shrink in [true, false] {
        let mut deployment = Deployment::new(Refusals::default());
        let mut switch = deployment.switch(vec![(target_launch(HOST, 0, SPAWNED), Vec::new())]);
        if shrink {
            deployment.across_layouts(&mut switch);
        }
        let nodes = deployment.nodes(1);
        let update = deployment.epoch_over(1, nodes, switch, LONG);
        deployment.apply(update);

        deployment.engines.report(PREVIOUS, shrunk(HOST));
        deployment.run();
        let expected: &[&str] = if shrink {
            &["promote", "grow"]
        } else {
            &["promote"]
        };
        assert_eq!(names(&deployment.engines.received(SPAWNED)), expected);
    }
}

/// A release names the host whose quotas it freed memory in, and the daemon sends `Grow` to the
/// scheduler node of each target world with an engine on that host, once: that node grows on
/// every rank it holds, its peers' on other hosts included, so a peer is never sent `Grow`, and
/// a release on a host where no target has an engine grows nothing.
#[test]
fn a_release_grows_the_scheduler_node_of_each_target_world_with_an_engine_on_its_host() {
    let mut deployment = Deployment::new(Refusals::default());
    let world = proto::config::World {
        scheduler: SPAWNED,
        channel: "host-0:7000".to_owned(),
        store: "host-0:7001".to_owned(),
        peers: 1,
        inherited: None,
    };
    let mut head = target_launch(HOST, 0, SPAWNED);
    head.world = Some(world.clone());
    let mut peer = target_launch(OTHER, 2, SPAWNED_PEER);
    peer.world = Some(world);
    let mut switch = deployment.switch(vec![(head, vec![1, 2]), (peer, Vec::new())]);
    deployment.across_layouts(&mut switch);
    let nodes = deployment.nodes(1);
    let update = deployment.epoch_over(1, nodes, switch, LONG);
    deployment.apply(update);

    for host in [OTHER, HOST, "host-9"] {
        deployment.engines.report(PREVIOUS, shrunk(host));
        deployment.run();
    }
    assert_eq!(
        names(&deployment.engines.received(SPAWNED)),
        ["promote", "grow", "grow"]
    );
    assert_eq!(
        names(&deployment.engines.received(SPAWNED_PEER)),
        ["promote"]
    );
}

/// Where `timeline` first holds what `seen` matches.
fn seen_at(timeline: &[Seen], seen: impl Fn(&Seen) -> bool) -> usize {
    timeline
        .iter()
        .position(seen)
        .unwrap_or_else(|| panic!("the leader never did it: {timeline:#?}"))
}

/// Whether `seen` is a `Grow` sent to the engine of launch generation `launch`.
fn grow_to(launch: u64) -> impl Fn(&Seen) -> bool {
    move |seen| matches!(seen, Seen::Command(engine, kind) if *engine == launch && matches!(**kind, command::Kind::Grow(_)))
}

/// Whether `seen` is a claim on `host` that retires epoch `retired`.
fn retiring(host: &'static str, retired: u64) -> impl Fn(&Seen) -> bool {
    move |seen| match seen {
        Seen::Request(kind) => matches!(
            kind.as_ref(),
            process::request::Kind::Claim(claim) if claim.host == host && claim.retire == [retired]
        ),
        Seen::Command(..) => false,
    }
}

/// Whether `seen` is the stop of the engine of launch generation `launch`.
fn stopping(launch: u64) -> impl Fn(&Seen) -> bool {
    move |seen| match seen {
        Seen::Request(kind) => matches!(
            kind.as_ref(),
            process::request::Kind::Stop(stop) if stop.generation == Some(launch)
        ),
        Seen::Command(..) => false,
    }
}

/// A commit releases the previous epoch's storage, and the target is then sent `Grow` to grow
/// into what that freed: after the stop that reaped the previous epoch's engine and the claim
/// that retired its storage on its host, whatever the trial kept of it and whether or not the
/// layouts differ, since its weights, graph pools and process storage leave the quota either
/// way. Nothing grows the target before the commit but what the drain gives back.
#[test]
fn a_commit_grows_the_target_into_what_the_previous_epochs_release_freed() {
    for keeps in [PreviousEpoch::Weights, PreviousEpoch::Host] {
        for across in [true, false] {
            let mut deployment = Deployment::new(Refusals::default());
            let mut switch = deployment.switch(vec![(target_launch(HOST, 0, SPAWNED), Vec::new())]);
            switch.keeps = keeps;
            if across {
                deployment.across_layouts(&mut switch);
            }
            let nodes = deployment.nodes(1);
            let update = deployment.epoch_over(1, nodes, switch, LONG);
            deployment.apply(update);
            assert_eq!(deployment.status()["phase"], "trial");
            assert_eq!(names(&deployment.engines.received(SPAWNED)), ["promote"]);

            assert!(deployment.updater.commit().is_some());
            deployment.run();
            assert_eq!(
                names(&deployment.engines.received(SPAWNED)),
                ["promote", "grow"],
                "{keeps:?}, across layouts: {across}"
            );
            let timeline = deployment.engines.timeline();
            let grown = seen_at(&timeline, grow_to(SPAWNED));
            assert!(seen_at(&timeline, stopping(PREVIOUS)) < grown);
            assert!(seen_at(&timeline, retiring(HOST, SERVING)) < grown);
        }
    }
}

/// A commit's release on several hosts grows each target world once, through its scheduler
/// node, which grows on every rank it holds, its peer's on the other host included: the `Grow`
/// follows the claims that retired the previous epoch on both hosts, and the peer is sent none.
#[test]
fn a_commit_grows_each_target_world_once_through_its_scheduler_node() {
    let mut deployment = Deployment::new(Refusals::default());
    deployment.engines.serve(SECOND);
    let nodes = vec![
        Node::new(
            HOST.to_owned(),
            0,
            PREVIOUS,
            PREVIOUS,
            scopes(0..2),
            deployment.layout(),
            SERVING,
        ),
        Node::new(
            OTHER.to_owned(),
            2,
            SECOND,
            PREVIOUS,
            scopes(2..4),
            deployment.layout(),
            SERVING,
        ),
    ];
    let world = proto::config::World {
        scheduler: SPAWNED,
        channel: "host-0:7000".to_owned(),
        store: "host-0:7001".to_owned(),
        peers: 1,
        inherited: None,
    };
    let mut head = target_launch(HOST, 0, SPAWNED);
    head.world = Some(world.clone());
    let mut peer = target_launch(OTHER, 2, SPAWNED_PEER);
    peer.world = Some(world);
    let mut switch = deployment.switch(vec![(head, vec![1, 2]), (peer, Vec::new())]);
    deployment.across_layouts(&mut switch);
    let update = deployment.epoch_over(1, nodes, switch, LONG);
    deployment.apply(update);
    assert_eq!(deployment.status()["phase"], "trial");

    assert!(deployment.updater.commit().is_some());
    deployment.run();
    assert_eq!(
        names(&deployment.engines.received(SPAWNED)),
        ["promote", "grow"]
    );
    assert_eq!(
        names(&deployment.engines.received(SPAWNED_PEER)),
        ["promote"]
    );
    let timeline = deployment.engines.timeline();
    let grown = seen_at(&timeline, grow_to(SPAWNED));
    for host in [HOST, OTHER] {
        assert!(
            seen_at(&timeline, retiring(host, SERVING)) < grown,
            "{host}"
        );
    }
}

/// A rollback ends by stopping the target and retiring its storage, and the previous epoch,
/// which serves again, is then sent `Grow` to grow into what that freed: one the rollback reached
/// before the trial stopped it at its own launch generation, and one its owner started again at
/// the launch generation it serves at.
#[test]
fn a_rollback_grows_the_previous_epoch_into_what_the_targets_release_freed() {
    const RELAUNCHED: u64 = 12;

    // The rollback is asked while the previous epoch drains, so the switch ends into it and the
    // previous epoch, never stopped, is promoted again.
    let mut deployment = Deployment::new(Refusals::default());
    deployment.engines.engine(PREVIOUS).withhold();
    let update = deployment.epoch(1, PreviousEpoch::Weights, LONG);
    deployment.apply(update);
    assert_eq!(deployment.updater.in_flight(), Some((1, Phase::Switching)));
    deployment
        .updater
        .rollback(decision("the target responds worse"))
        .expect("an update is in flight");
    deployment.release(PREVIOUS);
    assert_eq!(deployment.status()["phase"], "rolled_back");
    assert_eq!(
        names(&deployment.engines.received(PREVIOUS)),
        ["drain", "promote", "grow"]
    );
    let timeline = deployment.engines.timeline();
    let grown = seen_at(&timeline, grow_to(PREVIOUS));
    assert!(seen_at(&timeline, stopping(SPAWNED)) < grown);
    assert!(seen_at(&timeline, retiring(HOST, TARGET)) < grown);

    // The trial stopped the previous epoch, and its owner starts it again for the rollback.
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.epoch(1, PreviousEpoch::Weights, LONG);
    deployment.apply(update);
    deployment
        .updater
        .rollback(decision("the target responds worse"))
        .expect("an update is on trial");
    deployment.run();
    deployment.relaunch(PREVIOUS, Ok(RELAUNCHED));
    deployment.run();
    assert_eq!(deployment.status()["phase"], "rolled_back");
    assert_eq!(names(&deployment.engines.received(RELAUNCHED)), ["grow"]);
    let timeline = deployment.engines.timeline();
    assert!(seen_at(&timeline, retiring(HOST, TARGET)) < seen_at(&timeline, grow_to(RELAUNCHED)));
}

/// A rollback whose target left before the previous epoch's owner started it again ends at that
/// start, and the engine started is sent `Grow` at its new launch generation at once, before the
/// owner's notice of its start reached the updater: what the target's release freed is its.
#[test]
fn a_relaunch_that_ends_the_rollback_grows_the_engine_it_started() {
    const RELAUNCHED: u64 = 12;

    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.epoch(1, PreviousEpoch::Weights, LONG);
    deployment.apply(update);
    // The trial stopped the previous epoch's engine; then the target is lost, which rolls the
    // update back.
    deployment.engines.exit(HOST, PREVIOUS, "exit status: 0");
    deployment.run();
    deployment.engines.exit(HOST, SPAWNED, "signal: 9");
    deployment.run();
    assert_eq!(deployment.updater.in_flight(), Some((1, Phase::Switching)));

    deployment.relaunch(PREVIOUS, Ok(RELAUNCHED));
    // The target was proven ended as it exited: the rollback ends once its storage is retired.
    deployment.settle();
    assert_eq!(deployment.status()["phase"], "rolled_back");
    deployment.run();
    assert_eq!(names(&deployment.engines.received(RELAUNCHED)), ["grow"]);
}

/// An epoch an abandoned update dropped, whose storage a node could not retire when the update
/// ended, keeps it until the next epoch update's first claim retires it; that release grows the
/// serving engine, which serves on while the next target prepares beside it.
#[test]
fn the_next_update_grows_the_serving_epoch_into_what_a_dropped_epochs_release_freed() {
    const NEXT: u64 = 3;
    const NEXT_SPAWNED: u64 = 11;

    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.epoch(1, PreviousEpoch::Weights, LONG);
    deployment
        .updater
        .apply(update)
        .expect("no update is in flight");
    deployment.settle();
    // The node cannot retire the abandoned target's storage, which the next update's first claim
    // then retires.
    deployment.engines.refuse(Refusals {
        claim: Some("the Storage Server is restarting".to_owned()),
        ..Refusals::default()
    });
    deployment.engines.exit(HOST, SPAWNED, "signal: 9");
    deployment.settle();
    assert_eq!(deployment.status()["phase"], "abandoned");
    assert!(deployment.engines.received(PREVIOUS).is_empty());
    deployment.engines.refuse(Refusals::default());

    let mut launch = target_launch(HOST, 0, NEXT_SPAWNED);
    launch.epoch = NEXT;
    let mut switch = deployment.switch(vec![(launch, Vec::new())]);
    switch.epoch = NEXT;
    let nodes = deployment.nodes(1);
    let update = deployment.epoch_over(2, nodes, switch, LONG);
    deployment
        .updater
        .apply(update)
        .expect("no update is in flight");
    deployment.settle();
    assert_eq!(deployment.updater.in_flight(), Some((2, Phase::Preparing)));
    let timeline = deployment.engines.timeline();
    assert!(seen_at(&timeline, retiring(HOST, TARGET)) < seen_at(&timeline, grow_to(PREVIOUS)));
    deployment.run();
    assert_eq!(names(&deployment.engines.received(PREVIOUS))[0], "grow");
}

#[test]
fn a_generation_fault_and_exit_during_trial_settles_rollback_without_wedging() {
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.generation(1, 1, LONG);
    deployment.updater.apply(update).unwrap();
    // `deployment.run()` drives Prepare -> Switch -> Trial automatically.
    deployment.run();
    assert_eq!(deployment.status()["phase"], "trial");

    // Engine crashes with a fatal CUDA fault during Trial and then exits.
    deployment.engines.report(
        PREVIOUS,
        proto::process::Report {
            kind: Some(proto::process::report::Kind::Fault(proto::process::Fault {
                kind: proto::process::FaultKind::Device as i32,
                reason: "CUDA_ERROR_ILLEGAL_INSTRUCTION".to_owned(),
                device: Some(0),
            })),
        },
    );
    deployment.updater.advance();
    // Engine process exit settles rollback cleanly instead of wedging in Stage::Switching.
    deployment
        .engines
        .exit(HOST, PREVIOUS, "signal: 15 (SIGTERM)");
    deployment.updater.advance();

    assert_eq!(deployment.updater.in_flight(), None);
    let phase = deployment.status()["phase"].as_str().unwrap().to_owned();
    assert!(
        phase == "rolled_back" || phase == "abandoned" || phase == "failed",
        "unexpected phase after trial crash + exit: {phase}"
    );
}

mod epoch;

/// The launch generation the leader starts a recovered replica's engine at.
const RECOVERED: u64 = 12;

/// A recovery records its epoch, has the leader start each closed replica's engine, adopts
/// the engine that started as serving the epoch in the process table, and has its host publish
/// the epoch: the epoch table is written from the updater's outputs alone. The replica whose
/// engine did not start serves nothing, which is the recovery's failure.
#[test]
fn a_recovery_records_and_publishes_its_epoch_from_the_updaters_outputs() {
    let mut deployment = Deployment::new(Refusals::default());
    let record = EpochRecord {
        config: deployment.target.engine.clone(),
        previous: None,
        status: EpochState::Preparing,
        generation: None,
    };
    let update = Update::recovery(
        4,
        deployment.target.clone(),
        SERVING,
        "engine".to_owned(),
        Recovery {
            epoch: TARGET,
            record,
            replicas: vec![(0, HOST.to_owned()), (1, OTHER.to_owned())],
            hosts: vec![HOST.to_owned()],
        },
    );
    deployment.apply(update);
    assert_eq!(deployment.record(TARGET).status, EpochState::Preparing);
    assert!(deployment.engines.publications().is_empty());

    let restarts = deployment.updater.restarts();
    assert_eq!(
        restarts
            .iter()
            .map(|restart| (restart.replica(), restart.host().to_owned()))
            .collect::<Vec<_>>(),
        [(0, HOST.to_owned()), (1, OTHER.to_owned())]
    );
    let mut restarts = restarts.into_iter();
    let (first, second) = (restarts.next().unwrap(), restarts.next().unwrap());
    deployment.engines.start_controlled(HOST, RECOVERED, BUILD);
    deployment.updater.restarted(first, RECOVERED, Some(3));
    deployment
        .updater
        .done(|now_ns| second.failed("no device is free".to_owned(), now_ns));
    deployment.run();

    assert_eq!(deployment.record(TARGET).status, EpochState::Serving);
    let row = deployment
        .epochs
        .processes()
        .into_iter()
        .find(|row| row.generation == RECOVERED)
        .expect("the started engine has a row");
    assert_eq!(row.epoch, Some(TARGET));
    assert_eq!(row.state, proto::admin::ProcessState::Serving);
    assert!(
        row.interface.is_some(),
        "the row states the engine's interface"
    );
    let published: Vec<(String, Vec<u64>)> = deployment
        .engines
        .publications()
        .into_iter()
        .map(|publish| (publish.host, publish.epochs))
        .collect();
    assert_eq!(published, [(HOST.to_owned(), vec![TARGET])]);

    let status = deployment.status();
    assert_eq!(status["phase"], "committed");
    assert_eq!(status["change"], "recovery");
    assert_eq!(status["failure"]["kind"], "spawn_failed", "{status}");
    assert_eq!(status["unserved"][0], "replica 1: no device is free");
}

/// An engine the daemon's engine control started for epoch 1 (a deployment's first launch, a
/// relaunch) and that was killed, and the relaunch that then failed to start, stay the closed
/// epoch's engines, proven ended, once the process table dropped their rows (the service lists
/// live processes alone): a recovery's retention names them and keeps the epoch's weights,
/// which the recovery's starts may then take their room from.
#[test]
fn a_killed_engine_of_a_closed_epoch_is_retained_by_its_epoch() {
    const KILLED: u64 = 7;
    const FAILED_START: u64 = 8;

    let mut deployment = Deployment::new(Refusals::default());
    deployment
        .engines
        .start_controlled_at(HOST, KILLED, BUILD, Some(SERVING));
    deployment.run();
    deployment.engines.exit(HOST, KILLED, "signal: 9 (SIGKILL)");
    deployment
        .engines
        .start_controlled_at(HOST, FAILED_START, BUILD, Some(SERVING));
    deployment.engines.fail(
        HOST,
        FAILED_START,
        "exit status: 1",
        "preloading CUDA primary context: out of memory",
    );
    deployment.run();
    // The service publishes the node's live processes alone: the ended ones' rows go.
    deployment.epochs.set_processes(
        deployment
            .epochs
            .processes()
            .into_iter()
            .filter(|row| ![KILLED, FAILED_START].contains(&row.generation))
            .collect(),
    );

    let closed = deployment.updater.closed_engines(&[SERVING].into());
    assert_eq!(closed.epochs, [SERVING]);
    assert_eq!(
        closed.engines,
        [
            ("engine".to_owned(), KILLED),
            ("engine".to_owned(), FAILED_START)
        ]
    );
    assert_eq!(closed.ended, [KILLED, FAILED_START]);

    let retained = deployment.updater.retain(
        closed.engines,
        closed.ended,
        closed.epochs,
        vec![HOST.to_owned()],
    );
    deployment.run();
    let retentions = deployment.engines.retentions();
    assert_eq!(retentions.len(), 1);
    assert_eq!(retentions[0].epochs, [SERVING]);
    assert_eq!(
        retained.blocking_recv().expect("the retention ended"),
        Ok(()),
        "the weights of the killed engine's epoch are kept"
    );
}

/// The engines of a closed epoch that one image of the leader saw end stay proven ended in its
/// next image (a daemon's exec, a leader's handover), which takes over the launches the previous
/// one knew: the next image's recovery names the epoch's engines, keeps its weights and so
/// returns the rest of its storage, where an image that knew none of its engines could prove
/// nothing ended and left the epoch's storage held for good.
#[test]
fn a_closed_epoch_s_ended_engines_stay_retainable_in_the_next_image() {
    const KILLED: u64 = 7;
    const FAILED_START: u64 = 8;

    let mut previous = Deployment::new(Refusals::default());
    previous
        .engines
        .start_controlled_at(HOST, KILLED, BUILD, Some(SERVING));
    previous.run();
    previous.engines.exit(HOST, KILLED, "signal: 9 (SIGKILL)");
    previous
        .engines
        .start_controlled_at(HOST, FAILED_START, BUILD, Some(SERVING));
    previous.engines.fail(
        HOST,
        FAILED_START,
        "exit status: 1",
        "the compile environment: hlse-compile toolchain --json ended with exit status: 1",
    );
    previous.run();

    // The next image's updater starts from nothing but what the previous image hands over.
    let mut next = Deployment::new(Refusals::default());
    next.updater
        .adopt_launches(previous.updater.launch_records());

    let closed = next.updater.closed_engines(&[SERVING].into());
    assert_eq!(closed.epochs, [SERVING]);
    assert_eq!(
        closed.engines,
        [
            ("engine".to_owned(), KILLED),
            ("engine".to_owned(), FAILED_START)
        ]
    );
    assert_eq!(closed.ended, [KILLED, FAILED_START]);

    let retained = next.updater.retain(
        closed.engines,
        closed.ended,
        closed.epochs,
        vec![HOST.to_owned()],
    );
    next.run();
    let retentions = next.engines.retentions();
    assert_eq!(retentions.len(), 1);
    assert_eq!(retentions[0].epochs, [SERVING]);
    assert_eq!(
        retained.blocking_recv().expect("the retention ended"),
        Ok(()),
        "the closed epoch's weights are kept in the next image"
    );
}

/// An engine a recovery starts, which no serving epoch stands beside, asks for room as its load
/// finds the quota held: the ask reaches the leader, which makes the room from the closed epochs'
/// storage, and the engine is answered as the leader made it, the recovery going on.
#[test]
fn a_recoverys_start_is_answered_the_room_the_leader_makes_for_it() {
    const GPU: [u8; 16] = [7; 16];

    let mut deployment = Deployment::new(Refusals::default());
    let mut asks = deployment
        .updater
        .room_asks()
        .expect("the asks are read once");
    let record = EpochRecord {
        config: deployment.target.engine.clone(),
        previous: None,
        status: EpochState::Preparing,
        generation: None,
    };
    let update = Update::recovery(
        4,
        deployment.target.clone(),
        SERVING,
        "engine".to_owned(),
        Recovery {
            epoch: TARGET,
            record,
            replicas: vec![(0, HOST.to_owned())],
            hosts: vec![HOST.to_owned()],
        },
    );
    deployment.apply(update);

    // The engine the leader starts loads its weights and lacks room for them.
    deployment.engines.start_controlled(HOST, RECOVERED, BUILD);
    let ask = deployment
        .engines
        .engine(RECOVERED)
        .room_wanted(1, &[(GPU, 30 << 30)]);
    deployment.engines.report(RECOVERED, ask);
    deployment.run();
    let wanted = asks.try_recv().expect("the start's ask reached the leader");
    assert_eq!(
        (
            wanted.update(),
            wanted.host(),
            wanted.launch(),
            wanted.id(),
            wanted.devices()
        ),
        (4, HOST, RECOVERED, 1, [(GPU, 30 << 30)].as_slice())
    );
    assert!(deployment.engines.received(RECOVERED).is_empty());

    deployment.updater.done(|now_ns| wanted.made(now_ns));
    deployment.run();
    assert_eq!(
        deployment.engines.received(RECOVERED),
        [command::Kind::Room(process::Room {
            id: 1,
            refused: String::new(),
        })]
    );
    assert_eq!(deployment.updater.in_flight(), Some((4, Phase::Preparing)));

    let restart = deployment
        .updater
        .restarts()
        .pop()
        .expect("the recovery's start");
    deployment.updater.restarted(restart, RECOVERED, Some(3));
    deployment.run();
    assert_eq!(deployment.record(TARGET).status, EpochState::Serving);
}

/// An engine of a generation update's worlds whose load lacks room it cannot make itself (the
/// main process of a peer host, which holds no session with its host's Storage Server) has its
/// ask passed to the leader while the update prepares: once the serving engines made the room,
/// the engine is answered and the update goes on to its trial; room they cannot make is
/// answered with their reason and abandons the update.
#[test]
fn an_engine_a_generation_update_prepares_is_answered_the_room_the_leader_makes() {
    const GPU: [u8; 16] = [7; 16];
    let refusal = "a release of every KV cache segment of region 0 past the first leaves a device \
                   too little room";

    for made in [true, false] {
        let mut deployment = Deployment::new(Refusals::default());
        let mut asks = deployment
            .updater
            .room_asks()
            .expect("the asks are read once");
        let update = deployment.generation(1, 2, LONG);
        deployment
            .updater
            .apply(update)
            .expect("no update is in flight");
        deployment.settle();

        let ask = deployment
            .engines
            .engine(SECOND)
            .room_wanted(1, &[(GPU, 8 << 30)]);
        deployment.engines.report(SECOND, ask);
        deployment.updater.advance();
        let wanted = asks
            .try_recv()
            .expect("the engine's ask reached the leader");
        assert_eq!(
            (
                wanted.update(),
                wanted.host(),
                wanted.launch(),
                wanted.id(),
                wanted.devices()
            ),
            (1, HOST, SECOND, 1, [(GPU, 8 << 30)].as_slice())
        );
        assert!(asks.try_recv().is_err(), "one ask, passed on once");
        assert_eq!(deployment.updater.in_flight(), Some((1, Phase::Preparing)));

        if made {
            deployment.updater.done(|now_ns| wanted.made(now_ns));
            deployment.run();
            assert!(
                deployment
                    .engines
                    .received(SECOND)
                    .contains(&command::Kind::Room(process::Room {
                        id: 1,
                        refused: String::new(),
                    }))
            );
            assert_eq!(deployment.updater.in_flight(), Some((1, Phase::Trial)));
        } else {
            deployment
                .updater
                .done(|now_ns| wanted.refused(refusal.to_owned(), now_ns));
            deployment.run();
            assert!(
                deployment
                    .engines
                    .received(SECOND)
                    .contains(&command::Kind::Room(process::Room {
                        id: 1,
                        refused: refusal.to_owned(),
                    }))
            );
            let status = deployment.status();
            assert_eq!(status["phase"], "abandoned");
            assert_eq!(status["failure"]["kind"], "prepare_failed");
            let reason = status["failure"]["reason"]
                .as_str()
                .expect("the failure states a reason");
            assert!(
                reason.contains(HOST) && reason.ends_with(refusal),
                "{reason}"
            );
        }
    }
}

/// A generation update's report names the replicas it left serving nothing and the storage it
/// left held, as an epoch update's does.
#[test]
fn a_generation_updates_report_names_the_replicas_it_left_unserved() {
    let snapshot = hlse_core::updater::UpdateSnapshot {
        number: 1,
        digest: "next".to_owned(),
        serving_epoch: SERVING,
        target_epoch: SERVING,
        stage: hlse_core::updater::Stage::RolledBack,
        is_epoch: false,
        back: true,
        failure: None,
        commit_asked: false,
        rollback_asked: false,
        switch_began_ns: Some(1),
        switched_in_ns: None,
        trial_began_ns: None,
        trial_ns: 0,
        uncompared: Vec::new(),
        claim_failed: None,
        generation: Some(2),
        serving_count: 2,
        target_launch_count: 0,
        shrink: false,
        kept: None,
        host_refused: Vec::new(),
        moved_bytes: 0,
        drain_ms: 0,
        build: None,
        unserved: vec![(SECOND, "its rollback did not reach it".to_owned())],
        storage_kept: vec!["epoch 1: no reply".to_owned()],
        publish_failed: Vec::new(),
        program: false,
        recovery: false,
    };
    let report = crate::updates::update::snapshot_to_report(&snapshot, 2, None);
    assert!(report.epoch_form.is_none());
    assert_eq!(
        report.unserved,
        [format!(
            "launch generation {SECOND}: its rollback did not reach it"
        )]
    );
    assert_eq!(report.storage_kept, ["epoch 1: no reply"]);
}
