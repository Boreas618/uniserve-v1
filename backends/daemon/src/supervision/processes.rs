//! The deployment's engine processes as the leader's daemon commands them.
//!
//! [`Processes`] owns the deployment's engines for the daemon's life: it starts
//! and stops them through the leader service, commands the engine of one launch
//! generation, and turns what the engines report into the update's [`Event`]s.
//! It is also the writer of the node's process table: every launch is one
//! row, from `Starting` at its spawn to `Parked`, `Serving`, `Stopped` or
//! `Failed`, and each state a row enters is a `process` event of the
//! deployment's observation store.
//!
//! A launch generation is the identity of one process: the daemon launches an
//! engine under it, the engine states it in the hello of its process link,
//! and the leader's service files that link under it, so a command for a
//! launch generation reaches its engine and a report names the launch it
//! comes from. The generation of modules travels inside each
//! [`process::Command`].

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender};
use std::time::Duration;

use hlse_core::updater as core;
use proto::admin::{ManagedProcess, ProcessState};
use proto::process::{self, Command, Report, Request, Spawn};
use serde::{Deserialize, Serialize};

use crate::epoch::Epochs;
use crate::observation::record::Recorder;
use crate::supervision::{EngineHello, ProcessCommands, Start, Termination, ToService};

/// Converts a core updater process scope into the wire process scope.
pub(crate) fn scope_from_core(scope: &core::WorkerId) -> process::Scope {
    process::Scope {
        group: scope.group.clone(),
        rank: scope.rank,
    }
}

/// Converts a wire process scope into the core updater process scope (the single conversion site
/// from `proto::process::Scope` to `hlse_core::updater::WorkerId` across the daemon).
pub(crate) fn scope_to_core(scope: &process::Scope) -> core::WorkerId {
    core::WorkerId {
        group: scope.group.clone(),
        rank: scope.rank,
    }
}

/// The update's ends of the leader service: requests down, and what the
/// service sees up.
pub(crate) struct ProcessLink {
    /// Requests to the deployment's daemons, each with where its reply goes.
    pub(crate) requests: ToService<(Request, Sender<process::Reply>)>,
    /// Every engine whose process link greeted the leader, by its launch generation, with the
    /// build its hello states and the version of the engine interface it agreed on.
    pub(crate) greetings: Receiver<EngineHello>,
    /// The evidence of the end of every supervised process that exited.
    pub(crate) exits: Receiver<Termination>,
    /// Every engine the service started for another asker than the updater.
    pub(crate) started: Receiver<Start>,
    /// Commands to a connected peer and the reports it sends.
    pub(crate) commands: ProcessCommands,
}

/// What the deployment's engines tell an update.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Event {
    /// The engine of launch generation `generation` on `host` connected,
    /// saying what build it runs.
    Hello {
        host: String,
        generation: u64,
        build: String,
    },
    /// The engine of launch generation `generation` on `host` reported.
    Report {
        host: String,
        generation: u64,
        report: Report,
    },
    /// An engine exited: its node, launch generation and exit status as its supervisor reaped
    /// it, and the reason it stated of its end (empty when it stated none). Only the
    /// supervisor's evidence makes one.
    Exit(Termination),
}

/// Why a spawn started no engine as far as the leader knows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Unstarted {
    /// The node refused the spawn and started nothing, for the reason stated.
    Refused(String),
    /// Whether the node started the engine is unknown, for the reason stated.
    Lost(String),
}

/// One engine process the daemon commands.
///
/// Serializes across daemon exec and leader switchover so evidence that a closed epoch's engines
/// ended outlives the image that saw them end; runtime-only fields (`pid`, `interface`) are
/// skipped on the wire and repopulated when live engines re-adopt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Launch {
    pub(crate) generation: u64,
    /// The node it runs on.
    pub(crate) host: String,
    /// The worker group and rank it is one process of.
    pub(crate) group: String,
    pub(crate) rank: u64,
    /// The epoch it serves: the one its launch states for an engine the daemon's engine control
    /// started, or the one its drain or its recovery named.
    pub(crate) epoch: Option<u64>,
    /// Its process id, once the node started it.
    #[serde(skip)]
    pid: Option<u32>,
    /// The version of the engine interface its links agreed on, once its process link greeted
    /// the leader.
    #[serde(skip)]
    interface: Option<u32>,
    /// Whether its node reaped it: its end is proven. The record stays once the process table
    /// drops the ended process's row.
    pub(crate) ended: bool,
}

/// The engines of closed epochs a retention names ([`Processes::closed_engines`]).
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ClosedEngines {
    /// Every engine of a closed epoch, by group and launch generation.
    pub(crate) engines: Vec<(String, u64)>,
    /// The launch generations among them whose node reaped them.
    pub(crate) ended: Vec<u64>,
    /// The closed epochs an engine of which is known here: the epochs a retention keeps once
    /// every engine of theirs is proven ended.
    pub(crate) epochs: Vec<u64>,
}

/// The engine processes of one deployment: their launches, and the link they are commanded
/// through.
pub(crate) struct Processes {
    epochs: Arc<Epochs>,
    /// The deployment's name, which every claim states.
    deployment: String,
    link: ProcessLink,
    /// Writes each state a launch enters as a `process` event.
    recorder: Recorder,
    /// The launches by launch generation. The generation is unique across the
    /// deployment's engine group, so a number names one launch.
    launches: BTreeMap<u64, Launch>,
    /// Launches the daemon stopped: their exit is not a failure.
    stopping: BTreeSet<u64>,
    /// Events raised here, ahead of the ones still on the link.
    queued: VecDeque<Event>,
    next_request: u64,
    /// Where every reply to a request this daemon sent arrives, and its sending end, which each
    /// request carries to the service.
    replies: Receiver<process::Reply>,
    reply_to: Sender<process::Reply>,
    /// What the updater asks for while a trace of convergence records it
    /// ([`crate::package::trace`]): each command and each effect as the updater gives it, and each
    /// epoch requests are routed to, in the order given; `None` while nothing records.
    journal: Option<Vec<serde_json::Value>>,
    /// Module keys reported by engines that must be persisted to the revision store outside the
    /// updater's state mutex ([`Self::take_module_keys`]) so synchronous disk `sync_all` I/O never
    /// blocks concurrent updater callers.
    pending_module_keys: Vec<(u64, Vec<String>)>,
}

impl Processes {
    /// The engine processes of `deployment`, commanded through `link`, whose states `recorder`
    /// writes.
    pub(crate) fn new(
        epochs: Arc<Epochs>,
        deployment: String,
        link: ProcessLink,
        recorder: Recorder,
    ) -> Self {
        let (reply_to, replies) = std::sync::mpsc::channel();
        Self {
            epochs,
            deployment,
            link,
            recorder,
            launches: BTreeMap::new(),
            stopping: BTreeSet::new(),
            queued: VecDeque::new(),
            next_request: 1,
            replies,
            reply_to,
            journal: None,
            pending_module_keys: Vec::new(),
        }
    }

    /// Takes module-key batches reported by engines since the last call so the caller persists
    /// them to disk outside the updater's state lock.
    pub(crate) fn take_module_keys(&mut self) -> Vec<(u64, Vec<String>)> {
        std::mem::take(&mut self.pending_module_keys)
    }

    /// Records what is sent from now on until [`Self::sent`] takes it.
    pub(crate) fn journal(&mut self) {
        self.journal.get_or_insert_with(Vec::new);
    }

    /// What was sent since [`Self::journal`], oldest first, which stops the recording; empty when
    /// nothing recorded.
    pub(crate) fn sent(&mut self) -> Vec<serde_json::Value> {
        self.journal.take().unwrap_or_default()
    }

    /// Whether anything was recorded since [`Self::journal`].
    pub(crate) fn journaled(&self) -> bool {
        self.journal
            .as_ref()
            .is_some_and(|journal| !journal.is_empty())
    }

    /// Records `output` while a trace records what is sent.
    pub(crate) fn note(&mut self, output: impl FnOnce() -> serde_json::Value) {
        if let Some(journal) = self.journal.as_mut() {
            journal.push(output());
        }
    }

    /// The deployment's name, which names it at every node's daemon and servers.
    pub(crate) fn deployment(&self) -> &str {
        &self.deployment
    }

    /// Sends one request without waiting for its reply, which arrives with [`Self::replies`]
    /// under the id this returns. The service replies to every request: at once for this node,
    /// once a member replied for another node, and as lost when that node's daemon is lost.
    fn send(&mut self, kind: process::request::Kind) -> Result<u64, String> {
        let id = self.next_request;
        self.next_request += 1;
        self.link
            .requests
            .send((
                Request {
                    id,
                    kind: Some(kind),
                },
                self.reply_to.clone(),
            ))
            .map_err(|_| "the daemon's service stopped".to_owned())?;
        Ok(id)
    }

    /// The replies to this daemon's requests that arrived since the last call.
    pub(crate) fn replies(&mut self) -> Vec<process::Reply> {
        std::iter::from_fn(|| self.replies.try_recv().ok()).collect()
    }

    /// Asks `claim`'s node to claim its epoch's storage for its scopes, retiring its epochs to
    /// retire and ending the epoch's retention of its scopes to release; [`Self::claimed`]
    /// reads the reply. The claim is held before an engine of the epoch maps storage.
    pub(crate) fn send_claim(&mut self, claim: &core::Claim) -> Result<u64, String> {
        let scopes: Vec<process::Scope> = claim.scopes().iter().map(scope_from_core).collect();
        let release: Vec<process::Scope> = claim.release().iter().map(scope_from_core).collect();
        self.send(process::request::Kind::Claim(process::Claim {
            host: claim.host().to_owned(),
            deployment: self.deployment.clone(),
            scopes,
            // The node's daemon states the deployment's Storage Server settings.
            storage: None,
            epoch: claim.epoch(),
            retire: claim.retire().to_vec(),
            release,
            // The leader's daemon states the deployment's peer secret.
            peer_secret: Vec::new(),
        }))
    }

    /// What the node replied to a claim: `Ok` when it holds the claim; `reply` is `None` when no
    /// reply came in time.
    pub(crate) fn claimed(reply: Option<&process::Reply>) -> Result<(), String> {
        match reply {
            None => Err("the node did not reply to the claim in time".to_owned()),
            Some(reply) if reply.error.is_empty() => Ok(()),
            Some(reply) => Err(reply.error.clone()),
        }
    }

    /// Asks `publish`'s node to publish its committed epoch at the node's Storage Server,
    /// through the claim of the deployment the node holds; [`Self::published`] reads the reply.
    pub(crate) fn send_publish(&mut self, publish: &core::Publish) -> Result<u64, String> {
        self.send(process::request::Kind::PublishEpochs(
            process::PublishEpochs {
                host: publish.host().to_owned(),
                deployment: self.deployment.clone(),
                epochs: vec![publish.epoch()],
            },
        ))
    }

    /// Tells `host`'s node that the deployment gives up its unpublished `epochs`
    /// ([`process::GiveUpEpochs`]); the reply only states how the node took it.
    pub(crate) fn send_give_up(&mut self, host: &str, epochs: &[u64]) -> Result<u64, String> {
        self.send(process::request::Kind::GiveUpEpochs(
            process::GiveUpEpochs {
                host: host.to_owned(),
                deployment: self.deployment.clone(),
                epochs: epochs.to_vec(),
            },
        ))
    }

    /// What the node replied to a publication: `Err` says why it did not publish (it holds no
    /// claim of the deployment, or none of the epoch, or it did not reply in time).
    pub(crate) fn published(reply: Option<&process::Reply>) -> Result<(), String> {
        match reply {
            None => Err("the node did not reply to the publication in time".to_owned()),
            Some(reply) if !reply.error.is_empty() => Err(reply.error.clone()),
            Some(reply) => match reply.kind {
                Some(process::reply::Kind::EpochsPublished(_)) => Ok(()),
                _ => Err("the daemon replied to a publication without its result".to_owned()),
            },
        }
    }

    /// Asks the node of `host` to hold a copy of the source the module of `package` is built
    /// from, which its engines build the module from (`crate::package::copy`): before an engine's
    /// launch there and before a generation's preparation. [`Self::copied`] reads the reply.
    pub(crate) fn send_copy(
        &mut self,
        host: &str,
        (package, builtins): (Option<&proto::config::Package>, &proto::config::Package),
    ) -> Result<u64, String> {
        self.send(process::request::Kind::CopySource(
            crate::package::copy::request(host, package, builtins),
        ))
    }

    /// What the node of `host` replied to a copy of the module's source.
    pub(crate) fn copied(host: &str, reply: Option<&process::Reply>) -> Result<(), String> {
        match reply {
            None => Err(format!(
                "copying the source of the deployment's module to {host}: no reply in time"
            )),
            Some(reply) if reply.error.is_empty() => Ok(()),
            Some(reply) => Err(format!(
                "copying the source of the deployment's module to {host}: {}",
                reply.error
            )),
        }
    }

    /// Asks `spawn`'s node to start the engine `launch` describes under `spawn`'s launch
    /// generation, inheriting the reservations `inherit`; [`Self::spawned`] reads the reply.
    ///
    /// The launch generation is the update's, allocated once from the deployment's one allocator
    /// (`EngineControl::launch_number`): an engine is started at one number and commanded by it,
    /// so a second number taken here would give one launch two identities.
    pub(crate) fn send_spawn(
        &mut self,
        spawn: &core::Spawn,
        inherit: Vec<u64>,
        launch: &proto::config::EngineArgs,
    ) -> Result<u64, String> {
        let generation = spawn.launch();
        if generation == 0 {
            return Err("a spawn states no launch generation".to_owned());
        }
        let mut launch = launch.clone();
        launch.engine = generation;
        // The engine finds the modules the revision records by their keys.
        launch.module_keys = crate::package::revision::recorded_module_keys(&self.deployment)
            .map_err(|error| format!("reading the revision's module keys: {error:#}"))?;
        // The node that starts the process writes its launch file (`Spawn::launch`) and runs the
        // `engine` command of its daemon's image with `--launch` naming it, which is the whole
        // command line of a main process: the spawn's own arguments are left as the caller stated
        // them.
        let encoded = serde_json::to_vec(&launch)
            .map_err(|error| format!("encoding the launch of engine {generation}: {error}"))?;
        self.launches.insert(
            generation,
            Launch {
                generation,
                host: spawn.host().to_owned(),
                group: spawn.group().to_owned(),
                rank: u64::from(spawn.rank()),
                epoch: None,
                pid: None,
                interface: None,
                ended: false,
            },
        );
        let sent = self.send(process::request::Kind::Spawn(Spawn {
            host: spawn.host().to_owned(),
            group: spawn.group().to_owned(),
            rank: spawn.rank(),
            generation,
            inherit,
            launch: encoded,
        }));
        if sent.is_err() {
            self.launches.remove(&generation);
        }
        sent
    }

    /// What the node replied to the spawn of launch `generation`: its process id, or why it
    /// started nothing (`Refused`), or that whether it started it is unknown (`Lost`: no reply
    /// in time, or its node was lost), in which case the launch stays known here, so its
    /// greeting, reports and exit still find it.
    pub(crate) fn spawned(
        &mut self,
        generation: u64,
        reply: Option<&process::Reply>,
    ) -> Result<u32, Unstarted> {
        let result = match reply {
            None => Err(Unstarted::Lost(format!(
                "the node did not reply to the spawn of engine {generation} in time"
            ))),
            Some(reply) if reply.lost => Err(Unstarted::Lost(reply.error.clone())),
            Some(reply) if !reply.error.is_empty() => Err(Unstarted::Refused(reply.error.clone())),
            Some(reply) => match reply.kind {
                Some(process::reply::Kind::Spawned(spawned)) => Ok(spawned.pid),
                _ => Err(Unstarted::Refused(
                    "the daemon replied to a spawn without a process id".to_owned(),
                )),
            },
        };
        match &result {
            Ok(pid) => {
                if let Some(launch) = self.launches.get_mut(&generation) {
                    launch.pid = Some(*pid);
                }
                self.row(generation, ProcessState::Starting);
            }
            Err(Unstarted::Refused(_)) => {
                self.launches.remove(&generation);
            }
            Err(Unstarted::Lost(_)) => {}
        }
        result
    }

    /// Asks every node to stop `stop`'s launch of its worker group; [`Self::stopped`] reads the
    /// reply. Its exit is no failure.
    pub(crate) fn send_stop(&mut self, stop: &core::Stop) -> Result<u64, String> {
        self.stopping.insert(stop.launch());
        self.send(process::request::Kind::Stop(process::Stop {
            group: stop.group().to_owned(),
            generation: Some(stop.launch()),
        }))
    }

    /// Whether the nodes' reply to `stop` proves its process ended: a node reaped it and names
    /// it among the exited, or its node had reaped it already, which its exit this daemon read
    /// states (`Ok`); otherwise why its end is not proven. A process that exited before the stop
    /// reached its node is one the node no longer runs, so its reply names it among none.
    pub(crate) fn stopped(
        &self,
        stop: &core::Stop,
        reply: Option<&process::Reply>,
    ) -> Result<(), String> {
        let launch = stop.launch();
        if self.launches.get(&launch).is_some_and(|known| known.ended) {
            return Ok(());
        }
        let Some(reply) = reply else {
            return Err(format!(
                "no node replied in time to the stop of the engine of launch generation {launch}"
            ));
        };
        let exited = matches!(
            &reply.kind,
            Some(process::reply::Kind::Stopped(stopped)) if stopped.exited.contains(&launch)
        );
        if exited {
            Ok(())
        } else if reply.error.is_empty() {
            Err(format!(
                "no node reaped a process of launch generation {launch} for the stop"
            ))
        } else {
            Err(reply.error.clone())
        }
    }

    /// Raises the `Hello` of the engine whose process link greeted with `greeting` (its launch
    /// generation, its build and the version of the engine interface it agreed on): an update
    /// checks the build of every engine it starts, and the launch's row states the version from
    /// its next state on. An engine of no launch known here (one the daemon neither started nor
    /// adopted) raises nothing.
    fn greeted(&mut self, greeting: crate::supervision::EngineHello) {
        let generation = greeting.engine;
        let Some(launch) = self.launches.get_mut(&generation) else {
            return;
        };
        launch.interface = Some(greeting.version);
        self.queued.push_back(Event::Hello {
            host: launch.host.clone(),
            generation,
            build: greeting.build,
        });
    }

    /// Writes the table row of `generation`, read-merge-write: the table also
    /// holds the rows the leader service writes, and only the launches known
    /// here are written here.
    fn row(&self, generation: u64, state: ProcessState) {
        let Some(launch) = self.launches.get(&generation) else {
            return;
        };
        // The version of the engine interface: the greeting's, or the row's of an engine this
        // updater adopted, which the daemon's next image states from the engine's attachment.
        let interface = self.epochs.update_processes(|processes| {
            let mut found = false;
            let mut interface = launch.interface;
            for process in processes.iter_mut() {
                let ours = process.group == launch.group
                    && process.rank == launch.rank
                    && process.generation == generation;
                if ours {
                    interface = interface.or(process.interface);
                    process.state = state.clone();
                    process.pid = launch.pid;
                    process.epoch = launch.epoch;
                    process.interface = interface;
                    found = true;
                }
            }
            if !found {
                processes.push(ManagedProcess {
                    group: launch.group.clone(),
                    rank: launch.rank,
                    pid: launch.pid,
                    epoch: launch.epoch,
                    build: String::new(),
                    generation,
                    state: state.clone(),
                    interface,
                });
            }
            interface
        });
        self.recorder.process(
            &launch.host,
            &ManagedProcess {
                group: launch.group.clone(),
                rank: launch.rank,
                pid: launch.pid,
                epoch: launch.epoch,
                build: String::new(),
                generation,
                state,
                interface,
            },
        );
    }

    /// One report the engine of launch generation `generation` sent on its process link.
    fn report(&mut self, generation: u64, report: Report) {
        use process::report::Kind;

        let Some(launch) = self.launches.get_mut(&generation) else {
            // An engine of no launch known here: one the daemon neither started nor adopted.
            // Nothing names a node for it.
            return;
        };
        let host = launch.host.clone();
        if let Some(Kind::Drained(drained)) = &report.kind {
            launch.epoch = Some(drained.epoch);
        }

        match &report.kind {
            Some(Kind::Parked(_) | Kind::Drained(_)) => self.row(generation, ProcessState::Parked),
            Some(Kind::Serving(_)) => self.row(generation, ProcessState::Serving),
            _ => {}
        }

        // The modules an engine loaded belong to the revision it serves or converges to: its
        // record gains each key, which every later engine of the revision is launched with.
        // Queue persistence out-of-lock so disk fsync never stalls the updater's state mutex.
        let module_keys = match &report.kind {
            Some(Kind::Parked(parked)) => parked.module_keys.as_slice(),
            Some(Kind::Serving(serving)) => serving.module_keys.as_slice(),
            Some(Kind::Prepared(prepared)) => prepared.module_keys.as_slice(),
            _ => &[],
        };
        if !module_keys.is_empty() {
            self.pending_module_keys
                .push((generation, module_keys.to_vec()));
        }
        self.queued.push_back(Event::Report {
            host,
            generation,
            report,
        });
    }

    /// One supervised process exited, as its supervisor's evidence `reaped` states. One the
    /// daemon did not stop failed, as its status and its exit reason state.
    fn exited(&mut self, reaped: Termination) {
        let exit = reaped.exit();
        let retire_reason = reaped.retire_reason();
        let generation = exit.generation;
        tracing::debug!(
            host = %exit.host,
            group = %exit.group,
            rank = exit.rank,
            generation,
            ?retire_reason,
            status = %exit.status,
            reason = %exit.reason,
            "recorded supervised process exit"
        );
        let state = if self.stopping.remove(&generation) {
            ProcessState::Stopped
        } else if exit.reason.is_empty() {
            ProcessState::Failed(exit.status.clone())
        } else {
            ProcessState::Failed(format!("{}: {}", exit.status, exit.reason))
        };
        self.row(generation, state);
        if let Some(launch) = self.launches.get_mut(&generation) {
            launch.pid = None;
            launch.ended = true;
        }
        self.queued.push_back(Event::Exit(reaped));
    }

    /// The engines of the epochs `closed` this updater knows, by the epoch each launch serves,
    /// whether or not the process table still lists them (it drops a process's row once the
    /// process ended). An epoch of no engine known here is not among them, since nothing proves
    /// its engines ended.
    pub(crate) fn closed_engines(&self, closed: &BTreeSet<u64>) -> ClosedEngines {
        let of_closed: Vec<(&u64, &Launch)> = self
            .launches
            .iter()
            .filter(|(_, launch)| launch.epoch.is_some_and(|epoch| closed.contains(&epoch)))
            .collect();
        ClosedEngines {
            engines: of_closed
                .iter()
                .map(|(generation, launch)| (launch.group.clone(), **generation))
                .collect(),
            ended: of_closed
                .iter()
                .filter(|(_, launch)| launch.ended)
                .map(|(generation, _)| **generation)
                .collect(),
            epochs: closed
                .iter()
                .copied()
                .filter(|epoch| {
                    of_closed
                        .iter()
                        .any(|(_, launch)| launch.epoch == Some(*epoch))
                })
                .collect(),
        }
    }

    /// The hosts an engine of any of `epochs` ran on, as this updater knows the launches.
    pub(crate) fn hosts_of(&self, epochs: &BTreeSet<u64>) -> BTreeSet<String> {
        self.launches
            .values()
            .filter(|launch| launch.epoch.is_some_and(|epoch| epochs.contains(&epoch)))
            .map(|launch| launch.host.clone())
            .collect()
    }

    /// Every launch this updater knows, ended or not, for the leader's next image to take over
    /// ([`Self::adopt_launches`]).
    pub(crate) fn launch_records(&self) -> Vec<Launch> {
        self.launches.values().cloned().collect()
    }

    /// Takes over the launches the leader's previous image knew (`launches`,
    /// [`Self::launch_records`]): an ended one stays proven ended, so a retention of its closed
    /// epoch names it as the previous image would have, and the exit of a live one, which this
    /// image's supervisor reaps once it adopted the process, proves its end here. A launch this
    /// image knows already keeps what it knows.
    pub(crate) fn adopt_launches(&mut self, launches: Vec<Launch>) {
        for mut launch in launches {
            launch.pid = None;
            launch.interface = None;
            self.launches.entry(launch.generation).or_insert(launch);
        }
    }

    /// Sends `command` to its engine, translated into `kind`: the leader's service carries it
    /// down the process link that engine opened under its launch generation. `Err` says why it
    /// does not reach the engine: no launch of that generation on that host is known here, or
    /// the service stopped.
    pub(crate) fn command(&mut self, command: &core::Command, kind: Command) -> Result<(), String> {
        let (host, generation) = (command.host(), command.launch());
        match self.launches.get(&generation) {
            Some(launch) if launch.host == host => {}
            _ => {
                return Err(format!(
                    "no engine of launch generation {generation} on {host} is known to this \
                     daemon's supervision"
                ));
            }
        }
        self.link
            .commands
            .send(generation, kind)
            .map_err(|error| format!("the command did not reach the engine: {error}"))
    }

    /// Records the engine of `generation` on `host`, which the daemon's engine control started
    /// rather than this updater, so it is commanded and reported like the engines started here.
    /// An engine a recovery started serves an epoch: `serving` states the epoch, the build its
    /// configuration runs and the version of the engine interface its links agreed on, and its
    /// row in the process table states it serving that epoch at once.
    pub(crate) fn adopt(
        &mut self,
        host: &str,
        group: &str,
        rank: u32,
        generation: u64,
        serving: Option<(u64, String, Option<u32>)>,
    ) {
        let launch = self.launches.entry(generation).or_insert_with(|| Launch {
            generation,
            host: host.to_owned(),
            group: group.to_owned(),
            rank: u64::from(rank),
            epoch: None,
            pid: None,
            interface: None,
            ended: false,
        });
        let Some((epoch, build, interface)) = serving else {
            return;
        };
        launch.epoch = Some(epoch);
        launch.interface = interface.or(launch.interface);
        let (group, rank) = (launch.group.clone(), launch.rank);
        self.row(generation, ProcessState::Serving);
        // The row of a launch this updater did not start names no build until it is stated.
        self.epochs.update_processes(|processes| {
            for process in processes {
                if process.group == group
                    && process.rank == rank
                    && process.generation == generation
                {
                    process.build.clone_from(&build);
                }
            }
        });
    }

    /// States that `epoch` takes `share` thousandths of the new requests of the replicas the
    /// update moves from now on, the rest staying on the epoch each serves: the record every
    /// request path of this daemon follows.
    pub(crate) fn route(&mut self, epoch: u64, share: u32) {
        self.note(|| serde_json::json!({"k": "route", "epoch": epoch, "share": share}));
        self.epochs.announce_route(epoch, share);
    }

    /// Asks `keep`'s node to retain its epoch's weights, whose engines on the node were all
    /// proven ended, and to release the rest of the epoch's exclusive storage there, moving the
    /// weights it alone retains to host storage when asked; [`Self::kept`] reads the reply.
    pub(crate) fn send_keep(&mut self, keep: &core::KeepWeights) -> Result<u64, String> {
        self.send(process::request::Kind::KeepWeights(process::KeepWeights {
            host: keep.host().to_owned(),
            deployment: self.deployment.clone(),
            epochs: vec![keep.epoch()],
            to_host: false,
            cache_keys: Vec::new(),
        }))
    }

    /// What the node did of a retention of weights, `reply` being its reply (`None` when none
    /// came in time).
    pub(crate) fn kept(reply: Option<&process::Reply>) -> Result<process::WeightsKept, String> {
        match reply {
            None => Err("the node did not reply to the retention in time".to_owned()),
            Some(reply) if !reply.error.is_empty() => Err(reply.error.clone()),
            Some(reply) => match &reply.kind {
                Some(process::reply::Kind::WeightsKept(kept)) => Ok(kept.clone()),
                _ => Err("the daemon replied to a retention without its report".to_owned()),
            },
        }
    }

    /// Records the engine `started` describes, which the service started for the daemon's engine
    /// control: from its row's `Starting` on, its reports and its exit write its row and its
    /// `process` events as those of a launch started here do. A launch [`Self::adopt`] named
    /// before the notice arrived only takes its process id.
    fn started(&mut self, started: Start) {
        if let Some(launch) = self.launches.get_mut(&started.generation) {
            launch.pid.get_or_insert(started.pid);
            if launch.epoch.is_none() {
                launch.epoch = started.epoch;
            }
            return;
        }
        self.launches.insert(
            started.generation,
            Launch {
                generation: started.generation,
                host: started.host,
                group: started.group,
                rank: u64::from(started.rank),
                // The epoch the engine claims, which its launch states: a retention of the epoch
                // names the engine by it once it ended.
                epoch: started.epoch,
                pid: Some(started.pid),
                interface: None,
                ended: false,
            },
        );
        self.row(started.generation, ProcessState::Starting);
    }

    /// Takes the events that arrived since the last call, oldest first, each
    /// launch's `Hello` before the report that named it.
    ///
    /// The engines the service started for the engine control are recorded first: the service
    /// told of each one's start before it read anything the engine sent, so its reports find its
    /// launch.
    pub(crate) fn events(&mut self) -> Vec<Event> {
        while let Ok(started) = self.link.started.try_recv() {
            self.started(started);
        }
        while let Ok(greeting) = self.link.greetings.try_recv() {
            self.greeted(greeting);
        }
        while let Some((generation, report)) = self.link.commands.report(Duration::ZERO) {
            self.report(generation, report);
        }
        while let Ok(exit) = self.link.exits.try_recv() {
            self.exited(exit);
        }
        self.queued.drain(..).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::Engines;
    use proto::admin::ProcessState;
    use proto::process::{command, report};
    use testkit::process::Refusals;

    const BUILD: &str = "2.0.0+new";

    /// The processes of a deployment whose engines and nodes are fakes.
    fn processes() -> (Arc<Epochs>, Engines, Processes) {
        let (epochs, engines, processes, _) = recorded();
        (epochs, engines, processes)
    }

    /// The processes of [`processes`] with the recorder their `process` events go through.
    fn recorded() -> (Arc<Epochs>, Engines, Processes, Recorder) {
        let epochs = Arc::new(Epochs::default());
        let (engines, link) = Engines::link(Refusals::default());
        let recorder = crate::test_support::recorder();
        let processes = Processes::new(
            Arc::clone(&epochs),
            "deployment".to_owned(),
            link,
            recorder.clone(),
        );
        (epochs, engines, processes, recorder)
    }

    /// The spawn of the engine of launch `generation` on `host`, as an update asks for it.
    fn spawn(host: &str, generation: u64) -> core::Spawn {
        core::replayed::spawn(generation, 0, host, "engine", 0, generation)
    }

    /// The reply to the request `id`, which the fake node sends from its own thread.
    fn reply(processes: &mut Processes, id: u64) -> process::Reply {
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        loop {
            if let Some(reply) = processes.replies().into_iter().find(|reply| reply.id == id) {
                return reply;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "no reply to request {id}"
            );
            std::thread::yield_now();
        }
    }

    /// Starts the engine `spawn` names from `launch` and returns its process id.
    fn start(
        processes: &mut Processes,
        spawn: &core::Spawn,
        launch: &proto::config::EngineArgs,
    ) -> u32 {
        let id = processes
            .send_spawn(spawn, Vec::new(), launch)
            .expect("the spawn is sent");
        let reply = reply(processes, id);
        processes
            .spawned(spawn.launch(), Some(&reply))
            .expect("the node starts it")
    }

    /// A launch that names the engine it succeeds, so the engine parks.
    fn launch() -> proto::config::EngineArgs {
        let options = crate::test_support::default_config();
        let mut launch = proto::config::EngineArgs::new(
            crate::config::engine_config(&options).expect("the configuration resolves"),
        );
        launch.predecessor = Some(proto::request::wire::Predecessor {
            epoch: 1,
            ..Default::default()
        });
        launch
    }

    /// An engine is the launch generation it was launched under: its `Hello`
    /// is raised before its first report, its row follows its lifecycle, and a
    /// command by launch generation reaches it.
    #[test]
    fn an_engine_is_the_launch_generation_it_was_launched_under() {
        let (epochs, mut engines, mut processes) = processes();
        // A row another writer keeps is not replaced.
        epochs.update_processes(|rows| {
            *rows = vec![ManagedProcess {
                group: String::new(),
                rank: 0,
                pid: Some(1),
                epoch: None,
                build: "daemon".to_owned(),
                generation: 0,
                state: ProcessState::Serving,
                interface: None,
            }];
        });

        let pid = start(&mut processes, &spawn("n0", 7), &launch());
        assert_eq!(pid, testkit::process::pid(7));
        let rows = epochs.processes();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[1].state, ProcessState::Starting);
        assert_eq!((rows[1].generation, rows[1].pid), (7, Some(pid)));

        assert!(engines.start_spawned(BUILD));
        let events = processes.events();
        assert_eq!(
            events[0],
            Event::Hello {
                host: "n0".to_owned(),
                generation: 7,
                build: BUILD.to_owned(),
            }
        );
        assert!(matches!(
            &events[1],
            Event::Report { generation: 7, report, .. }
                if matches!(report.kind, Some(report::Kind::Parked(_)))
        ));
        assert_eq!(epochs.processes()[1].state, ProcessState::Parked);
        // Its row states the version of the engine interface its process link agreed on.
        assert_eq!(
            epochs.processes()[1].interface,
            Some(proto::ENGINE_INTERFACE.newest())
        );

        let promote = Command {
            kind: Some(command::Kind::Promote(process::Promote::default())),
        };
        let promoting = core::EngineCommand::Promote {
            recompute: false,
            grow: false,
        };
        processes
            .command(
                &core::replayed::command("n0", 7, promoting.clone()),
                promote.clone(),
            )
            .expect("the engine of launch 7 on n0 is commanded");
        // Another host's engine of that number does not exist: the command reaches nothing, and
        // says so.
        let elsewhere = processes.command(&core::replayed::command("n1", 7, promoting), promote);
        assert!(elsewhere.is_err(), "{elsewhere:?}");
        assert!(engines.deliver());
        assert_eq!(engines.received(7).len(), 1);
        processes.events();
        assert_eq!(epochs.processes()[1].state, ProcessState::Serving);
    }

    /// An exit the daemon asked for is a stop; one it did not ask for is a
    /// failure with the status the node read. Each state a process entered is a
    /// `process` event of the observation store.
    #[tokio::test]
    async fn a_stop_is_stopped_and_an_exit_nobody_asked_for_failed() {
        let (epochs, engines, mut processes, recorder) = recorded();
        for generation in [7, 8] {
            start(&mut processes, &spawn("n0", generation), &launch());
        }
        let stop = core::replayed::stop(3, "engine", 7);
        let id = processes.send_stop(&stop).expect("the stop is sent");
        let stopped = reply(&mut processes, id);
        assert_eq!(engines.stops(), vec![Some(7)]);
        assert_eq!(processes.stopped(&stop, Some(&stopped)), Ok(()));
        engines.exit("n0", 7, "exit status: 0");
        engines.exit("n0", 8, "signal: 11");
        let events = processes.events();
        assert!(events.iter().any(|event| matches!(
            event,
            Event::Exit(reaped)
                if reaped.exit().host == "n0"
                    && reaped.exit().generation == 7
                    && reaped.exit().status == "exit status: 0"
                    && reaped.exit().reason.is_empty()
        )));
        let rows = epochs.processes();
        assert_eq!(rows[0].state, ProcessState::Stopped);
        assert_eq!(rows[1].state, ProcessState::Failed("signal: 11".to_owned()));

        let mut events: Vec<_> = recorder
            .store()
            .events_after(0, 64)
            .into_iter()
            .filter(|e| {
                e.kind == crate::observation::Kind::Process
                    && e.labels.get("host").map(String::as_str) == Some("n0")
                    && e.labels.get("group").map(String::as_str) == Some("engine")
            })
            .collect();
        events.sort_by_key(|e| (e.time, e.fields["generation"].as_u64().unwrap_or(0)));
        let states: Vec<(u64, &str)> = events
            .iter()
            .map(|e| {
                (
                    e.fields["generation"].as_u64().unwrap(),
                    e.fields["state"].as_str().unwrap(),
                )
            })
            .collect();
        assert_eq!(
            states,
            [
                (7, "starting"),
                (8, "starting"),
                (7, "stopped"),
                (8, "failed")
            ]
        );
        assert_eq!(events[3].fields["reason"], "signal: 11");
    }

    /// An engine the daemon's engine control started, which the service told of, is a launch
    /// as one started here is: its row and `process` events follow it from its start, with its
    /// process id, to its serving and its exit.
    #[tokio::test]
    async fn an_engine_the_engine_control_started_is_recorded_from_its_start() {
        let (epochs, mut engines, mut processes, recorder) = recorded();
        engines.start_controlled("n0", 1, BUILD);
        let events = processes.events();
        assert_eq!(
            events[0],
            Event::Hello {
                host: "n0".to_owned(),
                generation: 1,
                build: BUILD.to_owned(),
            }
        );
        let rows = epochs.processes();
        assert_eq!(
            (rows[0].generation, rows[0].pid, &rows[0].state),
            (1, Some(testkit::process::pid(1)), &ProcessState::Serving)
        );
        engines.exit("n0", 1, "signal: 9");
        processes.events();

        let events: Vec<_> = recorder
            .store()
            .events_after(0, 64)
            .into_iter()
            .filter(|e| {
                e.kind == crate::observation::Kind::Process
                    && e.labels.get("host").map(String::as_str) == Some("n0")
                    && e.labels.get("group").map(String::as_str) == Some("engine")
                    && e.fields["generation"].as_u64() == Some(1)
            })
            .collect();
        let pid = testkit::process::pid(1);
        let states: Vec<(Option<u64>, &str)> = events
            .iter()
            .map(|e| {
                (
                    e.fields["pid"].as_u64(),
                    e.fields["state"].as_str().unwrap(),
                )
            })
            .collect();
        assert_eq!(
            states,
            [
                (Some(pid.into()), "starting"),
                (Some(pid.into()), "serving"),
                (Some(pid.into()), "failed")
            ]
        );
    }

    /// A stop whose node names its process as not exited, and one no node replied to in time,
    /// prove no end of it.
    #[tokio::test]
    async fn a_stop_without_the_nodes_reaping_proves_nothing() {
        let (_, _, processes) = processes();
        let stop = core::replayed::stop(3, "engine", 7);
        let unreaped = process::Reply {
            id: 1,
            error: String::new(),
            kind: Some(process::reply::Kind::Stopped(process::Stopped {
                exited: vec![8],
            })),
            lost: false,
        };
        assert!(processes.stopped(&stop, Some(&unreaped)).is_err());
        let lost = process::Reply {
            id: 1,
            error: "the daemon of node 1 (n1) was lost before it replied".to_owned(),
            kind: Some(process::reply::Kind::Stopped(process::Stopped::default())),
            lost: false,
        };
        let reason = processes
            .stopped(&stop, Some(&lost))
            .expect_err("a lost node proves nothing");
        assert!(reason.contains("was lost"), "{reason}");
        assert!(processes.stopped(&stop, None).is_err());
    }

    /// A stop of an engine whose exit its node reported before the stop reached it proves its
    /// end, though the node, which runs it no more, names it among none it stopped.
    #[tokio::test]
    async fn a_stop_of_an_engine_reaped_already_proves_its_end() {
        let (_, engines, mut processes) = processes();
        start(&mut processes, &spawn("n0", 7), &launch());
        engines.exit("n0", 7, "signal: 9");
        processes.events();
        let stop = core::replayed::stop(3, "engine", 7);
        let none = process::Reply {
            id: 1,
            error: String::new(),
            kind: Some(process::reply::Kind::Stopped(process::Stopped {
                exited: Vec::new(),
            })),
            lost: false,
        };
        assert_eq!(processes.stopped(&stop, Some(&none)), Ok(()));
    }

    /// A claim names the deployment, the epoch, its scopes and what it
    /// retires.
    #[test]
    fn a_claim_names_the_deployment_the_epoch_and_what_it_retires() {
        let (_, engines, mut processes) = processes();
        let scopes = vec![process::Scope {
            group: "engine".to_owned(),
            rank: 0,
        }];
        let claim = core::replayed::claim(
            1,
            "n0",
            12,
            vec![core::WorkerId {
                group: "engine".to_owned(),
                rank: 0,
            }],
            vec![11],
            Vec::new(),
        );
        let id = processes.send_claim(&claim).expect("the claim is sent");
        let claimed = reply(&mut processes, id);
        Processes::claimed(Some(&claimed)).expect("the node claims the epoch");
        let claims = engines.claims();
        assert_eq!(claims.len(), 1);
        assert_eq!(claims[0].host, "n0");
        assert_eq!(claims[0].deployment, "deployment");
        assert_eq!(claims[0].epoch, 12);
        assert_eq!(claims[0].scopes, scopes);
        assert_eq!(claims[0].retire, vec![11]);
    }

    /// `Launch` serializes directly for daemon checkpoints/switchover while skipping transient
    /// runtime-only `pid` and `interface` handles.
    #[test]
    fn launch_roundtrips_msgpack_skipping_runtime_pid_and_interface() {
        let launch = Launch {
            generation: 19,
            host: "host-2".to_owned(),
            group: "engine".to_owned(),
            rank: 3,
            epoch: Some(4),
            pid: Some(42_424),
            interface: Some(14),
            ended: true,
        };
        let encoded = service::msgpack::encode(&launch).expect("Launch encodes");
        let decoded: Launch = service::msgpack::decode(&encoded).expect("Launch decodes");
        assert_eq!(decoded.generation, 19);
        assert_eq!(decoded.host, "host-2");
        assert_eq!(decoded.group, "engine");
        assert_eq!(decoded.rank, 3);
        assert_eq!(decoded.epoch, Some(4));
        assert!(decoded.ended);
        assert_eq!(decoded.pid, None);
        assert_eq!(decoded.interface, None);
    }
}
