//! The update entry: one change of the deployment's configuration, executed as its declared
//! effects (`specs/configuration.md` §7).
//!
//! The target is a whole configuration, compared with the current one option by option
//! ([`proto::reload::changes`]) and merged into the effects each component executes
//! ([`proto::reload::Effects`]). Both are compared as the deployment runs them
//! ([`crate::epoch::Epochs::kept`]): an engine or processing revision a configuration leaves
//! unset is the serving epoch's, so a change keeps the epoch's engine and request side unless a
//! configuration names another revision.
//!
//! - the daemon's own options: a hot restart of the daemon, whose successor applies what else
//!   the change states;
//! - an epoch (the engine package or revision, the processing program, the build configuration,
//!   the checkpoint) or a replaced Storage Server: an update in its epoch form, target engines
//!   started beside the serving ones;
//! - kernel or program modules: an update in its generation form, inside the serving engines,
//!   once the target's module set is fixed at the Build Servers, so a kernel or program revision
//!   installed since the serving epoch's apply is a change too; kernels are compared by the
//!   package they select for every key, so a `[kernels]` table that pins what the serving
//!   epoch's kernels select is no change of modules;
//! - step options: in place, at the engines' next step.
//!
//! `Leader::apply` decides in that order and starts the update, which commits by itself once
//! its trial lasted `update_config.trial`. The update itself is
//! `crate::updates::update::Update`, advanced by the engines' acknowledgements; what the daemon
//! does beside it for a replica (moving requests to the engine that serves, reading the trial's
//! thresholds, committing at the trial's end) is [`Replica::follow`].

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use proto::admin::{InFlight, Phase};
use proto::config::EngineConfig;
use proto::reload::{Effect, Effects, Reload as _};
use tracing::info;

use crate::config::{Config, Stated};
use crate::epoch::{Change, Epoch};
use crate::leader::{Leader, Replica, UpdateError};
use crate::updates::change::Applied;
use crate::updates::update::{EpochSwitch, Node, Update};

/// The options the workers switch in place, at the engine's next step boundary: the fence
/// probes' switch, the classes whose probes stay off and the kernel probes' switch. The other
/// profiling options of the engines shape the CUDA graphs they capture.
const FENCE_SWITCHES: [&str; 3] = [
    "profiling_config.fence_probes",
    "profiling_config.fence_probes_off",
    "profiling_config.kernel_probes",
];

/// The options that take effect at a step which the daemon applies itself, rather than the
/// schedulers reading them from their next step's snapshot: the deployment's name, admission and
/// sleep, its prefix cache's flush, its adapters, its profiling session, how far back a read of
/// its spans reaches, and what it does to its storage when it comes down.
const DAEMON_STEPS: [&str; 8] = [
    "served_model_name",
    "paused",
    "asleep",
    "flush",
    "retire",
    "adapters",
    "profiling_config.session",
    "profiling_config.span_window",
];

/// The `[kernels]` table, whose change is the module set it fixes: an apply compares that set's
/// selection with the serving epoch's ([`Leader::kernels_alike`]), so the table's change is no
/// generation of its own.
const KERNEL_PINS: &str = "kernels";

/// Whether `changes` change an option a kernel generation takes other than the `[kernels]`
/// table: the graphs' options, the probed modules and the like, each a generation whatever
/// modules the change fixes.
fn takes_generation(changes: &[proto::reload::Change]) -> bool {
    changes
        .iter()
        .any(|change| change.effect == Effect::Generation && change.path != KERNEL_PINS)
}

/// Whether `target`'s graphs are captured otherwise than `serving`'s: it places the kernel probes
/// elsewhere, or states other graph options (`EngineConfig::graph_options`). A kernel
/// generation, which captures every graph again.
fn graphs_move(serving: &EngineConfig, target: &EngineConfig) -> bool {
    serving.profiling.kernel_instance != target.profiling.kernel_instance
        || serving.graph_options() != target.graph_options()
}

/// Whether `changes` switch the fence probes.
fn switches_probes(changes: &[proto::reload::Change]) -> bool {
    changes
        .iter()
        .any(|change| FENCE_SWITCHES.contains(&change.path.as_str()))
}

/// Whether `changes` move a step value the schedulers read from their next step's snapshot.
fn tunes(changes: &[proto::reload::Change]) -> bool {
    changes.iter().any(|change| {
        change.effect == Effect::Step
            && !FENCE_SWITCHES.contains(&change.path.as_str())
            && !DAEMON_STEPS.contains(&change.path.as_str())
    })
}

/// Each of `replicas` as an epoch change sides it ([`Sides::of`]): the launch its engine serves
/// with and the nodes of that engine ([`serving_nodes_of`]).
///
/// The launch is read under the replica's `served` lock, which is released before the nodes are
/// found: [`serving_nodes_of`] takes the same lock, and a `std` mutex held across that call
/// blocks its own thread for good, and with it every request and admin call that reads the
/// replica.
///
/// # Errors
///
/// As [`serving_nodes_of`].
fn serving_of(replicas: &[Arc<Replica>]) -> Result<Vec<Serving>, UpdateError> {
    replicas
        .iter()
        .map(|replica| {
            let launch = service::lock(&replica.served).clone();
            let nodes = serving_nodes_of(std::slice::from_ref(replica))?;
            Ok(Serving { launch, nodes })
        })
        .collect()
}

/// The serving engines of `replicas`, one node each ([`Leader::serving_nodes`]), each executing
/// the epoch its replica serves.
///
/// # Errors
///
/// As [`Leader::serving_nodes`].
fn serving_nodes_of(replicas: &[Arc<Replica>]) -> Result<Vec<Node>, UpdateError> {
    let mut nodes: Vec<Node> = Vec::new();
    for replica in replicas {
        let Some(client) = replica.hold().client() else {
            continue;
        };
        let config = service::lock(&replica.config)
            .engine_config()
            .map_err(|error| UpdateError::Refused(format!("{error:#}")))?;
        // The layout the replica serves in and its epoch, from what its engines were launched
        // with.
        let (layout, epoch) = service::lock(&replica.served)
            .as_ref()
            .map(|served| (served.engine_config.layout(), served.epoch))
            .ok_or_else(|| {
                UpdateError::Refused("a replica with an engine serves no launch".to_owned())
            })?;
        let ranks = crate::engine::control::world_hosts(&config)
            .map_err(|error| UpdateError::Refused(format!("{error:#}")))?;
        let first_of = |host: &str| {
            ranks
                .iter()
                .find(|ranks| ranks.host == host)
                .map(|ranks| ranks.first)
                .ok_or_else(|| {
                    UpdateError::Refused(format!(
                        "an engine serves on {host}, where its world places no rank"
                    ))
                })
        };
        let processes = client.processes();
        let mut placed = Vec::with_capacity(processes.len());
        for process in processes {
            placed.push((first_of(&process.host)?, process));
        }
        let head = placed
            .iter()
            .find(|(first, _)| *first == 0)
            .map(|(_, process)| process.engine)
            .ok_or_else(|| {
                UpdateError::Refused("no engine holds its world's first rank".to_owned())
            })?;
        for (rank, process) in placed {
            let scopes = crate::engine::control::host_scopes(&config, &process.host);
            nodes.push(Node::new(
                process.host,
                rank,
                process.engine,
                head,
                scopes,
                layout.clone(),
                epoch,
            ));
        }
    }
    Ok(nodes)
}

/// One serving replica as an epoch change finds it: the launch its engines serve with (none for
/// a replica whose engine serves no launch) and those engines, one node each.
pub(crate) struct Serving {
    pub(crate) launch: Option<proto::config::EngineArgs>,
    pub(crate) nodes: Vec<Node>,
}

/// The two sides of an epoch change ([`Sides::of`]).
///
/// The serving replicas and the target replicas are two index spaces: they pair one for one only
/// when the target has as many replicas as the deployment serves, and only then can a change
/// move some replicas and leave the others serving.
pub(crate) struct Sides {
    /// The serving replicas the change moves, by index among the deployment's replicas.
    pub(crate) moved: Vec<usize>,
    /// The engines of the moved replicas: each drains once the targets serve, and stops at the
    /// commit.
    pub(crate) draining: Vec<Node>,
    /// The engines of the replicas the change leaves as they are, which go on serving their
    /// epochs through it ([`EpochSwitch::bystanders`]).
    pub(crate) bystanders: Vec<Node>,
    /// The target replicas that start, each with its index among the target's replicas, which
    /// is the deployment's replica it serves under.
    pub(crate) targets: Vec<(usize, proto::config::EngineArgs)>,
}

impl Sides {
    /// The sides of an epoch change from the deployment's `serving` replicas to `targets`, the
    /// launch of each target replica, running `modules`.
    ///
    /// A target of another number of replicas than the deployment serves, whatever their
    /// engines' structure (an expert union is one replica of several schedulers), pairs with no
    /// serving replica: every serving replica moves, its engines drain and its epoch retires at
    /// the commit, and every target replica starts. A target of as many replicas pairs target
    /// replica `i` with serving replica `i`, and the change moves each replica whose launch it
    /// touches: one that serves no launch, runs another engine package, or whose build part
    /// ([`EngineConfig::build_part`], which holds the replica's parallel configuration and its
    /// model) the target's differs from. A change that touches none, a change of the module
    /// set's build alone, moves them all.
    pub(crate) fn of(
        serving: Vec<Serving>,
        targets: Vec<proto::config::EngineArgs>,
        modules: &crate::epoch::ModuleSet,
    ) -> Self {
        let paired = serving.len() == targets.len();
        let touched: Vec<usize> = if paired {
            serving
                .iter()
                .zip(&targets)
                .enumerate()
                .filter(|(_, (replica, target))| {
                    replica.launch.as_ref().is_none_or(|served| {
                        served.modules.engine != modules.engine
                            || served.engine_config.build_part()
                                != target.engine_config.build_part()
                    })
                })
                .map(|(index, _)| index)
                .collect()
        } else {
            Vec::new()
        };
        let moved: Vec<usize> = if touched.is_empty() {
            (0..serving.len()).collect()
        } else {
            touched
        };

        // Paired, the targets of the moved replicas start, each replacing its replica; unpaired,
        // every target starts.
        let targets = targets
            .into_iter()
            .enumerate()
            .filter(|(index, _)| !paired || moved.contains(index))
            .collect();
        let mut draining = Vec::new();
        let mut bystanders = Vec::new();
        for (index, replica) in serving.into_iter().enumerate() {
            if moved.contains(&index) {
                draining.extend(replica.nodes);
            } else {
                bystanders.extend(replica.nodes);
            }
        }
        Self {
            moved,
            draining,
            bystanders,
            targets,
        }
    }
}

/// Keeps an existing replica's assigned devices when an update changes its
/// execution options without requesting a different set of ranks: each
/// group of `target` that `served` places with as many ranks keeps the
/// served group's ranks.
fn retain_devices(served: &EngineConfig, target: &mut EngineConfig) {
    for group in &mut target.parallel.worker_groups {
        if let Some(before) = served
            .parallel
            .worker_groups
            .iter()
            .find(|before| before.id == group.id)
            && before.ranks.len() == group.ranks.len()
        {
            group.ranks.clone_from(&before.ranks);
        }
    }
}

impl Leader {
    /// Changes the deployment to `target`, whose `config.toml` states `stated`, as operation
    /// `number`, with the package's `programs` as its apply fixed them: the least its declared
    /// effects need (module documentation). The scheduling program among the programs is the
    /// engines' policy; a change of the others' alone moves no engine.
    ///
    /// An update it starts runs on after this returns: its phases end on the engines'
    /// acknowledgements, it commits by itself at its trial's end, and its `log` events of
    /// source `update` report each phase it enters.
    ///
    /// # Errors
    ///
    /// `UpdateError::InProgress` while another change or update runs;
    /// `UpdateError::Refused` for a target a rollback marked unavailable unless `force`, a module
    /// set the Build Servers cannot select, or a change no form moves.
    pub(crate) async fn apply(
        &self,
        target: Config,
        stated: Stated,
        force: bool,
        number: u64,
        revision: u64,
        programs: BTreeMap<String, proto::module::Program>,
    ) -> Result<Applied, UpdateError> {
        let _replacing = self
            .replicas
            .replacing
            .try_lock()
            .map_err(|_| UpdateError::InProgress)?;
        let replicas = self.replicas();
        if self.updates.in_flight().is_some() {
            return Err(UpdateError::InProgress);
        }
        let current = service::lock(&replicas[0].config).clone();
        // The one selection of an apply: every interface's revision is fixed at the Build
        // Servers before anything is compared, so a kernel or program revision installed since
        // the serving epoch was applied is a change. An engine or processing revision either
        // configuration leaves unset is the serving epoch's (`Epochs::kept`): one installed
        // since runs only once a configuration names it, and stating the serving one changes
        // nothing. The daemon's own options change first, by a hot restart whose successor
        // applies the change again, so nothing is selected for them.
        let epochs = self.updates.epochs();
        let named = crate::epoch::change(
            &crate::leader::deployment(&epochs.kept(&current))?,
            &crate::leader::deployment(&epochs.kept(&target))?,
        );
        if named == Change::Host {
            return self.apply_in_place(target, stated, revision).await;
        }
        let mut next = crate::leader::deployment(&target)?;
        next.modules = self.fix_modules(&target, programs).await?;
        let Some((serving, record)) = self.updates.epochs().serving() else {
            return self.apply_in_place(target, stated, revision).await;
        };
        // A generation is decided by what the serving engines would execute: the fixed set's
        // policy and the kernels it selects for every key, against the serving epoch's, the
        // graphs' capture, and the other options a generation takes. A `[kernels]` table that
        // pins the packages the serving kernels select changes none of these and asks the
        // engines for nothing.
        let form = if named == Change::Epoch
            || record.engine != next.modules.engine
            || record.processing != next.modules.processing
        {
            Effect::Epoch
        } else if takes_generation(&epochs.changes(Some(&current), &target))
            || record.policy != next.modules.policy
            || graphs_move(&record.config, &next.engine)
            || !self
                .kernels_alike(&record.kernels, &next.modules.kernels)
                .await?
        {
            Effect::Generation
        } else {
            return Box::pin(self.record_pins(target, &current, stated, revision)).await;
        };
        if !force && let Some(mark) = self.updates.unavailable(&next) {
            return Err(UpdateError::Refused(format!(
                "the configuration was rolled back from epoch {} ({}); apply it again with force",
                mark.epoch, mark.reason
            )));
        }
        let options = target.update_config.clone();
        if form == Effect::Epoch {
            Box::pin(self.epoch_update(number, &target, next, serving, &options, revision)).await
        } else {
            // The generation switches bucket by bucket and includes no step: the change's step
            // and order options take effect in place first, with the options the graphs are
            // captured with kept until the generation commits, which takes the whole target.
            let mut lighter = target.clone();
            lighter.take(&current, Effect::Generation);
            Box::pin(self.apply_in_place(lighter, stated, revision)).await?;
            self.generation_update(number, next, serving, &options)
                .await
        }
    }

    /// What a generation update to `target`'s kernels would take on every serving engine's
    /// devices beside the graphs they serve: the kernel packages `target` names fixed at this
    /// node's Build Server as an apply fixes them (`with_store_modules` of the target as the
    /// deployment runs it, `Epochs::kept`, nothing built), and each replica's engine measuring
    /// the graphs the packages that differ from the serving epoch's would capture again
    /// (`MeasureRoom`). Empty when the kernels select for every key what the serving epoch's
    /// select ([`Self::kernels_alike`]), or no engine serves.
    ///
    /// # Errors
    ///
    /// The Build Server's refusal of `target`'s pins, or an engine's failure to measure.
    pub(crate) async fn rooms(
        &self,
        target: &Config,
    ) -> Result<Vec<proto::request::wire::DeviceRoom>, UpdateError> {
        let Some((_, record)) = self.updates.epochs().serving() else {
            return Ok(Vec::new());
        };
        let Some(control) = self.replicas()[0].control.get().cloned() else {
            return Ok(Vec::new());
        };
        let local = crate::engine::control::BuildServer {
            host: control.host().to_owned(),
            socket: control.build_server().to_owned(),
            targets: Vec::new(),
        };
        let named = crate::epoch::modules_of(&self.updates.epochs().kept(target));
        let serving = record.kernels.clone();
        let (fixed, alike) = tokio::task::spawn_blocking(move || {
            let fixed = crate::engine::control::with_store_modules(&local, &named)?;
            let alike = crate::engine::control::kernels_alike(&local, &serving, &fixed.kernels)?;
            anyhow::Ok((fixed, alike))
        })
        .await
        .map_err(|error| UpdateError::Failed(anyhow::anyhow!("fixing the kernels: {error}")))?
        .map_err(|error| UpdateError::Refused(format!("fixing the kernels: {error:#}")))?;
        // A generation that places the probes elsewhere captures every bucket again, and one of
        // other graph options every bucket of the shapes they give the runners.
        let probes = |engine: &EngineConfig| {
            (
                engine.profiling.kernel_instance,
                engine.profiling.fence_modules.clone(),
            )
        };
        let current = service::lock(&self.replicas()[0].config).engine_config();
        let (recapture, graphs) = match (target.engine_config(), current) {
            (Ok(target), Ok(current)) => {
                let options = target.graph_options();
                let graphs = (options != current.graph_options()).then_some(options);
                (probes(&target) != probes(&current), graphs)
            }
            _ => (false, None),
        };
        if alike && !recapture && graphs.is_none() {
            return Ok(Vec::new());
        }
        let mut rooms = Vec::new();
        for replica in self.replicas() {
            let Some(client) = replica.hold().client() else {
                continue;
            };
            let measured = client
                .measure_room(&fixed.kernels, recapture, graphs.as_ref())
                .await
                .map_err(|error| {
                    UpdateError::Failed(anyhow::anyhow!("measuring the generation's room: {error}"))
                })?;
            rooms.extend(measured);
        }
        Ok(rooms)
    }

    /// Whether `target`, the current configuration again, selects other module revisions than
    /// the serving epoch runs: a kernel `latest`, or an installed kernel or program package, the
    /// Build Servers resolve to a revision installed since the serving epoch's apply. Such a
    /// target is a change though no option changed (`specs/configuration.md` §8). An engine or
    /// processing revision it leaves unset stays the serving epoch's ([`Self::fix_modules`]), so a
    /// later engine or processing revision installed meanwhile reselects nothing.
    ///
    /// # Errors
    ///
    /// As [`Leader::apply`] when the module set cannot be fixed.
    pub(crate) async fn reselects(
        &self,
        target: &Config,
        programs: BTreeMap<String, proto::module::Program>,
    ) -> Result<bool, UpdateError> {
        let modules = self.fix_modules(target, programs).await?;
        let Some((_, record)) = self.updates.epochs().serving() else {
            return Ok(false);
        };
        Ok(record.engine != modules.engine
            || record.policy != modules.policy
            || record.processing != modules.processing
            || !self
                .kernels_alike(&record.kernels, &modules.kernels)
                .await?)
    }

    /// The per-replica path of a change that starts no update: the daemon's own options (a
    /// hot restart), the options the replicas take in place, or nothing. The deployment's own
    /// in-place options follow once every replica took its own: its served name, which every
    /// replica's requests are named by, and its adapters, which every replica's workers hold in
    /// one slot each.
    async fn apply_in_place(
        &self,
        target: Config,
        stated: Stated,
        revision: u64,
    ) -> Result<Applied, UpdateError> {
        let current = service::lock(&self.replicas()[0].config).clone();
        let mut changed = false;
        for replica in self.replicas() {
            match Box::pin(replica.apply(target.clone(), stated.clone(), revision)).await? {
                applied @ (Applied::Daemon { .. } | Applied::Update(_)) => return Ok(applied),
                Applied::InPlace => changed = true,
                Applied::Unchanged => {}
            }
        }
        if target.served_model_name() != current.served_model_name() {
            self.rename(target.served_model_name());
        }
        if target.adapters != current.adapters {
            self.hold_adapters(&target.adapters).await?;
        }
        Ok(if changed {
            Applied::InPlace
        } else {
            Applied::Unchanged
        })
    }

    /// Fixes the module set `target` runs: every interface's revision, as
    /// the deployment's Build Server on this node selects it with `cover`, with every module built
    /// on every host `target`'s processes run on before anything starts from
    /// it. An engine or processing revision `target` leaves unset is the serving epoch's
    /// ([`crate::epoch::Epochs::kept`]), which the Build Server checks is installed.
    async fn fix_modules(
        &self,
        target: &Config,
        programs: BTreeMap<String, proto::module::Program>,
    ) -> Result<crate::epoch::ModuleSet, UpdateError> {
        let target = &self.updates.epochs().kept(target);
        let named = crate::epoch::with_programs(crate::epoch::modules_of(target), target, programs);
        // A daemon that starts no engine of its own has no Build Server to
        // select at, no daemons of other hosts to reach, and no engine to move.
        let control = Arc::clone(
            self.replicas()[0]
                .control
                .get()
                .ok_or(UpdateError::NoEngine)?,
        );
        let hosts = target
            .engine_config()
            .and_then(|engine| crate::leader::epoch_hosts(&engine))
            .map_err(|error| UpdateError::Refused(format!("{error:#}")))?;
        let local = crate::engine::control::BuildServer {
            host: control.host().to_owned(),
            socket: control.build_server().to_owned(),
            targets: Vec::new(),
        };
        crate::leader::fix_modules(local, Some(control), hosts, named).await
    }

    /// Whether `kernels`, a fixed module set's, select for every descriptor key the package
    /// `serving`, the serving epoch's, select ([`crate::engine::control::kernels_alike`]), as
    /// the deployment's Build Server on this node answers for the keys either set pins.
    ///
    /// # Errors
    ///
    /// `UpdateError::NoEngine` for a daemon that starts no engine, and `UpdateError::Refused`
    /// when the Build Server cannot answer for a set's candidates and pins.
    async fn kernels_alike(
        &self,
        serving: &BTreeMap<crate::epoch::KernelKey, proto::module::PackageRevision>,
        kernels: &BTreeMap<crate::epoch::KernelKey, proto::module::PackageRevision>,
    ) -> Result<bool, UpdateError> {
        if serving == kernels {
            return Ok(true);
        }
        let replicas = self.replicas();
        let control = replicas[0].control.get().ok_or(UpdateError::NoEngine)?;
        let local = crate::engine::control::BuildServer {
            host: control.host().to_owned(),
            socket: control.build_server().to_owned(),
            targets: Vec::new(),
        };
        let (serving, kernels) = (serving.clone(), kernels.clone());
        tokio::task::spawn_blocking(move || {
            crate::engine::control::kernels_alike(&local, &serving, &kernels)
        })
        .await
        .map_err(|error| UpdateError::Failed(anyhow::anyhow!("comparing the kernels: {error}")))?
        .map_err(|error| {
            UpdateError::Refused(format!(
                "comparing the kernels with the serving epoch's: {error:#}"
            ))
        })
    }

    /// The per-replica path of a change whose module set selects what the serving epoch runs
    /// and that takes no generation otherwise: the replicas take its other options in place
    /// ([`Self::apply_in_place`]) and then serve `target` as it states its `[kernels]` table,
    /// which an engine selects alike, so no engine is asked anything for the table. What a
    /// relaunch, a standby and a successor start from stays the serving epoch's module set.
    async fn record_pins(
        &self,
        target: Config,
        current: &Config,
        stated: Stated,
        revision: u64,
    ) -> Result<Applied, UpdateError> {
        if target.kernels == current.kernels {
            return self.apply_in_place(target, stated, revision).await;
        }
        let mut other = target.clone();
        other.kernels.clone_from(&current.kernels);
        let applied = Box::pin(self.apply_in_place(other, stated, revision)).await?;
        if matches!(applied, Applied::Unchanged | Applied::InPlace) {
            for replica in self.replicas() {
                *service::lock(&replica.config) = target.clone();
            }
        }
        Ok(applied)
    }

    /// Starts an update in its generation form: the serving engines prepare
    /// `next`'s kernel and policy modules and switch to them.
    async fn generation_update(
        &self,
        number: u64,
        next: Epoch,
        serving: crate::epoch::Recorded,
        options: &crate::config::UpdateConfig,
    ) -> Result<Applied, UpdateError> {
        let nodes = self.serving_nodes()?;
        if nodes.is_empty() {
            return Err(UpdateError::NoEngine);
        }
        let update = Update::generation(
            number,
            next.clone(),
            Arc::clone(self.updates.epochs()),
            serving,
            crate::engine::control::ENGINE_GROUP.to_owned(),
            nodes,
            options.trial,
        );
        // A request the daemon admits asks the engines for no more candidates than both
        // generations' graphs compute until the update ends: the target's count from its commit,
        // and the serving one's again after a rollback.
        let processor = self.processor();
        let serving_logprobs = processor.max_logprobs();
        let target_logprobs = next.engine.max_logprobs;
        processor.set_max_logprobs(serving_logprobs.min(target_logprobs));
        let report = match self.updates.apply(update) {
            Ok(report) => report,
            Err(refused) => {
                processor.set_max_logprobs(serving_logprobs);
                return Err(refused);
            }
        };
        let updater = Arc::clone(&self.updates);
        tokio::spawn(async move {
            let mut phases = updater.watch();
            loop {
                match updater.phase_of(number) {
                    Some(Phase::Committed) => {
                        processor.set_max_logprobs(target_logprobs);
                        return;
                    }
                    Some(Phase::RolledBack | Phase::Abandoned) | None => {
                        processor.set_max_logprobs(serving_logprobs);
                        return;
                    }
                    Some(_) => {}
                }
                if phases.changed().await.is_err() {
                    processor.set_max_logprobs(serving_logprobs);
                    return;
                }
            }
        });
        for replica in self.replicas() {
            replica.follow(
                Arc::clone(&self.updates),
                number,
                options.clone(),
                crate::leader::Following::Generation {
                    config: Box::new(next.config.clone()),
                    modules: next.modules.clone(),
                },
            );
        }
        Ok(Applied::Update(Box::new(report)))
    }

    /// The serving engines, one node each: the processes a generation update
    /// commands, by the launch generation their reports state, each with the world's first rank
    /// on its host and the launch of the world's scheduler node, which holds the world's first
    /// rank.
    ///
    /// # Errors
    ///
    /// Refuses a replica whose configuration does not place its world, an engine on a host its
    /// world places no rank on, or a world whose first rank no engine holds.
    fn serving_nodes(&self) -> Result<Vec<Node>, UpdateError> {
        serving_nodes_of(&self.replicas())
    }

    /// Starts an update in its epoch form: `next`'s engines start beside the
    /// serving ones as parked engines of the target epoch, on every node and
    /// for every replica the target's configuration places, and service moves
    /// to them.
    ///
    /// Every target engine starts from a launch file of its own, which states
    /// the epoch's whole module set, the engine it succeeds, its own launch
    /// generation (above every rank's standby) and, for a world of several
    /// hosts, the sockets its scheduler node reserved.
    #[allow(clippy::too_many_arguments)]
    async fn epoch_update(
        &self,
        number: u64,
        target: &Config,
        next: Epoch,
        serving: crate::epoch::Recorded,
        options: &crate::config::UpdateConfig,
        revision: u64,
    ) -> Result<Applied, UpdateError> {
        let refused = |error: anyhow::Error| UpdateError::Refused(format!("{error:#}"));
        let replicas = self.replicas();
        let control = replicas[0].control.get().ok_or(UpdateError::NoEngine)?;
        // Every engine process that serves the deployment, on every node: those of the replicas
        // the update moves are each drained by its launch generation, and the others serve on.
        let nodes = self.serving_nodes()?;
        if nodes.is_empty() {
            return Err(UpdateError::Refused(format!(
                "no engine serving epoch {} has a launch generation: this daemon neither \
                 started nor adopted one",
                serving.number()
            )));
        }
        let epochs = self.updates.epochs();
        // The target's number is above every epoch the daemon knows: an epoch
        // a rollback retired keeps its number.
        let target_epoch = epochs
            .records()
            .keys()
            .copied()
            .max()
            // The serving epoch is recorded, so the records hold a number.
            .unwrap_or(serving.number())
            + 1;

        // The target's request side is the processing program its module set fixed, built from
        // the same tree as its engine; its checkpoint resolves among that program's families.
        let program = crate::leader::load_program(control.build_server(), &next.modules)
            .await
            .map_err(refused)?;
        // The target's engine configuration is resolved as a deployment's
        // start resolves it: the options state the scheduler and the rank
        // layout, and the model's files complete what they determine.
        let prepared = Leader::prepare(
            &program,
            target,
            &crate::config::Stated::from_paths(Vec::new()),
        )
        .await
        .map_err(refused)?;
        let engine = prepared.engine.clone();
        // Other model files may process requests otherwise than the served ones: another
        // tokenizer, chat template, generation defaults or model facts. The target then serves
        // with a request processor of its own from its switch on, and the requests the serving
        // epoch holds continue nowhere else: it runs every one to its end (a complete drain),
        // none migrating, and a rollback does the same the other way.
        let served = service::lock(&replicas[0].served).clone();
        let serving_program = Arc::clone(self.processor().program());
        let processes_otherwise = match served {
            Some(served) if served.engine_config.model.model != engine.model.model => {
                let files = crate::leader::same_processing(
                    &serving_program,
                    &served.engine_config.model.model,
                    &engine.model.model,
                )
                .await;
                files.is_err() || !served.engine_config.model.processes_as(&engine.model)
            }
            _ => false,
        };
        if processes_otherwise {
            info!(
                model = target.model(),
                "the target's model files process requests otherwise: it serves with a processor \
                 of its own, and the serving epoch runs its requests to their ends"
            );
        }
        // Another processing program processes the target's new requests: from the switch on
        // they render and parse in it, while the requests the serving epoch holds keep the
        // instances of the program they arrived with, whichever engine computes them.
        let reprocesses = processes_otherwise || program.digest() != serving_program.digest();
        if reprocesses && !processes_otherwise {
            info!(
                program = %format!("{}@{}", program.revision().backend, program.revision().revision),
                "the target processes requests through another processing program from its \
                 switch on"
            );
        }

        // One launch number per engine of every target replica's world, from the deployment's
        // one allocator, its engine control: none collides with a standby's or with any other
        // engine of the deployment.
        let launches =
            crate::leader::epoch_launches(&engine, &next.modules, target_epoch, revision)
                .map_err(refused)?;
        // The update moves every replica of a target of another number of replicas, and
        // otherwise the replicas the change touches, the others serving on in their epochs.
        let found = serving_of(&replicas)?;
        let target_count = launches.len();
        let Sides {
            moved,
            draining: nodes,
            bystanders,
            targets: starting,
        } = Sides::of(found, launches, &next.modules);
        // A target replica succeeds the epoch the deployment's replica of its index serves, and
        // the serving epoch where the deployment has fewer replicas.
        let predecessors: Vec<u64> = starting
            .iter()
            .map(|(index, _)| {
                replicas
                    .get(*index)
                    .and_then(|replica| service::lock(&replica.served).as_ref().map(|s| s.epoch))
                    .unwrap_or(serving.number())
            })
            .collect();
        let launches: Vec<_> = starting.into_iter().map(|(_, args)| args).collect();
        if moved.len() < replicas.len() {
            info!(
                moved = ?moved,
                replicas = replicas.len(),
                "the epoch change moves the replicas it touches, and the others serve on"
            );
        } else if target_count != replicas.len() {
            info!(
                serving = replicas.len(),
                target = target_count,
                "the target has another number of replicas: the epoch change moves every replica"
            );
        }
        let configs: Vec<_> = launches
            .iter()
            .map(|args| args.engine_config.clone())
            .collect();
        let mut worlds = Vec::with_capacity(launches.len());
        for args in launches {
            let hosts =
                crate::engine::control::world_hosts(&args.engine_config).map_err(refused)?;
            let numbers: Vec<u64> = hosts.iter().map(|_| control.launch_number()).collect();
            worlds.push((args, hosts, numbers));
        }
        // A replica's layout (`EngineConfig::layout`: its parallel configuration with its devices
        // and hosts, slot count, KV layout and graph buckets, not the cache's size or tiers), with
        // its model's page shapes, names its device regions. A serving replica whose regions a
        // target replica names (an equal layout, and a target that states its start mapped them)
        // keeps them and their segments through its drain; one whose regions no target names
        // gives its memory back (`shrink`), and the targets of regions of their own grow into it
        // (`update::drains_across`). A change of the replica count alone keeps the layout of
        // every replica it leaves in place.
        let target_layouts: Vec<_> = configs.iter().map(EngineConfig::layout).collect();
        // Each target world's launch files. A target starts parked: its launch
        // names the epoch it succeeds.
        let mut launches = Vec::new();
        let mut targets = Vec::with_capacity(worlds.len());
        for ((args, _, numbers), predecessor) in worlds.into_iter().zip(&predecessors) {
            let mut parked = args.clone();
            parked.predecessor = Some(proto::request::wire::Predecessor {
                epoch: *predecessor,
            });
            let (placing, numbering) = (Arc::clone(control), numbers.clone());
            let world =
                tokio::task::spawn_blocking(move || placing.target_world(&parked, &numbering))
                    .await
                    .map_err(|error| UpdateError::Failed(anyhow::anyhow!("{error}")))?
                    .map_err(UpdateError::Failed)?;
            let processes = world
                .iter()
                .map(|(launch, _)| (launch.host.clone(), launch.engine))
                .collect();
            launches.extend(world);
            targets.push((args, processes));
        }

        #[expect(
            clippy::expect_used,
            reason = "a `Recorded` epoch's record exists: no record is ever removed"
        )]
        let serving_record = epochs
            .get(serving.number())
            .expect("a recorded epoch's record is never removed");
        let mut record = serving_record;
        record.config = next.engine.clone();
        record.engine = next.modules.engine.clone();
        record.kernels = next.modules.kernels.clone();
        record.policy = next.modules.policy.clone();
        record.processing = next.modules.processing.clone();
        record.previous = None;
        // The target's generation is set only by its own engines' reports.
        record.generation = None;

        let update = Update::epoch(
            number,
            next.clone(),
            Arc::clone(epochs),
            serving,
            crate::engine::control::ENGINE_GROUP.to_owned(),
            nodes,
            EpochSwitch {
                epoch: target_epoch,
                record,
                launches,
                keeps: options.previous_epoch,
                recompute: options.in_flight == InFlight::Recompute,
                drain: Duration::from_secs_f64(options.drain_s),
                complete: processes_otherwise,
                target_layouts,
                retire: self.updates.take_retire(),
                bystanders,
            },
            options.trial,
        );
        // A profiling session does not cross epochs: its ranks write their
        // files while the epoch still executes, before the switch drains it.
        self.end_profiles("epoch change").await;
        let report = self.updates.apply(update)?;
        replicas[0].follow(
            Arc::clone(&self.updates),
            number,
            options.clone(),
            crate::leader::Following::Epoch(crate::leader::EpochTarget {
                control: Arc::clone(control),
                targets,
                moved,
                config: Box::new(target.clone()),
                epoch: target_epoch,
                keep: options.in_flight == InFlight::Keep,
                processing: reprocesses.then(|| Box::new(prepared)),
            }),
        );
        Ok(Applied::Update(Box::new(report)))
    }

    /// Takes at a start what of `config` the daemon executes itself rather than the engines'
    /// launch: a start is a change from nothing, so the deployment comes up holding new requests
    /// (`paused`), with its adapters (`adapters`) and profiling session
    /// (`profiling_config.session`), and asleep (`asleep`) last, as a change to `config` would
    /// leave it.
    ///
    /// # Errors
    ///
    /// As [`Replica::take`] and [`Leader::hold_adapters`].
    pub(crate) async fn take_start(&self, config: &Config) -> Result<(), UpdateError> {
        for replica in self.replicas() {
            if config.paused {
                replica.pause();
            }
            if let Some(session) = &config.profiling_config.session {
                let client = replica.hold().client().ok_or(UpdateError::NoEngine)?;
                replica.profile(&client, Some(session.clone())).await?;
            }
        }
        if !config.adapters.is_empty() {
            self.hold_adapters(&config.adapters).await?;
        }
        if config.asleep {
            for replica in self.replicas() {
                let client = replica.hold().client().ok_or(UpdateError::NoEngine)?;
                replica.sleep(&client).await?;
            }
        }
        Ok(())
    }

    /// Ends every replica's running profiling session, because its epoch stops executing.
    async fn end_profiles(&self, reason: &str) {
        for replica in self.replicas() {
            let client = replica.hold().client();
            crate::profiling::end_for_epoch(&replica, client.as_deref(), reason).await;
        }
    }
}

impl Replica {
    /// Applies what of `target` no update moves: nothing for the current configuration; the
    /// daemon's own options, by a hot restart; and, in place, the replica's step and order
    /// options: its admission (`paused`) and sleep (`asleep`), the fence probes' switch, the
    /// experts' order, the prefix cache's flush, the profiling session, and the step values the
    /// schedulers read from their next step's snapshot. An engine that wakes does so before
    /// anything else of the change reaches it, and one that falls asleep does so last.
    ///
    /// # Errors
    ///
    /// Refuses another change in progress (`409`) and a change no in-place effect moves; fails
    /// with the reason the engine did not take a change.
    pub(crate) async fn apply(
        self: &Arc<Self>,
        target: Config,
        stated: Stated,
        revision: u64,
    ) -> Result<Applied, UpdateError> {
        let _replacing = self
            .replacing
            .try_lock()
            .map_err(|_| UpdateError::InProgress)?;
        let current = service::lock(&self.config).clone();
        // Both configurations are compared as the deployment runs them: a revision either leaves
        // unset is the serving epoch's, so stating the serving one changes nothing here either.
        let changes = match self
            .registry
            .upgrade()
            .and_then(|registry| registry.updates.upgrade())
        {
            Some(updates) => updates.epochs().changes(Some(&current), &target),
            None => proto::reload::changes(Some(&current), &target),
        };
        // The programs are replaced by their hosts between two calls: the leader's by the node,
        // the scheduling program by a generation of its module, the KV program by the Storage
        // Servers. No engine moves for them here.
        let changes: Vec<_> = changes
            .into_iter()
            .filter(|change| change.effect != Effect::Program)
            .collect();
        if changes.is_empty() {
            *service::lock(&self.config) = target;
            return Ok(Applied::Unchanged);
        }
        // The daemon orchestrates what changes in its own options: a hot restart applies them
        // first, and its successor applies the rest of the change.
        if Effects::of(&changes).daemon {
            let mut successor = current;
            successor.take(&target, Effect::Daemon);
            return Ok(Applied::Daemon {
                config: Box::new(successor),
            });
        }
        let served = service::lock(&self.served)
            .clone()
            .ok_or(UpdateError::NoEngine)?;
        // The target's engine configuration is resolved as a deployment's start resolves it:
        // from the options, completed by what the model's files determine, and divided into the
        // deployment's replicas.
        // An in-place change keeps the serving epoch, and with it the epoch's processing program.
        let program = self
            .registry
            .upgrade()
            .map(|replicas| Arc::clone(replicas.processor().program()))
            .ok_or(UpdateError::NoEngine)?;
        let prepared = Leader::prepare(&program, &target, &stated)
            .await
            .map_err(|error| UpdateError::Refused(format!("{error:#}")))?;
        let replicas = crate::leader::replica_configs(&prepared.engine)
            .map_err(|error| UpdateError::Refused(format!("{error:#}")))?;
        let mut target_engine = replicas.get(self.ordinal).cloned().ok_or_else(|| {
            UpdateError::Refused("the target changes the replica group".to_owned())
        })?;
        let explicit_devices = target.worker_groups.is_some()
            || (stated.contains("device_config.device")
                && target.device_config.device != proto::config::DeviceKind::Cuda)
            || !target.device_config.devices.is_empty();
        if !explicit_devices
            && target.tensor_parallel_size == current.tensor_parallel_size
            && target.data_parallel_size == current.data_parallel_size
            && target.device_config.worker_hosts == current.device_config.worker_hosts
            && target_engine.parallel.engine_host == served.engine_config.parallel.engine_host
        {
            retain_devices(&served.engine_config, &mut target_engine);
        }
        // The take holds the whole configuration across its waits: boxed, so this future stays
        // small.
        Box::pin(self.take(
            &current,
            target,
            &changes,
            target_engine,
            Some(served),
            revision,
        ))
        .await
    }

    /// Takes in place the changes `changes` of `current` that `target` makes, `target_engine`
    /// being the engine configuration it resolves to and `served` the launch the serving engine
    /// serves with: the replica's admission (`paused`) and sleep (`asleep`), the fence probes'
    /// switch, the experts' order, the prefix cache's flush, the profiling session, and the step
    /// values the schedulers read from their next step's snapshot. An engine that wakes does so
    /// before anything else of the change reaches it, and one that falls asleep does so last.
    /// The replica then serves `target`, and a relaunch or a standby starts from the launch with
    /// `target_engine` of revision `revision`. The caller holds the replica while no engine
    /// replaces it.
    ///
    /// # Errors
    ///
    /// Refuses a change no in-place effect moves; fails when no engine serves, or with the
    /// reason the engine did not take a change.
    pub(crate) async fn take(
        self: &Arc<Self>,
        current: &Config,
        target: Config,
        changes: &[proto::reload::Change],
        target_engine: EngineConfig,
        served: Option<proto::config::EngineArgs>,
        revision: u64,
    ) -> Result<Applied, UpdateError> {
        // Every change an update moves was decided before this path.
        let unmoved: Vec<_> = changes
            .iter()
            .filter(|change| !matches!(change.effect, Effect::Step | Effect::Order))
            .map(|change| change.path.as_str())
            .collect();
        if !unmoved.is_empty() {
            return Err(UpdateError::Refused(format!(
                "no form of update moves the change of {}",
                unmoved.join(", ")
            )));
        }
        let running = self.hold().client().ok_or(UpdateError::NoEngine)?;
        if current.asleep && !target.asleep {
            self.wake(&running).await?;
        }
        if current.paused != target.paused {
            if target.paused {
                self.pause();
            } else {
                self.resume();
            }
        }
        // The fence probes' switch: every worker writes its device switch at the engine's next
        // step boundary, and the graphs that captured the probes stay.
        if switches_probes(changes) {
            let enabled = target_engine.profiling.fence_probes;
            let off = target_engine.profiling.fence_probes_off.clone();
            let kernels = target_engine.profiling.kernel_probes;
            running
                .switch_fences(enabled, off.clone(), kernels)
                .await
                .map_err(|error| {
                    anyhow::anyhow!("the workers did not switch the probes: {error}")
                })?;
            info!(
                enabled,
                ?off,
                kernels,
                "the workers switched the fence probes in place"
            );
        }
        if current.moe_config.expert_order != target.moe_config.expert_order {
            crate::experts::reorder(
                self,
                &running,
                &current.moe_config.expert_order,
                &target.moe_config.expert_order,
            )
            .await?;
        }
        if current.flush != target.flush {
            self.flush_cache(&running);
        }
        // A lower share of the GPUs: the cache gives back what it leaves no room for, demoting
        // the blocks it evicts to the host tier first, and every rank reserves under it.
        let shares = |config: &EngineConfig| {
            let groups: BTreeMap<String, f64> = config
                .parallel
                .worker_groups
                .iter()
                .filter_map(|group| Some((group.id.0.clone(), group.mem_fraction_static?)))
                .collect();
            (config.mem_fraction_static, groups)
        };
        let lowered = shares(&target_engine);
        if served
            .as_ref()
            .is_some_and(|served| shares(&served.engine_config) != lowered)
        {
            let (deployment, groups) = lowered;
            running
                .lower_fractions(deployment, groups.clone())
                .await
                .map_err(|error| {
                    anyhow::anyhow!("the engine did not take the lower shares of the GPUs: {error}")
                })?;
            info!(
                deployment,
                ?groups,
                "the engine took the lower shares of the GPUs"
            );
        }
        if current.profiling_config.session != target.profiling_config.session {
            self.profile(&running, target.profiling_config.session.clone())
                .await?;
        }
        // The step values: every scheduler reads them from its next step on, and its batches
        // name the revision they are of.
        if tunes(changes) {
            let tuning = proto::config::Tuning::of(&target_engine, revision);
            running.tune(&tuning).await.map_err(|error| {
                anyhow::anyhow!("the engine did not take the step values: {error}")
            })?;
            info!(
                revision,
                "the schedulers take the step values at their next step"
            );
        }
        if !current.asleep && target.asleep {
            self.sleep(&running).await?;
        }
        // A relaunch and a standby start from what serves now, of this revision.
        if let Some(mut args) = served {
            args.engine_config = target_engine;
            args.revision = revision;
            *service::lock(&self.served) = Some(args);
        }
        *service::lock(&self.config) = target;
        Ok(Applied::InPlace)
    }
}

/// Makes the room the targets of the leader's epoch updates ask for in their GPUs' quotas, until
/// `stop` is cancelled: each ask in turn, every serving engine giving back the tail of its KV
/// cache until each GPU the ask names holds its bytes beside everything its quota reserves
/// ([`Leader::make_room`]), then the target answered ([`crate::updates::Updater::room_made`]).
pub(crate) fn make_rooms(leader: &Arc<Leader>, stop: &tokio_util::sync::CancellationToken) {
    let Some(mut asks) = leader.updates.room_asks() else {
        return;
    };
    let weak = Arc::downgrade(leader);
    let stop = stop.clone();
    tokio::spawn(async move {
        loop {
            let wanted = tokio::select! {
                () = stop.cancelled() => return,
                wanted = asks.recv() => match wanted {
                    Some(wanted) => wanted,
                    None => return,
                },
            };
            let Some(leader) = weak.upgrade() else {
                return;
            };
            let made = leader.make_room(&wanted).await;
            match &made {
                Ok(()) => info!(
                    update = wanted.update,
                    host = %wanted.host,
                    launch = wanted.launch,
                    "the serving engines made the room the target asked for"
                ),
                Err(reason) => tracing::warn!(
                    update = wanted.update,
                    host = %wanted.host,
                    launch = wanted.launch,
                    %reason,
                    "the serving engines could not make the room the target asked for"
                ),
            }
            leader.updates.room_made(&wanted, made);
        }
    });
}

impl Leader {
    /// Has every serving engine give back the tail of its KV cache until each GPU `wanted` names
    /// holds the stated bytes beside everything its quota reserves (`ResizeCache { MakeRoom }`,
    /// [`EngineClient::reserve_storage`](crate::engine::client::EngineClient::reserve_storage)):
    /// cached blocks in the tail are evicted, the requests that hold some of it run on and the
    /// release takes it once they let it go, and segment 0 stays. An engine whose ranks use none
    /// of the GPUs gives nothing back.
    ///
    /// # Errors
    ///
    /// An engine's refusal, which changed nothing of its cache (even its whole tail leaves a GPU
    /// too little room, or another change of its cache is in progress), or no serving engine.
    async fn make_room(&self, wanted: &crate::updates::update::RoomWanted) -> Result<(), String> {
        let devices: BTreeMap<storage::manifest::Gpu, u64> =
            wanted.devices.iter().copied().collect();
        let mut clients: Vec<Arc<crate::engine::client::EngineClient>> = Vec::new();
        for replica in self.replicas() {
            if let Some(client) = replica.hold().client()
                && !clients.iter().any(|held| Arc::ptr_eq(held, &client))
            {
                clients.push(client);
            }
        }
        if clients.is_empty() {
            return Err("no serving engine holds a KV cache to give room from".to_owned());
        }
        for client in clients {
            client
                .reserve_storage(crate::engine::client::Room::Devices(devices.clone()))
                .await?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An epoch change sides every serving replica of an engine (`serving_of`) as it reads
    /// each part alone: the launch the replica serves with and the nodes `serving_nodes_of`
    /// finds for it. Both read the replica's `served` lock, so the change returns rather than
    /// blocking on the lock it holds itself, which stalled the daemon and every request with it
    /// at the first epoch update of a deployment whose replicas have engines.
    #[tokio::test]
    async fn an_epoch_change_sides_a_serving_replica_without_holding_its_lock() {
        let leader = crate::test_support::served_engine(crate::test_support::CHAT);
        let replicas = leader.replicas();
        assert!(
            replicas
                .iter()
                .all(|replica| replica.hold().client().is_some()),
            "every replica has an engine"
        );
        let launch = testkit::args(crate::test_support::SERVED_MODEL);
        for replica in &replicas {
            *service::lock(&replica.served) = Some(launch.clone());
        }
        let expected: Vec<_> = replicas
            .iter()
            .map(|replica| {
                serving_nodes_of(std::slice::from_ref(replica)).map_err(|error| error.to_string())
            })
            .collect();

        // On a thread of its own, so a change that blocks on its own lock fails the test
        // rather than hanging it.
        let (sided, received) = std::sync::mpsc::channel();
        let sides = replicas.clone();
        std::thread::spawn(move || {
            let _ = sided.send(serving_of(&sides).map_err(|error| error.to_string()));
        });
        let found = received
            .recv_timeout(Duration::from_secs(10))
            .expect("the change sides the replicas instead of blocking on their `served` lock");

        match found {
            Ok(found) => {
                assert_eq!(found.len(), replicas.len());
                for (serving, nodes) in found.iter().zip(&expected) {
                    assert_eq!(serving.launch.as_ref(), Some(&launch));
                    let nodes = nodes.as_ref().expect("the nodes alone are found");
                    assert_eq!(serving.nodes.len(), nodes.len());
                }
            }
            Err(error) => {
                let alone = expected
                    .iter()
                    .find_map(|nodes| nodes.as_ref().err())
                    .expect("the change fails only as finding the nodes alone fails");
                assert_eq!(&error, alone);
            }
        }
        leader.shutdown().await.unwrap();
    }

    /// The fence probes' switch, and a module's probes switched off, change in place; the
    /// probed modules shape the captured graphs and take a kernel generation, and PC sampling,
    /// the process's one CUPTI mode every graph is instantiated under, a new epoch.
    #[test]
    fn only_the_fence_probes_switch_changes_profiling_in_place() {
        let profiled = |profiling: proto::config::ProfilingConfig| Config {
            profiling_config: profiling,
            ..Config::default()
        };
        let served = profiled(proto::config::ProfilingConfig {
            fence_probes: true,
            fence_modules: Some(vec!["*.Transformer".to_owned()]),
            ..proto::config::ProfilingConfig::default()
        });
        let changed = |target: &Config| proto::reload::changes(Some(&served), target);
        let switched = profiled(proto::config::ProfilingConfig {
            fence_probes: false,
            ..served.profiling_config.clone()
        });
        assert!(switches_probes(&changed(&switched)));
        assert!(!tunes(&changed(&switched)));
        // A module's probes switch off in place too.
        let thinned = profiled(proto::config::ProfilingConfig {
            fence_probes_off: vec!["*.Attention".to_owned()],
            ..served.profiling_config.clone()
        });
        assert!(switches_probes(&changed(&thinned)));
        let sampled = changed(&profiled(proto::config::ProfilingConfig {
            graph_pc_sampling: true,
            ..served.profiling_config.clone()
        }));
        // CUPTI attributes the graphs captured while it samples: a kernel generation captures
        // them again.
        assert!(!switches_probes(&sampled));
        assert_eq!(Effects::of(&sampled).heaviest(), Some(Effect::Generation));
        // The probed modules are captured into the graphs, again by a kernel generation.
        let moved = changed(&profiled(proto::config::ProfilingConfig {
            fence_modules: Some(vec!["*.TransformerLayer".to_owned()]),
            ..served.profiling_config.clone()
        }));
        assert!(!switches_probes(&moved));
        assert_eq!(Effects::of(&moved).heaviest(), Some(Effect::Generation));
        // From no probe, a new epoch installs the range markers.
        let unprobed = profiled(proto::config::ProfilingConfig {
            fence_modules: Some(Vec::new()),
            ..served.profiling_config.clone()
        });
        let probed = proto::reload::changes(Some(&unprobed), &served);
        assert_eq!(Effects::of(&probed).heaviest(), Some(Effect::Epoch));
        assert!(!switches_probes(&[]));
    }

    /// The options the daemon applies itself take effect at a step and send the schedulers no
    /// step values; a scheduling limit does, and the experts' order is its own effect.
    #[test]
    fn the_daemons_own_step_options_send_no_step_values() {
        let served = Config::default();
        let changed = |change: &dyn Fn(&mut Config)| {
            let mut target = served.clone();
            change(&mut target);
            proto::reload::changes(Some(&served), &target)
        };
        for daemon in [
            changed(&|target| target.paused = true),
            changed(&|target| target.asleep = true),
            changed(&|target| target.flush = 1),
            changed(&|target| target.retire = true),
            changed(&|target| target.served_model_name = Some("renamed".to_owned())),
            changed(&|target| {
                target
                    .adapters
                    .insert("sql".to_owned(), "/adapters/sql".to_owned());
            }),
            changed(&|target| {
                target.profiling_config.session = Some(proto::profile::SessionRequest::default());
            }),
        ] {
            assert_eq!(
                Effects::of(&daemon).heaviest(),
                Some(Effect::Step),
                "{daemon:?}"
            );
            assert!(!tunes(&daemon), "{daemon:?}");
        }
        let limits =
            changed(&|target| target.max_num_batched_tokens = std::num::NonZeroUsize::new(4096));
        assert!(tunes(&limits));
        let order = changed(&|target| {
            target
                .moe_config
                .expert_order
                .insert("model.layers.0.mlp".to_owned(), vec![1, 0]);
        });
        assert_eq!(Effects::of(&order).heaviest(), Some(Effect::Order));
        assert!(!tunes(&order));
    }

    /// The target's layout differs from the serving one's in its parallel
    /// configuration, its devices, its slot count and its KV layout, and not in
    /// the cache's size, its tiers or the graph buckets, which a kernel
    /// generation changes in place.
    #[test]
    fn a_layout_is_the_parallel_configuration_slots_and_kv_layout() {
        let served = Config::default()
            .engine_config()
            .expect("the configuration resolves");
        let same = |change: &dyn Fn(&mut EngineConfig)| {
            let mut target = served.clone();
            change(&mut target);
            served.layout() == target.layout()
        };
        assert!(same(&|_| {}));
        assert!(same(
            &|target| target.kv_cache.max_tokens = std::num::NonZeroU64::new(4096)
        ));
        assert!(same(
            &|target| target.kv_cache.host_tier = !target.kv_cache.host_tier
        ));
        assert!(!same(&|target| target.parallel.worker_groups[0].ranks[0]
            .device =
            proto::config::RankDevice::cuda(3)));
        assert!(!same(
            &|target| target.max_running_requests = std::num::NonZeroUsize::new(3).unwrap()
        ));
        assert!(!same(
            &|target| target.kv_cache.block_size = std::num::NonZeroU32::new(32)
        ));
        assert!(same(&|target| {
            target.cuda_graph.decode_batch_sizes =
                Some(vec![std::num::NonZeroU32::new(2).unwrap()]);
        }));
    }

    /// One installed package revision: its operator, backend and revision.
    type Installed = (String, String, u32);

    /// The deployment's Build Server on the leader's node, which an apply selects the target's
    /// module revisions at (`cover`) and has build them (`prepare`), played by the test: it holds
    /// the package revisions a test installs, answers `cover` as the Build Server selects (each
    /// backend at the revision the request fixes, else at the one its pins state, else at its
    /// latest, refusing one it does not hold; a pinned key covered by its pin and every other key
    /// by the first candidate, every package covering every key), `list` with what it holds, and
    /// `prepare` with the revisions it was asked for, as a store that holds every module does. It
    /// keeps the engine revision of every `prepare`, which is what the apply has every host build
    /// before anything starts from the target.
    struct BuildServer {
        socket: std::path::PathBuf,
        installed: Arc<std::sync::Mutex<Vec<Installed>>>,
        prepared: Arc<std::sync::Mutex<Vec<u32>>>,
    }

    impl BuildServer {
        /// Serves on a socket in `directory` until the test process ends.
        fn serve(directory: &std::path::Path) -> Self {
            let socket = directory.join("build-server.sock");
            let listener = std::os::unix::net::UnixListener::bind(&socket).unwrap();
            let installed = Arc::new(std::sync::Mutex::new(Vec::new()));
            let prepared = Arc::new(std::sync::Mutex::new(Vec::new()));
            let (held, built) = (Arc::clone(&installed), Arc::clone(&prepared));
            std::thread::spawn(move || {
                for stream in listener.incoming() {
                    let Ok(stream) = stream else {
                        return;
                    };
                    let (held, built) = (Arc::clone(&held), Arc::clone(&built));
                    std::thread::spawn(move || answer(stream, &held, &built));
                }
            });
            Self {
                socket,
                installed,
                prepared,
            }
        }

        /// Installs `backend`'s revision `revision` of operator `op`.
        fn install(&self, op: &str, backend: &str, revision: u32) {
            service::lock(&self.installed).push((op.to_owned(), backend.to_owned(), revision));
        }

        /// The engine revision of every `prepare` so far, in order.
        fn prepared(&self) -> Vec<u32> {
            service::lock(&self.prepared).clone()
        }
    }

    /// Answers each request a client sends on `stream`, one after another, until it closes.
    fn answer(
        stream: std::os::unix::net::UnixStream,
        installed: &std::sync::Mutex<Vec<Installed>>,
        prepared: &std::sync::Mutex<Vec<u32>>,
    ) {
        use build_server::protocol::wire::{self, request::Request, server_message::Message};

        let Ok(mut connection) = service::Connection::new(stream) else {
            return;
        };
        while let Ok(request) = connection.recv_next::<wire::Request>() {
            let message = match request.request {
                Some(Request::Cover(cover)) => cover_of(&service::lock(installed), &cover),
                Some(Request::List(_)) => {
                    let installed = service::lock(installed);
                    // An engine revision launches every kernel operator installed here, at no
                    // stated interface version (a vocabulary of the previous format).
                    let mut operators: Vec<String> = installed
                        .iter()
                        .filter(|(op, _, _)| {
                            op != proto::module::ENGINE && op != proto::module::PROGRAM
                        })
                        .map(|(op, _, _)| op.clone())
                        .collect();
                    operators.sort();
                    operators.dedup();
                    Message::Listing(wire::ListResponse {
                        packages: installed
                            .iter()
                            .map(|(op, backend, revision)| wire::PackageEntry {
                                op: op.clone(),
                                backend: backend.clone(),
                                revision: *revision,
                                operators: if op == proto::module::ENGINE {
                                    operators.clone()
                                } else {
                                    Vec::new()
                                },
                                ..Default::default()
                            })
                            .collect(),
                    })
                }
                Some(Request::Prepare(prepare)) => {
                    let mut packages = Vec::new();
                    for requested in prepare.packages {
                        let Some(wire::package_request::Selector::Package(package)) =
                            requested.selector
                        else {
                            continue;
                        };
                        if requested.op == proto::module::ENGINE {
                            service::lock(prepared).push(package.revision);
                        }
                        packages.push(wire::SlotPackage {
                            op: requested.op,
                            key: requested.key,
                            package: Some(package),
                            part: requested.part,
                        });
                    }
                    Message::Prepared(wire::PrepareResponse { packages })
                }
                _ => Message::Refused(wire::Refusal {
                    reason: "the test's Build Server answers cover, list and prepare".to_owned(),
                    upstream: String::new(),
                }),
            };
            let reply = wire::ServerMessage {
                message: Some(message),
            };
            if connection.deliver(&reply).is_err() {
                return;
            }
        }
    }

    /// The candidates of `cover`'s operator among `installed`, and the package of each key it
    /// asks: each backend the request fixes at its fixed revision, and with nothing fixed each
    /// installed backend at the revision a pin states of it, or at its latest; a stated revision
    /// that is not installed is refused. A pinned key is covered by its pin, and every other key
    /// by the first candidate.
    fn cover_of(
        installed: &[Installed],
        cover: &build_server::protocol::wire::Cover,
    ) -> build_server::protocol::wire::server_message::Message {
        use build_server::protocol::wire::{self, server_message::Message};

        let mut backends: Vec<&str> = installed
            .iter()
            .filter(|(op, _, _)| *op == cover.op)
            .map(|(_, backend, _)| backend.as_str())
            .collect();
        backends.sort_unstable();
        backends.dedup();
        let mut candidates = Vec::new();
        for backend in backends {
            let revisions: Vec<u32> = installed
                .iter()
                .filter(|(op, held, _)| *op == cover.op && held == backend)
                .map(|(_, _, revision)| *revision)
                .collect();
            let fixed = cover.fixed.iter().find(|fixed| fixed.backend == backend);
            if fixed.is_none() && !cover.fixed.is_empty() {
                continue;
            }
            let stated = fixed.map(|fixed| fixed.revision).or_else(|| {
                cover
                    .pins
                    .iter()
                    .find(|pin| pin.backend == backend && pin.revision != 0)
                    .map(|pin| pin.revision)
            });
            let revision = match stated {
                Some(stated) if revisions.contains(&stated) => stated,
                Some(stated) => {
                    return Message::Refused(wire::Refusal {
                        reason: format!(
                            "no {} package {backend} revision {stated} is installed",
                            cover.op
                        ),
                        upstream: String::new(),
                    });
                }
                None => revisions.into_iter().max().unwrap_or_default(),
            };
            candidates.push(wire::Package {
                op: cover.op.clone(),
                backend: backend.to_owned(),
                revision,
            });
        }
        let mut covered: Vec<wire::PackageKeys> = Vec::new();
        for key in &cover.keys {
            let pinned = cover.pins.iter().find(|pin| pin.key == *key);
            let package = pinned
                .and_then(|pin| candidates.iter().find(|held| held.backend == pin.backend))
                .or_else(|| candidates.first());
            let Some(package) = package else {
                continue;
            };
            match covered
                .iter_mut()
                .find(|entry| entry.package.as_ref() == Some(package))
            {
                Some(entry) => entry.keys.push(key.clone()),
                None => covered.push(wire::PackageKeys {
                    package: Some(package.clone()),
                    keys: vec![key.clone()],
                }),
            }
        }
        let uncovered = cover
            .keys
            .iter()
            .filter(|key| !covered.iter().any(|entry| entry.keys.contains(key)))
            .cloned()
            .collect();
        Message::Coverage(wire::Coverage {
            covered,
            uncovered,
            candidates,
        })
    }

    /// A leader that serves epoch 1 of the test engine's configuration, whose module set its
    /// start fixed at its Build Server, which held the engine package, the scheduling program
    /// and the processing program at revision 1 each; and that Build Server, at which a later
    /// tree's engine and processing program, revision 2 of each, are installed since.
    async fn serving_with_later_revisions_installed(
        directory: &std::path::Path,
    ) -> (Leader, BuildServer) {
        let build_server = BuildServer::serve(directory);
        let leader = serving_at(directory, &build_server).await;
        build_server.install(proto::module::ENGINE, proto::config::DEFAULT_ENGINE, 2);
        build_server.install(proto::module::PROGRAM, proto::config::DEFAULT_PROCESSING, 2);
        (leader, build_server)
    }

    /// A leader that serves epoch 1 of the test engine's configuration, whose module set its
    /// start fixed at `build_server`, which holds the engine package, the scheduling program and
    /// the processing program at revision 1 each beside what the test installed there.
    async fn serving_at(directory: &std::path::Path, build_server: &BuildServer) -> Leader {
        let leader = crate::test_support::served_engine(crate::test_support::CHAT);
        let config = service::lock(&leader.replicas()[0].config).clone();
        build_server.install(proto::module::ENGINE, proto::config::DEFAULT_ENGINE, 1);
        build_server.install(proto::module::PROGRAM, proto::config::DEFAULT_SCHEDULING, 1);
        build_server.install(proto::module::PROGRAM, proto::config::DEFAULT_PROCESSING, 1);

        let control = crate::engine::control::EngineControl::new(
            &directory.join("requests.sock"),
            service::Endpoint::unix(directory.join("processes.sock")).to_string(),
            config.leader_host(),
            "deployment".to_owned(),
            build_server.socket.clone(),
        )
        .unwrap();
        let _ = leader.replicas()[0].control.set(Arc::new(control));

        // The start's selection: every unset revision at the latest installed one.
        let local = crate::engine::control::BuildServer {
            host: config.leader_host(),
            socket: build_server.socket.clone(),
            targets: Vec::new(),
        };
        let named = crate::epoch::modules_of(&config);
        let started = tokio::task::spawn_blocking(move || {
            crate::engine::control::with_store_modules(&local, &named)
        })
        .await
        .unwrap()
        .unwrap();
        assert_eq!(started.engine.revision, 1);
        leader.updates.epochs().record(
            1,
            crate::epoch::EpochRecord {
                config: config.engine_config().unwrap(),
                engine: started.engine,
                kernels: started.kernels,
                policy: started.policy,
                processing: started.processing,
                previous: None,
                status: proto::admin::EpochState::Serving,
                generation: Some(1),
            },
        );
        leader
    }

    /// `leader`'s current configuration, with `change` made to it.
    fn changed(leader: &Leader, change: impl FnOnce(&mut Config)) -> Config {
        let mut config = service::lock(&leader.replicas()[0].config).clone();
        change(&mut config);
        config
    }

    /// Applies `target` to `leader` as a change of no programs.
    async fn apply(leader: &Leader, target: Config) -> Result<Applied, UpdateError> {
        let stated = crate::config::Stated::from_paths(Vec::new());
        Box::pin(leader.apply(target, stated, false, 2, 2, BTreeMap::new())).await
    }

    /// The deployment's own package again, once a later engine and processing program were
    /// installed at its Build Server, selects nothing new and converges unchanged: no epoch
    /// moves the deployment onto the later revisions, which run only once a package names them.
    /// A change of another option that takes an epoch runs the serving engine revision too.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_unchanged_package_keeps_the_serving_revisions_installed_later_ones_aside() {
        let directory = tempfile::tempdir().unwrap();
        let (leader, build_server) = serving_with_later_revisions_installed(directory.path()).await;
        let current = changed(&leader, |_| {});

        let reselects = leader.reselects(&current, BTreeMap::new()).await.unwrap();
        assert!(
            !reselects,
            "the package again selects the serving revisions"
        );
        let applied = apply(&leader, current).await.unwrap();
        assert_eq!(applied, Applied::Unchanged);
        assert!(leader.updates.in_flight().is_none(), "no update started");
        assert_eq!(build_server.prepared(), vec![1, 1]);

        // An epoch for another option builds the serving engine revision, not the later one.
        let fewer = changed(&leader, |config| {
            config.max_running_requests = std::num::NonZeroUsize::new(3).unwrap();
        });
        let moved = apply(&leader, fewer).await;
        assert!(
            !matches!(moved, Ok(Applied::Unchanged | Applied::InPlace)),
            "a change of the slot count is an epoch: {moved:?}"
        );
        assert_eq!(build_server.prepared(), vec![1, 1, 1]);
    }

    /// A package that comes to state the engine and processing revisions the serving epoch
    /// runs changes nothing.
    #[tokio::test(flavor = "multi_thread")]
    async fn stating_the_serving_revisions_changes_nothing() {
        let directory = tempfile::tempdir().unwrap();
        let (leader, build_server) = serving_with_later_revisions_installed(directory.path()).await;
        let stated = changed(&leader, |config| {
            config.worker_config.engine_revision = Some(1);
            config.worker_config.processing_revision = Some(1);
        });

        let applied = apply(&leader, stated.clone()).await.unwrap();
        assert_eq!(applied, Applied::Unchanged);
        assert!(leader.updates.in_flight().is_none(), "no update started");
        assert_eq!(build_server.prepared(), vec![1]);
        // The replica serves the package as it states it.
        assert_eq!(*service::lock(&leader.replicas()[0].config), stated);
    }

    /// A package that states another engine revision moves the deployment to it, an epoch: the
    /// apply has the stated revision built before anything starts from it, and takes nothing in
    /// place.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_stated_later_revision_is_an_epoch() {
        let directory = tempfile::tempdir().unwrap();
        let (leader, build_server) = serving_with_later_revisions_installed(directory.path()).await;
        let later = changed(&leader, |config| {
            config.worker_config.engine_revision = Some(2);
        });

        let applied = apply(&leader, later).await;
        assert!(
            !matches!(applied, Ok(Applied::Unchanged | Applied::InPlace)),
            "another engine revision is an epoch: {applied:?}"
        );
        assert_eq!(build_server.prepared(), vec![2]);
    }

    /// The descriptor key of `rms_norm` the tests pin.
    const PINNED_KEY: &str = "dtype_bf16_columns_2048_tile_2048_pdl_false";

    /// A leader that serves epoch 1 as [`serving_with_later_revisions_installed`] does, whose
    /// start also selected `rms_norm`'s one installed package, `triton` at revision 1, and whose
    /// Build Server holds `triton` at revision 2 of it since.
    async fn serving_with_a_later_kernel_installed(
        directory: &std::path::Path,
    ) -> (Leader, BuildServer) {
        let build_server = BuildServer::serve(directory);
        build_server.install("rms_norm", "triton", 1);
        let leader = serving_at(directory, &build_server).await;
        build_server.install("rms_norm", "triton", 2);
        (leader, build_server)
    }

    /// `leader`'s current configuration, pinning `rms_norm`'s [`PINNED_KEY`] to `pin`.
    fn pinning(leader: &Leader, pin: &str) -> Config {
        changed(leader, |config| {
            config.kernels.insert(
                "rms_norm".to_owned(),
                [(PINNED_KEY.to_owned(), pin.parse().unwrap())].into(),
            );
        })
    }

    /// A `[kernels]` table that comes to pin the package the serving kernels select for its key
    /// asks no generation of the engines, though a later revision of the package was installed
    /// since: the change converges with the table recorded and no update started, and the
    /// package again selects nothing new.
    #[tokio::test(flavor = "multi_thread")]
    async fn pins_of_the_serving_kernels_are_no_generation() {
        let directory = tempfile::tempdir().unwrap();
        let (leader, _build_server) = serving_with_a_later_kernel_installed(directory.path()).await;
        let pinned = pinning(&leader, "triton@1");

        let applied = apply(&leader, pinned.clone()).await.unwrap();
        assert_eq!(applied, Applied::Unchanged);
        assert!(leader.updates.in_flight().is_none(), "no update started");
        assert_eq!(*service::lock(&leader.replicas()[0].config), pinned);
        let reselects = leader.reselects(&pinned, BTreeMap::new()).await.unwrap();
        assert!(!reselects, "the package again selects the serving kernels");
    }

    /// A pin of another revision than the serving kernels select moves the serving engines: the
    /// apply takes it in no in-place form and leaves the table unrecorded until an update
    /// converges it. (The test's engine serves no launch a daemon started, so no update of it
    /// begins here.)
    #[tokio::test(flavor = "multi_thread")]
    async fn a_pin_of_another_revision_moves_the_engines() {
        let directory = tempfile::tempdir().unwrap();
        let (leader, _build_server) = serving_with_a_later_kernel_installed(directory.path()).await;
        let serving = changed(&leader, |_| {});

        let applied = apply(&leader, pinning(&leader, "triton@2")).await;
        assert!(
            !matches!(applied, Ok(Applied::Unchanged | Applied::InPlace)),
            "a pin of another revision is an update of the engines: {applied:?}"
        );
        assert_eq!(*service::lock(&leader.replicas()[0].config), serving);
    }
}
