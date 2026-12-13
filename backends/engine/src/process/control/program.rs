//! Host-program hot-swap orchestration (`ApplyProgram`, `ProgramReady`, `Instances`, and
//! undo-program retention) separated from general telemetry and daemon reporting.

use std::sync::Arc;

use anyhow::Result;
use hlse_core::epoch::{EpochInput, EpochOutput};
use proto::request::wire;

use super::EpochLoop;
use super::jobs::{FnJob, Lane, OperatedJob};
use super::reports::starting;
use crate::executor::messages::RankOperation;
use crate::process::ingress::{handlers, router};
use crate::process::updates::generation;

/// What a program's modules take, as `EpochLoop::apply_program` classifies them: a swap at the
/// next step boundary of the program prepared beside serving, or a generation with the modules
/// built, as the reply hands them to the siblings.
enum Program {
    Swap(Box<ProgramReady>),
    Generation((crate::modules::Built, Option<crate::modules::Built>)),
}

/// A program ready to swap to at the next step: its packages, its modules, the same modules as
/// the reply hands them to the siblings, and its host programs instantiated beside serving.
pub(in crate::process) struct ProgramReady {
    /// The program's packages, the built-in packages and the deployment's.
    pub(in crate::process) target: (proto::config::Package, Option<proto::config::Package>),
    /// The program's modules, the built-in packages' and the deployment's.
    pub(in crate::process) schedule: (registry::Module, Option<registry::Module>),
    pub(in crate::process) built: (crate::modules::Built, Option<crate::modules::Built>),
    pub(in crate::process) instances: Instances,
}

/// A program's host programs instantiated beside serving, which a swap hands over instead of
/// instantiating on a serving path: every scheduler's schedule over its own records, the
/// router's registry, and the handler instances the next calls take.
pub(in crate::process) struct Instances {
    pub(in crate::process) schedules: Vec<crate::scheduler::Prepared>,
    pub(in crate::process) router: router::Served,
    pub(in crate::process) handlers: Vec<handlers::HandlerHost>,
}

impl Instances {
    /// The instances of the program of `packages`, whose modules are `modules`: one schedule
    /// for each of `schedulers` over its own records, the router's registry over the host of
    /// `router`, and `handlers` handler instances (at least one).
    ///
    /// # Errors
    ///
    /// A scheduler that stopped, or a module whose `main` fails or registers what does not link.
    pub(in crate::process) fn prepare(
        (schedulers, router, handlers): (
            &[crossbeam_channel::Sender<crate::scheduler::Message>],
            &std::sync::Mutex<router::Router>,
            usize,
        ),
        packages: (&proto::config::Package, Option<&proto::config::Package>),
        modules: (&registry::Module, Option<&registry::Module>),
        (store, egress, probing): (
            &Arc<crate::stats::Store>,
            &Arc<dyn registry::Egress>,
            Option<&Arc<crate::probes::Probing>>,
        ),
    ) -> Result<Self> {
        let schedule = (modules.0.clone(), modules.1.cloned());
        let schedules = generation::prepare_schedules(schedulers, &schedule)
            .map_err(|error| anyhow::anyhow!("the program's schedule: {error:#}"))?;
        let host = service::lock(router).preparation();
        let router = router::Served::prepare(
            host,
            (packages.0.clone(), packages.1.cloned()),
            modules,
            store,
            egress,
        )
        .map_err(|error| anyhow::anyhow!("the program's router: {error}"))?;
        let handlers = (0..handlers.max(1))
            .map(|_| {
                handlers::HandlerHost::with_observability(
                    modules.0,
                    modules.1,
                    "/",
                    handlers::HandlerContext::default(),
                    Arc::clone(store),
                    Arc::clone(egress),
                    probing.cloned(),
                )
                .map_err(|error| anyhow::anyhow!("the program's handler: {error}"))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            schedules,
            router,
            handlers,
        })
    }
}

impl EpochLoop {
    /// `ApplyProgram`: replaces the serving generation's packages (the built-in packages and the
    /// deployment's) with `req`'s at the next step boundary (`Effect::Program`) when their modules
    /// compute on the devices as the serving ones do (`modules::computes_alike`: every layer's
    /// device slice and the device probe attachments are the same), so only host code differs;
    /// the models, kernels, graphs and contexts keep serving untouched.
    ///
    /// The target's modules are built here, or installed from the bytes a sibling replica built
    /// (`req.built_builtins`, `req.built`), and validated (its schedule, its handler) before any
    /// serving state changes. A target that computes otherwise replies
    /// `ProgramApplied { swapped: false }` with nothing changed, its modules kept for the
    /// generation that follows. Either reply hands back the target's modules for the siblings.
    pub(in crate::process) fn apply_program(&mut self, front: usize, req: wire::ApplyProgram) {
        let id = req.id;
        for output in self.step_control(EpochInput::BeginProgram) {
            if let EpochOutput::ProgramRefused(reason) = output {
                return self.operated(
                    front,
                    id,
                    Err(anyhow::anyhow!(super::lifecycle::program_refused(reason))),
                );
            }
        }
        let Some(engine) = self.engine.as_ref() else {
            self.end_program_update();
            return self.operated(front, id, Err(starting()));
        };
        let binding = Arc::clone(&engine.execution.binding);
        let schedulers = engine.inboxes();
        let probing = engine.observability.probing.clone();
        let store = Arc::clone(&self.telemetry.store);
        let egress: Arc<dyn registry::Egress> =
            Arc::clone(&self.links.egress_relay) as Arc<dyn registry::Egress>;
        let router = Arc::clone(&self.services.router);
        let pooled = self.services.handlers.idle();
        let chat = Arc::clone(&self.services.chat);
        let serving = (
            Arc::clone(&self.generations.options.builtins),
            self.generations.options.package.clone(),
        );
        let target = (
            proto::config::Package {
                directory: req.builtins,
                digest: req.builtins_digest,
                kernels: proto::config::Package::kernels_of(req.builtins_kernels),
            },
            req.directory.map(|directory| proto::config::Package {
                directory,
                digest: req.digest,
                kernels: proto::config::Package::kernels_of(req.kernels),
            }),
        );
        let handed = (
            req.built_builtins.map(crate::modules::Built::from),
            req.built.map(crate::modules::Built::from),
        );

        // The program a swap replaced, kept ready since: it swaps at the next step, nothing
        // built, compared or instantiated. Any other program drops it.
        if let Some(kept) = self.generations.kept_program.take()
            && kept.target == target
        {
            return self.install_program(front, id, kept);
        }

        self.dispatch(FnJob::new(
            Lane::Detached("work"),
            move |_| -> Result<Program> {
                let installing = std::time::Instant::now();
                let builtins = crate::modules::installed(&target.0, handed.0.as_ref())?;
                let module = target
                    .1
                    .as_ref()
                    .map(|package| crate::modules::installed(package, handed.1.as_ref()))
                    .transpose()?;
                service::logging::phase("install", installing);
                let device_probes = |builtins, pkg| {
                    probing.as_ref().map_or_else(
                        || crate::probes::Probing::device_points(builtins, pkg, &store, &egress),
                        |probing| probing.device(builtins, pkg),
                    )
                };
                let alike = service::logging::timed("alike", || -> weights::Result<bool> {
                    if device_probes(&serving.0, serving.1.as_deref())
                        != device_probes(&target.0, target.1.as_ref())
                    {
                        return Ok(false);
                    }
                    crate::modules::computes_alike(
                        (&serving.0, serving.1.as_deref()),
                        (&target.0, target.1.as_ref()),
                    )
                })?;
                // Read the modules back after `computes_alike` so any on-demand slice digest is
                // carried in `Built` when handing the compiled module to sibling processes.
                let built = (
                    crate::modules::module(&target.0)
                        .map(|cached| crate::modules::Built::of(&cached))
                        .unwrap_or_else(|_| crate::modules::Built::of(&builtins)),
                    match (&target.1, &module) {
                        (Some(package), Some(loaded)) => Some(
                            crate::modules::module(package)
                                .map(|cached| crate::modules::Built::of(&cached))
                                .unwrap_or_else(|_| crate::modules::Built::of(loaded)),
                        ),
                        _ => None,
                    },
                );
                if !alike {
                    return Ok(Program::Generation(built));
                }

                // The target's host programs are instantiated, and so validated, before any
                // serving state changes: every scheduler's schedule, the router's registry and
                // the handlers the next calls take.
                let checking = std::time::Instant::now();
                if schedulers.is_empty() {
                    crate::scheduler::Scheduler::check_schedule(&builtins, module.as_ref())
                        .map_err(|fault| anyhow::anyhow!("the program's schedule: {fault}"))?;
                }
                let instances = Instances::prepare(
                    (&schedulers, &router, pooled),
                    (&target.0, target.1.as_ref()),
                    (&builtins, module.as_ref()),
                    (&store, &egress, probing.as_ref()),
                )?;
                chat.check_processor(&builtins, module.as_ref())
                    .map_err(|error| anyhow::anyhow!("the program's processor: {error}"))?;
                service::logging::phase("check", checking);
                service::logging::timed("peers", || {
                    binding.on_peers(&RankOperation::ServeProbes {
                        builtins: target.0.clone(),
                        package: target.1.clone(),
                        built: Box::new(built.clone()),
                    })
                })?;
                Ok(Program::Swap(Box::new(ProgramReady {
                    target: target.clone(),
                    schedule: (builtins, module),
                    built,
                    instances,
                })))
            },
            move |prepared, proc, _| match prepared {
                Ok(Program::Swap(program)) => proc.install_program(front, id, program),
                Ok(Program::Generation(built)) => {
                    proc.end_program_update();
                    proc.operated(front, id, Ok(Some(program_applied(false, built))));
                }
                Err(error) => {
                    proc.end_program_update();
                    proc.operated(front, id, Err(error));
                }
            },
        ));
    }

    /// `ReadAddedWeights`: the weights the model computed by `req`'s packages (the built-in
    /// packages and the deployment's) reads, on every rank of every host of the epoch, that the
    /// ranks do not serve (`WeightBinding::added_weights`), responding with `AddedWeights`. The
    /// daemon asks before it plans an update whose modules change: modules that read weights the
    /// epoch does not serve change its weights, which a new epoch loads beside the serving one.
    ///
    /// The modules are built off the control thread, as a program's are, and kept by their
    /// digest, so the update that follows finds them built; this process hands the peers the
    /// modules it built, so no peer builds them again. Every rank opens the model under the
    /// target's kernel sources, read by digest from its own host: the daemon has every host of
    /// the epoch hold the target's source and kernel sources before it asks.
    pub(in crate::process) fn read_added_weights(
        &mut self,
        front: usize,
        req: wire::ReadAddedWeights,
    ) {
        let id = req.id;
        let Some(engine) = self.engine.as_ref() else {
            return self.operated(front, id, Err(starting()));
        };
        let binding = Arc::clone(&engine.execution.binding);
        let builtins = proto::config::Package {
            directory: req.builtins,
            digest: req.builtins_digest,
            kernels: proto::config::Package::kernels_of(req.builtins_kernels),
        };
        let package = req.directory.map(|directory| proto::config::Package {
            directory,
            digest: req.digest,
            kernels: proto::config::Package::kernels_of(req.kernels),
        });
        self.dispatch(OperatedJob::new(
            Lane::Detached("work"),
            front,
            id,
            move |background| {
                let built = (
                    crate::modules::Built::of(&crate::modules::module(&builtins)?),
                    package
                        .as_ref()
                        .map(|package| {
                            crate::modules::module(package)
                                .map(|module| crate::modules::Built::of(&module))
                        })
                        .transpose()?,
                );
                let added =
                    binding.added_weights(background, (&builtins, package.as_ref()), &built)?;
                Ok(Some(wire::operated::Reports::AddedWeights(
                    wire::AddedWeights {
                        weights: added.weights,
                        bytes: added.bytes,
                        first: added.first,
                    },
                )))
            },
        ));
    }

    /// Prepares `replaced`, the program a swap just replaced, again beside serving, and keeps it
    /// once ready ([`EpochLoop::kept_program`]): a swap back to it then takes it at the next
    /// step. Its modules are this process's already, so nothing builds or compiles; its
    /// instances are new, as a swap to it would instantiate them.
    pub(in crate::process) fn keep_program(
        &mut self,
        replaced: (proto::config::Package, Option<proto::config::Package>),
    ) {
        let changes = self
            .step_control(EpochInput::BeginKeepProgram)
            .into_iter()
            .find_map(|out| match out {
                EpochOutput::KeepProgramToken { changes } => Some(changes),
                _ => None,
            })
            .unwrap_or(0);
        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        let schedulers = engine.inboxes();
        let probing = engine.observability.probing.clone();
        let store = Arc::clone(&self.telemetry.store);
        let egress: Arc<dyn registry::Egress> =
            Arc::clone(&self.links.egress_relay) as Arc<dyn registry::Egress>;
        let router = Arc::clone(&self.services.router);
        let pooled = self.services.handlers.idle();
        self.dispatch(FnJob::new(
            Lane::Detached("work"),
            move |_| {
                let kept = (|| -> Result<ProgramReady> {
                    let builtins = crate::modules::module(&replaced.0)?;
                    let module = replaced
                        .1
                        .as_ref()
                        .map(crate::modules::module)
                        .transpose()?;
                    let built = (
                        crate::modules::Built::of(&builtins),
                        module.as_ref().map(crate::modules::Built::of),
                    );
                    let instances = Instances::prepare(
                        (&schedulers, &router, pooled),
                        (&replaced.0, replaced.1.as_ref()),
                        (&builtins, module.as_ref()),
                        (&store, &egress, probing.as_ref()),
                    )?;
                    Ok(ProgramReady {
                        target: replaced,
                        schedule: (builtins, module),
                        built,
                        instances,
                    })
                })();
                match kept {
                    Ok(kept) => Some(Box::new(kept)),
                    Err(error) => {
                        tracing::warn!(
                            "the replaced program is not kept for a swap back: {error:#}"
                        );
                        None
                    }
                }
            },
            move |program, proc, _| {
                // A program kept is the swapped one's alternative only while nothing changed since.
                if proc.control.is_current_changes(changes) {
                    proc.generations.kept_program = program;
                }
            },
        ));
    }
}

/// The reply to `ApplyProgram`: whether the program `swapped`, and the modules it was of, the
/// built-in packages' and the deployment's.
pub(in crate::process) fn program_applied(
    swapped: bool,
    (builtins, package): (crate::modules::Built, Option<crate::modules::Built>),
) -> wire::operated::Reports {
    wire::operated::Reports::ProgramApplied(wire::ProgramApplied {
        swapped,
        builtins: Some(builtins.into()),
        package: package.map(Into::into),
    })
}
