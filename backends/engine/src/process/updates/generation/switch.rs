//! Generation schedule preparation, switching, trial commit/rollback, and resource reclamation.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;

use anyhow::{Context as _, Result, anyhow};
use crossbeam_channel::Sender;

use crate::batch::{Generations, Numerics};
use crate::executor::Route;
use crate::process::topology::binding::WeightBinding;
use crate::process::updates::epoch::{ask, at_boundary, every, stopped};
use crate::scheduler::{GraphLimits, Message};
use crate::worker::Worker;
use crate::worker::capture::Key;

use super::{ended, on_ranks};

/// The modules a generation's schedulers serve: the built-in packages' module of `builtins` and
/// the deployment's module of `package`, its root package (`None` for a deployment without one,
/// whose schedulers serve the built-in schedule), both built and registered once on one
/// registry, so that a module that does not build or whose `main` fails fails the preparation,
/// with serving untouched, rather than the switch.
///
/// # Errors
///
/// A build's failure, or a module's.
pub(crate) fn schedule(
    builtins: &proto::config::Package,
    package: Option<&proto::config::Package>,
) -> Result<(registry::Module, Option<registry::Module>)> {
    let built = crate::package::module(builtins).with_context(|| {
        format!(
            "building the built-in packages' module from {}",
            builtins.directory
        )
    })?;
    let module = package
        .map(|package| {
            crate::package::module(package).with_context(|| {
                format!(
                    "building the deployment's module from {}",
                    package.directory
                )
            })
        })
        .transpose()?;
    crate::scheduler::Scheduler::check_schedule(&built, module.as_ref())
        .map_err(|fault| anyhow!("the generation's schedule: {fault}"))?;
    Ok((built, module))
}

/// The buckets one switch job moves to the generation, at most: a switch waits for the
/// readiness of this many buckets on every rank, then hands them to every rank as one job.
const SWITCHED_TOGETHER: usize = 16;

/// Every scheduler's schedule of `schedule`, a generation's modules (its built-in packages'
/// module and its deployment's), instantiated beside serving over each scheduler's own records
/// ([`crate::scheduler::Preparation`]), in the schedulers' order: what a switch hands the schedulers,
/// so that taking it instantiates nothing on their threads ([`set_schedules`]).
///
/// # Errors
///
/// A scheduler that stopped, or a module whose `main` fails or registers what does not link.
pub(crate) fn prepare_schedules(
    schedulers: &[Sender<Message>],
    schedule: &(registry::Module, Option<registry::Module>),
) -> Result<Vec<crate::scheduler::Prepared>> {
    let preparations = ask(schedulers, Message::Prepare)?;
    service::fork_join(&preparations, |preparation| {
        preparation.prepare(schedule.0.clone(), schedule.1.clone())
    })
    .into_iter()
    .enumerate()
    .map(|(index, prepared)| {
        prepared.map_err(|fault| anyhow!("scheduler {index} refused the schedule: {fault}"))
    })
    .collect()
}

/// Hands every scheduler its schedule of `prepared` ([`prepare_schedules`]), which it serves
/// from its next step, and returns each scheduler's reply in the schedulers' order.
///
/// # Errors
///
/// A scheduler that stopped.
fn set_schedules(
    schedulers: &[Sender<Message>],
    prepared: Vec<crate::scheduler::Prepared>,
) -> Result<Vec<std::result::Result<(), crate::scheduler::Error>>> {
    let mut replies = Vec::with_capacity(schedulers.len());
    for (index, (inbox, prepared)) in schedulers.iter().zip(prepared).enumerate() {
        let (reply, replied) = crossbeam_channel::bounded(1);
        inbox
            .send(Message::SetSchedule(Box::new(prepared), reply))
            .map_err(|_| stopped(index))?;
        replies.push((index, replied));
    }
    replies
        .into_iter()
        .map(|(index, replied)| replied.recv().map_err(|_| stopped(index)))
        .collect()
}

/// Replaces every scheduler's serving schedule with its schedule of `prepared`
/// ([`prepare_schedules`]) at the scheduler's next step boundary (`Effect::Program`), rolling
/// back any scheduler that took it if another refuses it, and committing at once once every
/// scheduler took it.
///
/// No scheduler pauses: a scheduler takes its messages between two steps, so the schedule it
/// forms a step with is one whole schedule, the one before or the one after, and the switch
/// instantiates nothing on its thread. The schedulers of one process are independent of one
/// another (each forms the batches of its own requests), so each switches at its own next step.
///
/// # Errors
///
/// Any scheduler that refused the schedule or closed its inbox.
pub(crate) fn swap_schedule(
    schedulers: &[Sender<Message>],
    prepared: Vec<crate::scheduler::Prepared>,
) -> Result<()> {
    if schedulers.is_empty() {
        return Ok(());
    }
    let replies = service::logging::timed("swap", || set_schedules(schedulers, prepared))?;
    let took: Vec<Sender<Message>> = schedulers
        .iter()
        .zip(&replies)
        .filter(|(_, reply)| reply.is_ok())
        .map(|(inbox, _)| inbox.clone())
        .collect();
    if let Err(failure) = every(replies, "the program's schedule") {
        let back = ask(&took, Message::RollbackSchedule)
            .and_then(|replies| every(replies, "the previous schedule"));
        if let Err(error) = back {
            tracing::error!(%error, "a scheduler did not restore its previous schedule");
        }
        return Err(failure);
    }
    for inbox in schedulers {
        let _ = inbox.send(Message::CommitSchedule);
    }
    Ok(())
}

/// Switches every scheduler and every worker to generation `generation` (`Switch`), and returns
/// the switch of the buckets that goes on during the trial ([`Switching`]).
///
/// At one batch boundary every scheduler serves `schedule`, the generation's modules, keeping the
/// ones it replaces, and the batches formed from there on carry `generation` as their schedule
/// and kernel stamps (`served`). When the generation changes kernels on this process's workers,
/// the hottest group of the buckets it captures again then switches to its new graphs as soon
/// as every rank of every group installed it (`Worker::ready`, through `route`, the peers' ranks
/// included): the first worker's capture thread takes the buckets the most replayed first, and a
/// group is a few buckets that every rank takes between the same two batches
/// (`Route::switch_buckets`). The workers then switch to the generation whole at one boundary:
/// their eager forwards launch its kernels, every bucket it keeps the graph of and every bucket
/// switched serves from it, and its trial begins. The other groups switch during the trial, each
/// as every rank installed it ([`Switching`]); the kept generation serves them until then.
///
/// A generation of other graph options switches whole ([`switch_whole`]): `limits` are its
/// schedulers' limits and the serving ones, which a failed switch restores.
///
/// `numerics` are what the kept generation's kernels and the generation's compute with. From
/// the boundary the stamps move at, every scheduler keys the blocks of its batches by the
/// trial's numerics ([`Numerics::trial`]): a batch of the trial replays either generation's
/// graphs, and its blocks are found by no request of either generation alone, so a rollback
/// finds none of them ([`rollback`]) and neither does the generation once it committed
/// ([`commit`]).
///
/// # Errors
///
/// A device that did not switch or whose capture failed, or a scheduler that refused the
/// schedule: the switch is rolled back, so every scheduler serves its previous schedule and every
/// worker the generation that served (the prepared one is given back), and the stamps and the
/// numerics are the previous generation's.
#[expect(
    clippy::too_many_arguments,
    reason = "a switch moves the schedulers, the ranks, the stamps, the schedule, the limits and \
              the numerics together at one boundary"
)]
pub(crate) fn switch(
    schedulers: &[Sender<Message>],
    route: Option<&Arc<Route>>,
    workers: &[Arc<Worker>],
    served: &Generations,
    (generation, failed): (u64, Failed),
    schedule: &(registry::Module, Option<registry::Module>),
    limits: Option<(&Arc<GraphLimits>, &Arc<GraphLimits>)>,
    (kept_numerics, numerics): (Numerics, Numerics),
) -> Result<Option<Switching>> {
    let ranks = route.map(Arc::as_ref);
    let trial = Numerics::trial(kept_numerics, numerics);
    if let Some(limits) = limits {
        return switch_whole(
            schedulers,
            ranks,
            workers,
            served,
            (generation, schedule),
            limits,
            (kept_numerics, trial),
        )
        .map(|()| None);
    }
    let kept = served.schedule();
    // The schedules are instantiated beside serving; the boundary only hands them over.
    let set = prepare_schedules(schedulers, schedule).and_then(|prepared| {
        at_boundary(schedulers, || {
            let replies = set_schedules(schedulers, prepared)?;
            let took: Vec<Sender<Message>> = schedulers
                .iter()
                .zip(&replies)
                .filter(|(_, reply)| reply.is_ok())
                .map(|(inbox, _)| inbox.clone())
                .collect();

            // A scheduler that refuses the schedule, or that stopped before it took the trial's
            // numerics, serves its own, and so do the others.
            let taken =
                every(replies, "the generation's schedule").and_then(|()| renumber(schedulers, trial));
            if let Err(failure) = taken {
                let back = renumber(schedulers, kept_numerics).and_then(|()| {
                    ask(&took, Message::RollbackSchedule)
                        .and_then(|replies| every(replies, "the previous schedule"))
                });
                if let Err(error) = back {
                    tracing::error!(%error, generation, "a scheduler did not serve its schedule again");
                }
                return Err(failure);
            }

            served.set_schedule(generation);
            served.set_kernels(generation);
            Ok(())
        })
    });
    if let Err(failure) = set {
        // The prepared generation is given back on every rank, which none switched to.
        let rolled = ended(
            on_ranks(ranks, |route| route.rollback(generation)),
            &format!("rolling generation {generation} back"),
        );
        if let Err(error) = rolled {
            tracing::error!(%error, generation, "a device did not give the generation back");
        }
        return Err(failure.context(format!("switching to generation {generation}")));
    }

    // The kernels follow, the hottest group then whole; a failure there returns every scheduler
    // and every rank to what served before the switch.
    let kernels = switch_kernels(route, workers, (generation, failed));
    match kernels {
        Ok(switching) => Ok(switching),
        Err(failure) => {
            let back = at_boundary(schedulers, || {
                let devices = ended(
                    on_ranks(ranks, |route| route.rollback(generation)),
                    &format!("rolling generation {generation} back"),
                );
                served.set_schedule(kept);
                served.set_kernels(kept);
                let renumbered = renumber(schedulers, kept_numerics);
                let schedules = ask(schedulers, Message::RollbackSchedule)
                    .and_then(|replies| every(replies, "the previous schedule"));
                devices.and(renumbered).and(schedules)
            });
            if let Err(error) = back {
                tracing::error!(%error, generation, "a switch that failed was not rolled back");
            }
            Err(failure.context(format!("switching to generation {generation}")))
        }
    }
}

/// [`switch`] of a generation of other graph options, whose runners' shapes switch whole: once
/// every rank installed every bucket of the generation, every scheduler takes the schedule at one
/// batch boundary, every rank switches to the generation whole, its shapes included, and
/// the batches formed from there on carry `generation` as their stamps, fit `next`, the
/// generation's limits ([`Message::SetGraphs`]), and key their blocks by `trial`, the trial's
/// numerics ([`Message::Numerics`]). The trial begins with the boundary's end.
///
/// # Errors
///
/// As [`switch`]: a rank that did not prepare or switch, or a scheduler that refused the schedule,
/// rolls the switch back, every scheduler serving its previous schedule within `kept`, the
/// serving limits, under `kept_numerics`, and every rank the generation and the shapes that
/// served.
fn switch_whole(
    schedulers: &[Sender<Message>],
    route: Option<&Route>,
    workers: &[Arc<Worker>],
    served: &Generations,
    (generation, schedule): (u64, &(registry::Module, Option<registry::Module>)),
    (next, kept): (&Arc<GraphLimits>, &Arc<GraphLimits>),
    (kept_numerics, trial): (Numerics, Numerics),
) -> Result<()> {
    let kept_generation = served.schedule();
    let give_back = || {
        let rolled = ended(
            on_ranks(route, |route| route.rollback(generation)),
            &format!("rolling generation {generation} back"),
        );
        if let Err(error) = rolled {
            tracing::error!(%error, generation, "a device did not give the generation back");
        }
    };

    // Wait only for the foreground hot bucket set (already awaited by `ready_first` before
    // `Prepared`) so switching does not block behind cold buckets continuing in the background;
    // any cold bucket needed before background capture reaches it is captured on demand.
    let ready = match route {
        Some(route) => match switch_groups(workers, generation) {
            Some((groups, before)) => {
                let what = format!("capturing the hot buckets of generation {generation}");
                groups[..before].iter().try_for_each(|group| {
                    ended(vec![route.ready(generation, Some(group.clone()))], &what)
                })
            }
            None => ended(
                vec![route.ready(generation, None)],
                &format!("capturing the buckets of generation {generation}"),
            ),
        },
        None => Ok(()),
    };
    if let Err(failure) = ready {
        give_back();
        return Err(failure.context(format!("switching to generation {generation}")));
    }

    // The schedules are instantiated beside serving; the boundary only hands them over.
    let prepared = match prepare_schedules(schedulers, schedule) {
        Ok(prepared) => prepared,
        Err(failure) => {
            give_back();
            return Err(failure.context(format!("switching to generation {generation}")));
        }
    };
    // The schedulers that took the generation's schedule: the ones a failed switch rolls back,
    // each once, from the one place below that gives the whole switch back. A scheduler keeps
    // one replaced schedule, so a second rollback of it finds none.
    let mut took: Vec<Sender<Message>> = Vec::new();
    let switched = at_boundary(schedulers, || {
        let replies = set_schedules(schedulers, prepared)?;
        took = schedulers
            .iter()
            .zip(&replies)
            .filter(|(_, reply)| reply.is_ok())
            .map(|(inbox, _)| inbox.clone())
            .collect();
        every(replies, "the generation's schedule")?;

        // Nothing is in flight: every rank's runners switch their shapes between the same two
        // batches, the last of the serving shapes and the first of the generation's. A rank
        // whose switch fails leaves its runners as they were (`Runner::switch_shape`), for the
        // rollback below.
        ended(
            on_ranks(route, |route| route.switch(generation)),
            &format!("switching to generation {generation}"),
        )?;
        served.set_schedule(generation);
        served.set_kernels(generation);
        renumber(schedulers, trial)?;
        ask(schedulers, |reply| {
            Message::SetGraphs(Arc::clone(next), reply)
        })
        .map(drop)
    });
    if let Err(failure) = switched {
        // Every rank gives the generation back, and every scheduler serves the kept stamps,
        // limits and numerics again, which setting twice leaves as they are; the schedules are
        // rolled back on the schedulers that took the generation's alone.
        let back = at_boundary(schedulers, || {
            give_back();
            served.set_schedule(kept_generation);
            served.set_kernels(kept_generation);
            let renumbered = renumber(schedulers, kept_numerics);
            let limits = ask(schedulers, |reply| {
                Message::SetGraphs(Arc::clone(kept), reply)
            });
            let schedules = ask(&took, Message::RollbackSchedule)
                .and_then(|replies| every(replies, "the previous schedule"));
            renumbered.and(limits.map(drop)).and(schedules)
        });
        if let Err(error) = back {
            tracing::error!(%error, generation, "a switch that failed was not rolled back");
        }
        return Err(failure.context(format!("switching to generation {generation}")));
    }
    Ok(())
}

/// The groups of buckets generation `generation` switches, in order: `groups[0]` holds the
/// compact foreground hot set (`fresh`, clamped to `1..=order.len()`), which switches before the
/// trial begins (`before = 1`), and the remaining cold buckets follow in chunks of
/// [`SWITCHED_TOGETHER`] during the trial. `None` when no worker of this process prepares the
/// generation.
fn switch_groups(workers: &[Arc<Worker>], generation: u64) -> Option<(Vec<Vec<Key>>, usize)> {
    let (order, foreground) = workers
        .iter()
        .find_map(|worker| worker.foreground(generation))?;
    if order.is_empty() {
        return Some((Vec::new(), 0));
    }
    let first = foreground.max(1).min(order.len());
    let mut groups = Vec::with_capacity(1 + order[first..].len().div_ceil(SWITCHED_TOGETHER));
    groups.push(order[..first].to_vec());
    groups.extend(
        order[first..]
            .chunks(SWITCHED_TOGETHER)
            .map(<[Key]>::to_vec),
    );
    Some((groups, 1))
}

/// Waits until every rank of `route` installed the groups of buckets generation `generation`
/// switches before its trial begins ([`switch_groups`]), each captured, and for a bucket the
/// serving generation replays instantiated, beside serving. Called at the end of a preparation,
/// so the generation is stated prepared only once its switch has nothing left to wait for: the
/// switch then moves those buckets at the next batch boundary, and their captures and
/// instantiations, whose driver calls contend with the serving thread's, never overlap it.
/// Nothing for a process with no route or no worker that prepares the generation.
///
/// # Errors
///
/// When a rank's capture of one of those buckets failed, or the generation was rolled back.
pub(crate) fn ready_first(
    route: Option<&Arc<Route>>,
    workers: &[Arc<Worker>],
    generation: u64,
) -> Result<()> {
    let (Some(route), Some((groups, before))) = (route, switch_groups(workers, generation)) else {
        return Ok(());
    };
    let what = format!("capturing the first buckets of generation {generation}");
    for group in &groups[..before] {
        ended(vec![route.ready(generation, Some(group.clone()))], &what)?;
    }
    Ok(())
}

/// The kernels' half of [`switch`]: the hottest group of buckets as every rank installed it, then
/// the generation whole, its trial beginning; the other groups switch on a thread of their own
/// ([`Switching`]). Nothing when no worker of this process prepared the generation, which then
/// changes no kernel.
fn switch_kernels(
    route: Option<&Arc<Route>>,
    workers: &[Arc<Worker>],
    (generation, failed): (u64, Failed),
) -> Result<Option<Switching>> {
    let Some(route) = route else {
        return Ok(None);
    };
    let Some((mut groups, before)) = switch_groups(workers, generation) else {
        return Ok(None);
    };

    // The preparation waited for these groups already ([`ready_first`]); a switch of a
    // preparation that did not wait (a peer's) waits here.
    let what = format!("switching the buckets of generation {generation}");
    for group in groups.drain(..before) {
        ended(vec![route.ready(generation, Some(group.clone()))], &what)?;
        ended(vec![route.switch_buckets(generation, group)], &what)?;
    }
    ended(
        vec![route.switch(generation)],
        &format!("switching to generation {generation}"),
    )?;
    Ok(Some(Switching::start(
        Arc::clone(route),
        (generation, failed),
        groups,
    )?))
}

/// What a switch of a trial's buckets that failed is told, with the failure's reason: the
/// engine rolls the trial back ([`Switching`]).
pub(crate) type Failed = Box<dyn FnOnce(String) + Send>;

/// The switch of a generation's buckets after its hottest group, which goes on during its trial
/// on a thread of its own ([`switch`]): each group switches as soon as every rank installed it,
/// then the thread waits until every rank installed every bucket the generation captures again,
/// a peer's and another group's included. The trial commits once it ended ([`commit`]), whose
/// job switches every bucket still held on any rank; a rollback stops it first ([`rollback`]).
/// Until a bucket switches, the kept generation serves it.
pub(crate) struct Switching {
    thread: Option<JoinHandle<Result<()>>>,
    stopped: Arc<AtomicBool>,
    generation: u64,
}

impl Switching {
    /// Starts switching `groups` of generation `generation` on every rank of `route`, in order;
    /// a failure that ends the switch before it was stopped is told to `failed`.
    ///
    /// # Errors
    ///
    /// When the thread cannot start.
    fn start(
        route: Arc<Route>,
        (generation, failed): (u64, Failed),
        groups: Vec<Vec<Key>>,
    ) -> Result<Self> {
        let stopped = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&stopped);
        let slot_ctx = crate::process::control::host::SlotContext::current();
        let thread = std::thread::Builder::new()
            .name(format!("switch-{generation}"))
            .spawn(move || {
                let _slot_guard = slot_ctx.enter();
                let what = format!("switching the buckets of generation {generation}");
                let switched = (|| {
                    for group in groups {
                        if stop.load(Ordering::Acquire) {
                            return Ok(());
                        }
                        ended(vec![route.ready(generation, Some(group.clone()))], &what)?;
                        if stop.load(Ordering::Acquire) {
                            return Ok(());
                        }
                        ended(vec![route.switch_buckets(generation, group)], &what)?;
                    }
                    if stop.load(Ordering::Acquire) {
                        return Ok(());
                    }
                    ended(vec![route.ready(generation, None)], &what)
                })();
                if let Err(error) = &switched
                    && !stop.load(Ordering::Acquire)
                {
                    tracing::warn!(generation, %error, "the trial's buckets did not switch");
                    failed(format!("{error:#}"));
                }
                switched
            })
            .context("starting the switch of a generation's buckets")?;
        Ok(Self {
            thread: Some(thread),
            stopped,
            generation,
        })
    }

    /// Waits until every group switched and every rank installed every bucket: what the commit
    /// begins with.
    ///
    /// # Errors
    ///
    /// The failure that ended the switch: a capture that failed on a rank, or a rank that did
    /// not switch.
    pub(crate) fn finish(mut self) -> Result<()> {
        match self.thread.take() {
            Some(thread) => thread.join().map_err(|_| {
                anyhow!(
                    "the switch of generation {}'s buckets panicked",
                    self.generation
                )
            })?,
            None => Ok(()),
        }
    }

    /// Switches no further group: what a rollback begins with. The group in flight, if any,
    /// ends once its rank's rollback fails its readiness, so the caller rolls the ranks back and
    /// then waits for the thread ([`Switching::finish`]).
    pub(crate) fn stop(&self) {
        self.stopped.store(true, Ordering::Release);
    }
}

impl Drop for Switching {
    fn drop(&mut self) {
        self.stopped.store(true, Ordering::Release);
        // A switch dropped without a commit or a rollback is the engine's end: its ranks close,
        // which ends every wait of the thread.
        drop(self.thread.take());
    }
}

/// Ends the trial of generation `generation` in its favour (`Commit`), once its buckets switched
/// ([`Switching::finish`]): every worker switches every bucket the generation still holds and
/// releases the generation it kept, behind the batches it holds and so after the kept
/// generation's last one,
/// the regions of the shapes the generation replaced are given back (`binding`), and every
/// scheduler drops the schedule it kept. Every batch replays the generation's graphs from here
/// on, so at one batch boundary every scheduler keys the blocks of its batches by `numerics`,
/// what the generation's kernels compute with, when the trial keyed them by its own
/// ([`Numerics::trial`]); `None` when the trial computed with the generation's numerics.
///
/// # Errors
///
/// A device that did not commit, a region that was not given back, or a scheduler that stopped.
pub(crate) fn commit(
    schedulers: &[Sender<Message>],
    route: Option<&Route>,
    (workers, binding): (&[Arc<Worker>], &WeightBinding),
    generation: u64,
    numerics: Option<Numerics>,
) -> Result<()> {
    // A generation that changed no kernel holds nothing on the ranks to commit. Every bucket it
    // captures again is installed on every rank before the commit (`Switching::finish`), so the
    // commit's job switches those still held and releases the kept generation behind them.
    if workers
        .iter()
        .any(|worker| worker.order(generation).is_some())
    {
        ended(
            on_ranks(route, |route| route.commit(generation)),
            &format!("committing generation {generation}"),
        )?;
    }
    binding
        .commit_regions(generation)
        .with_context(|| format!("giving back the regions generation {generation} replaced"))?;
    binding
        .commit_models(generation)
        .with_context(|| format!("releasing the weights generation {generation} replaced"))?;

    for (index, inbox) in schedulers.iter().enumerate() {
        inbox
            .send(Message::CommitSchedule)
            .map_err(|_| stopped(index))?;
    }
    if let Some(numerics) = numerics {
        at_boundary(schedulers, || renumber(schedulers, numerics))
            .with_context(|| format!("keying the blocks of generation {generation}"))?;
    }
    if let Err(error) = reclaim_at_boundary(schedulers, workers, binding) {
        tracing::warn!(generation, %error, "boundary reclamation after commit failed");
    }
    Ok(())
}

/// Ends the trial of generation `generation` against it (`Rollback`): at one batch boundary every
/// worker serves `kept`, the generation the trial kept, again and releases `generation`'s
/// graphs, the batches formed from here on carry `kept` and key their blocks by `numerics`, what
/// the kept generation's kernels compute with, and every scheduler serves the schedule it kept
/// again. No request keyed by the kept numerics finds a block the trial wrote, which the trial's
/// numerics keyed ([`switch`]).
///
/// A generation of other graph options rolls the runners' shapes back with it, and every
/// scheduler forms its batches within `limits`, the kept generation's, from the boundary on; the
/// regions the generation mapped are given back.
///
/// # Errors
///
/// A device that did not roll back, which has no consistent generation, so the epoch must end:
/// the generation's regions and models are then kept, as a device may still serve it, and go
/// with the epoch; a region or a model not given back; a scheduler that stopped or whose
/// previous schedule faults again. Each other part is done whatever another did.
pub(crate) fn rollback(
    schedulers: &[Sender<Message>],
    route: Option<&Route>,
    (workers, binding): (&[Arc<Worker>], &WeightBinding),
    served: &Generations,
    ((generation, kept), numerics): ((u64, u64), Numerics),
    limits: Option<&Arc<GraphLimits>>,
) -> Result<()> {
    at_boundary(schedulers, || {
        let devices = ended(
            on_ranks(route, |route| route.rollback(generation)),
            &format!("rolling generation {generation} back"),
        );
        served.set_kernels(kept);
        served.set_schedule(kept);
        let renumbered = renumber(schedulers, numerics);

        let shaped = match limits {
            Some(limits) => ask(schedulers, |reply| {
                Message::SetGraphs(Arc::clone(limits), reply)
            })
            .map(drop),
            None => Ok(()),
        };
        let schedules = ask(schedulers, Message::RollbackSchedule)
            .and_then(|replies| every(replies, "the previous schedule"));
        // A device that did not roll back may still serve the generation: its regions and
        // models stay until the epoch ends.
        let (regions, models) = match &devices {
            Ok(()) => give_back(binding, generation),
            Err(_) => (Ok(()), Ok(())),
        };
        if devices.is_ok()
            && let Err(error) = reclaim_inside_boundary(workers, binding)
        {
            tracing::warn!(generation, %error, "boundary reclamation after rollback failed");
        }
        devices
            .and(renumbered)
            .and(shaped)
            .and(schedules)
            .and(regions)
            .and(models)
    })
}

/// Has every scheduler key the blocks of the batches it forms from here on by `numerics`
/// (`Message::Numerics`), within a boundary of every scheduler that its caller holds.
///
/// # Errors
///
/// A scheduler that stopped.
fn renumber(schedulers: &[Sender<Message>], numerics: Numerics) -> Result<()> {
    ask(schedulers, |reply| Message::Numerics(numerics, reply)).map(drop)
}

/// Reclaims what superseded generations left on this process's workers: retired page-locked
/// buffers, unreferenced GPU module images ([`Compiler::reclaim_unused_images`]), package modules
/// no generation holds any more (`crate::modules::release_unused_modules`), deferred CUDA graph
/// and buffer releases (`platform::reclaim::flush()`) and unused CUDA graph memory pools
/// (`cuDeviceGraphMemTrim`), and the host memory the released graphs' driver allocations leave
/// free in the C heap's capture arena (`crate::heap::release`, on a thread of its own).
///
/// Unreferenced images are kept for a re-attach within a count, and only while the process holds
/// no more device memory beside its pools and storages than its ranks reserved as their warm
/// process in each GPU's quota (`WeightBinding::exceeding_reservation`, measured once the
/// deferred releases are flushed): a process that holds more unloads every unreferenced image,
/// which frees what their code and what a native module allocated for itself took. The warm
/// figure stays their budget, because the process's reservation follows what it measures: kept
/// images are charged in the quota with the rest of the process, and a budget of the charged
/// figure would keep every image a generation left and shrink the KV cache by each.
///
/// Last, the process's `StorageTag::Process` in each GPU's quota is set to what it measures once all of
/// that is released and trimmed, with the growth part of the standing update room the next
/// generation takes (`WeightBinding::settle_process`): it falls by what the superseded
/// generation's storages took past that room, which a generation's preparation charged
/// (`crate::process::operations::charge_process`), and the KV cache grows into it at the update's
/// end.
///
/// Caller invariant: invoked only while every scheduler is paused at a quiescent batch boundary so
/// zero NCCL collectives are in flight on any rank (local or peer).
///
/// [`Compiler::reclaim_unused_images`]: crate::modules::kernels::Compiler::reclaim_unused_images
pub(crate) fn reclaim_local(workers: &[Arc<Worker>], binding: &WeightBinding) -> Result<()> {
    let mut drained_buffers = 0_usize;
    for worker in workers {
        drained_buffers += worker.call("reclaiming retired page-locked buffers", |runners| {
            Ok(runners
                .iter_mut()
                .map(|runner| runner.drain_retired())
                .sum::<usize>())
        })?;
    }
    let compiler = crate::modules::kernels::compiler();
    let mut unloaded_images = compiler.map_or(0, |compiler| compiler.reclaim_unused_images(false));

    // The package modules (wasm) of the superseded generations: their schedulers, handlers and
    // runtimes released them before this boundary.
    let released_modules = crate::modules::release_unused_modules();

    // Always flush deferred `cuGraphExecDestroy` / `cuGraphDestroy` / `cuMemFree` / `cuMemFreeHost`
    // / `cuLibraryUnload` queued during generation commit or rollback, then trim each device's
    // CUDA graph memory pool so superseded generations do not retain device memory across
    // consecutive hot-updates.
    platform::reclaim::flush()
        .context("flushing deferred CUDA releases at quiescent generation boundary")?;

    // What the process holds past its warm reservation once the superseded generations'
    // releases ran: an unreferenced image is kept for a re-attach only within the warm figure.
    // The process is measured here only when there is such an image to unload.
    if let Some(compiler) = compiler.filter(|compiler| compiler.holds_unused_images()) {
        let exceeded = match binding.exceeding_reservation() {
            Ok(exceeding) => {
                for (device, process, reserved) in &exceeding {
                    tracing::info!(
                        device = device.0,
                        process,
                        reserved,
                        "the process holds more device memory than its warm process reserved \
                         in the GPU's quota: its unreferenced module images are unloaded"
                    );
                }
                !exceeding.is_empty()
            }
            Err(error) => {
                // Without the figure the process is not known to fit its reservation.
                tracing::warn!(
                    %error,
                    "the process's device memory could not be measured: its unreferenced module \
                     images are unloaded"
                );
                true
            }
        };
        if exceeded {
            let unloaded = compiler.reclaim_unused_images(true);
            if unloaded > 0 {
                unloaded_images += unloaded;
                platform::reclaim::flush()
                    .context("flushing the unloads of unreferenced module images")?;
            }
        }
    }

    let mut seen_devices = BTreeSet::new();
    for worker in workers {
        let Some(device) = worker.device() else {
            continue;
        };
        if !seen_devices.insert(device) {
            continue;
        }
        let before_graph = device.graph_memory_bytes().ok();
        if let Err(error) = device.trim_graph_memory() {
            tracing::warn!(%device, %error, "trimming CUDA graph memory pool at generation boundary failed");
        }
        let after_graph = device.graph_memory_bytes().ok();
        tracing::info!(
            %device,
            drained_buffers,
            unloaded_images,
            released_modules,
            graph_used_before = before_graph.map(|(u, _)| u),
            graph_reserved_before = before_graph.map(|(_, r)| r),
            graph_used_after = after_graph.map(|(u, _)| u),
            graph_reserved_after = after_graph.map(|(_, r)| r),
            "reclaimed deferred CUDA resources and trimmed graph memory at batch boundary"
        );
    }

    // Flush any deferred releases created by graph trimming before measuring and settling exact
    // `Item::Process` bytes inside each device's exclusive measurement window.
    let _ = platform::reclaim::flush();

    // The driver's host memory of the superseded generations' graphs, freed by the flush above,
    // lies in the capture arena: it goes back to the system off this thread, so the boundary's
    // pause does not wait for it, and off every serving thread, which never allocates there.
    crate::heap::release();

    // What the process holds is final for this boundary once the graph memory is trimmed: its
    // reservation follows the exact NVML reading inside each device's measurement window.
    binding
        .settle_process()
        .context("setting the process's reservation to what it holds once released")
}

/// Runs [`reclaim_local`] and peer reclamation (`DataOperation::Reclaim`) inside an already-held
/// quiescent batch boundary.
fn reclaim_inside_boundary(workers: &[Arc<Worker>], binding: &WeightBinding) -> Result<()> {
    if !binding.has_peers() {
        return reclaim_local(workers, binding);
    }
    let slot_ctx = crate::process::control::host::SlotContext::current();
    std::thread::scope(|scope| {
        let peers = slot_ctx.spawn_scoped(scope, || {
            binding.reclaim_peers().map_err(anyhow::Error::from)
        });
        let local = reclaim_local(workers, binding);
        let peers = peers
            .join()
            .map_err(|_| anyhow!("reclaiming peer buffers and images panicked"))?;
        peers?;
        local
    })
}

/// Pauses schedulers at a quiescent batch boundary to flush deferred CUDA releases (dropped
/// graphs, shapes, and buffers), evict unused GPU module images, trim CUDA graph memory pools,
/// and drain retired page-locked buffers across local and peer ranks.
pub(crate) fn reclaim_at_boundary(
    schedulers: &[Sender<Message>],
    workers: &[Arc<Worker>],
    binding: &WeightBinding,
) -> Result<()> {
    if schedulers.is_empty() {
        return Ok(());
    }
    at_boundary(schedulers, || reclaim_inside_boundary(workers, binding))
}

/// Gives back what was prepared of generation `generation`, which never served (a `Rollback`
/// before the switch, or a preparation that failed or was abandoned): every worker releases the generation's graphs, its runners' shapes and
/// the kernels only they held, and `binding` the regions the shapes mapped. The policy was only
/// tried, and nothing of it is held.
///
/// # Errors
///
/// A device that did not release the generation, which keeps its regions and models until the
/// epoch ends, or a region that was not given back.
pub(crate) fn discard(
    workers: &[Arc<Worker>],
    binding: &WeightBinding,
    generation: u64,
) -> Result<()> {
    let released = ended(
        workers
            .iter()
            .map(|worker| worker.rollback(generation))
            .collect(),
        &format!("discarding generation {generation}"),
    );
    // A device that did not release the generation may still hold its shapes: its regions and
    // models stay until the epoch ends.
    let (regions, models) = match &released {
        Ok(()) => give_back(binding, generation),
        Err(_) => (Ok(()), Ok(())),
    };
    released.and(regions).and(models)
}

/// Gives back the regions and the models of generation `generation`, which no device serves or
/// holds any longer: each whatever the other did.
fn give_back(binding: &WeightBinding, generation: u64) -> (Result<()>, Result<()>) {
    let regions = binding
        .release_regions(generation)
        .with_context(|| format!("giving back the regions of generation {generation}"));
    let models = binding
        .release_models(generation)
        .with_context(|| format!("giving back the models of generation {generation}"));
    (regions, models)
}
