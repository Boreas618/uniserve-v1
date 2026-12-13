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
use crate::process::updates::epoch::{ask, at_boundary, at_halt, every, receive, stopped};
use crate::scheduler::{GraphLimits, Message};
use crate::worker::Worker;
use crate::worker::capture::Key;

use super::{ended, on_ranks};
use platform::Background;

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
/// If the epoch is cancelled or a scheduler stops, every scheduler that
/// received the switch is told to roll it back before the boundary resumes.
fn set_schedules(
    schedulers: &[Sender<Message>],
    prepared: Vec<crate::scheduler::Prepared>,
) -> Result<Vec<std::result::Result<(), crate::scheduler::Error>>> {
    let mut pending = Vec::with_capacity(schedulers.len());
    let switched = (|| {
        for (index, (inbox, prepared)) in schedulers.iter().zip(prepared).enumerate() {
            let (reply, replied) = crossbeam_channel::bounded(1);
            inbox
                .send(Message::SetSchedule(Box::new(prepared), reply))
                .map_err(|_| stopped(index))?;
            pending.push(replied);
        }
        pending
            .iter()
            .enumerate()
            .map(|(index, replied)| receive(replied.clone())?.ok_or_else(|| stopped(index)))
            .collect::<Result<Vec<_>>>()
    })();
    if switched.is_err() {
        // A missing reply cannot tell us whether this scheduler switched.
        // FIFO order puts rollback after its switch and before any Resume.
        // A closed inbox must not prevent rollback on the other schedulers.
        for inbox in &schedulers[..pending.len()] {
            let (reply, _) = crossbeam_channel::bounded(1);
            let _ = inbox.send(Message::RollbackSchedule(reply));
        }
    }
    switched
}

/// Replaces every scheduler's serving schedule with its schedule of `prepared`
/// ([`prepare_schedules`]) at the scheduler's next step boundary (`UpdateKind::Program`), rolling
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
/// A generation whose runners compute it in shapes of their own (`kernels`) switches whole
/// ([`switch_whole`]): a shape serves every bucket from its own graphs once its runner switched
/// to it, so no bucket of it is left to switch during the trial. `limits` are its schedulers'
/// limits and the serving ones, which a failed switch restores; `None` for a generation the
/// runners compute in the serving shapes.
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
            let taken = every(replies, "the generation's schedule")
                .and_then(|()| renumber(schedulers, trial, false));
            if let Err(failure) = taken {
                let back = ask(&took, Message::RollbackSchedule)
                    .and_then(|replies| every(replies, "the previous schedule"))
                    .and_then(|()| renumber(schedulers, kept_numerics, false));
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
                let schedules = ask(schedulers, Message::RollbackSchedule)
                    .and_then(|replies| every(replies, "the previous schedule"));
                let renumbered = renumber(schedulers, kept_numerics, true);
                devices.and(schedules).and(renumbered)
            });
            if let Err(error) = back {
                tracing::error!(%error, generation, "a switch that failed was not rolled back");
            }
            Err(failure.context(format!("switching to generation {generation}")))
        }
    }
}

/// [`switch`] of a generation whose runners compute it in shapes of their own, which switch
/// whole: once every rank installed the hottest buckets of the generation, every scheduler takes
/// the schedule at one batch boundary, every rank switches to the generation whole, its shapes
/// included, and the batches formed from there on carry `generation` as their stamps, fit `next`,
/// the generation's limits ([`Message::SetGraphs`]), and key their blocks by `trial`, the trial's
/// numerics ([`Message::Numerics`]). The trial begins with the boundary's end.
///
/// The shapes serve other functions than the ones they replace, and a batch names a function of
/// the ranks as its scheduler knew them, so the boundary is one at which the schedulers submit
/// nothing at all ([`at_halt`]): the batch that carries out a group's pending moves waits for the
/// boundary's end too, and is formed within the generation's limits.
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
    // Keep the entire switch and any failure rollback inside the same boundary, at which no
    // scheduler submits a batch, so no batch is formed against a half-switched rank/scheduler
    // state and none resumes against one.
    let mut entered_boundary = false;
    let switched = at_halt(schedulers, || {
        entered_boundary = true;
        // The schedulers that took the generation's schedule: the ones a failed switch rolls back,
        // each once, from the rollback block below. A scheduler keeps one replaced schedule, so a
        // second rollback of it finds none.
        let mut took: Vec<Sender<Message>> = Vec::new();
        let mut ranks_switched = false;
        let mut renumbered_trial = false;
        let mut limits_set = false;
        let outcome = (|| -> Result<()> {
            let replies = set_schedules(schedulers, prepared)?;
            took = schedulers
                .iter()
                .zip(&replies)
                .filter(|(_, reply)| reply.is_ok())
                .map(|(inbox, _)| inbox.clone())
                .collect();
            every(replies, "the generation's schedule")?;

            // Nothing is in flight and nothing is submitted: every rank's runners switch their
            // shapes between the same two batches, the last of the serving shapes and the first of
            // the generation's. A rank whose switch fails leaves its runners as they were
            // (`Runner::switch_shape`), for the rollback below.
            ranks_switched = true;
            ended(
                on_ranks(route, |route| route.switch(generation)),
                &format!("switching to generation {generation}"),
            )?;
            served.set_schedule(generation);
            served.set_kernels(generation);
            renumbered_trial = true;
            renumber(schedulers, trial, false)?;
            limits_set = true;
            ask(schedulers, |reply| {
                Message::SetGraphs(Arc::clone(next), reply)
            })
            .map(drop)
        })();
        if let Err(failure) = outcome {
            // Every rank gives the generation back and every scheduler returns to the kept stamps,
            // limits, schedule, and numerics while still paused inside this boundary, before
            // `at_boundary` sends `Resume`. Passing `ranks_switched` to `renumber` matches
            // `switch`'s preemption contract once `route.switch` was invoked.
            give_back();
            served.set_schedule(kept_generation);
            served.set_kernels(kept_generation);
            let schedules = ask(&took, Message::RollbackSchedule)
                .and_then(|replies| every(replies, "the previous schedule"));
            let renumbered = if renumbered_trial || ranks_switched {
                renumber(schedulers, kept_numerics, ranks_switched)
            } else {
                Ok(())
            };
            let limits = if limits_set {
                ask(schedulers, |reply| {
                    Message::SetGraphs(Arc::clone(kept), reply)
                })
                .map(drop)
            } else {
                Ok(())
            };
            if let Err(error) = schedules.and(renumbered).and(limits) {
                tracing::error!(%error, generation, "a switch that failed was not rolled back");
            }
            return Err(failure);
        }
        Ok(())
    });
    if let Err(failure) = switched {
        if !entered_boundary {
            give_back();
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
        let slot_ctx = crate::process::control::host::EpochContext::current();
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
    background: &Background,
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
        .commit_regions(background, generation)
        .with_context(|| format!("giving back the regions generation {generation} replaced"))?;
    binding
        .commit_models(background, generation)
        .with_context(|| format!("releasing the weights generation {generation} replaced"))?;

    let commit_schedules = || -> Result<()> {
        for (index, inbox) in schedulers.iter().enumerate() {
            inbox
                .send(Message::CommitSchedule)
                .map_err(|_| stopped(index))?;
        }
        Ok(())
    };
    if let Some(numerics) = numerics {
        // Drain every in-flight trial batch while `publishing == false`, switch
        // `Contexts::computation` off `Numerics::trial` to the committed `numerics`, and only
        // then re-enable publication (`Message::CommitSchedule`) inside the same quiescent
        // boundary before `at_boundary` sends `Resume`.
        at_boundary(schedulers, || {
            renumber(schedulers, numerics, false)?;
            commit_schedules()
        })
        .with_context(|| format!("keying the blocks of generation {generation}"))?;
    } else {
        commit_schedules()?;
    }
    if let Err(error) = reclaim_at_boundary(background, schedulers, workers, binding) {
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
/// regions the generation mapped are given back. When `untrusted` is true, running requests are
/// preempted and resumed from pre-trial trusted blocks even if `numerics` is unchanged. Its
/// boundary is one at which the schedulers submit nothing at all, as its switch's is
/// ([`switch_whole`]).
///
/// # Errors
///
/// A device that did not roll back, which has no consistent generation, so the epoch must end:
/// the generation's regions and models are then kept, as a device may still serve it, and go
/// with the epoch; a region or a model not given back; a scheduler that stopped or whose
/// previous schedule faults again. Each other part is done whatever another did.
pub(crate) fn rollback(
    background: &Background,
    schedulers: &[Sender<Message>],
    route: Option<&Route>,
    (workers, binding): (&[Arc<Worker>], &WeightBinding),
    served: &Generations,
    (generation, untrusted): (u64, bool),
    (kept, numerics, limits): (u64, Numerics, Option<&Arc<GraphLimits>>),
) -> Result<()> {
    let back = || {
        let devices = ended(
            on_ranks(route, |route| route.rollback(generation)),
            &format!("rolling generation {generation} back"),
        );
        served.set_kernels(kept);
        served.set_schedule(kept);
        // Restore the kept schedule and re-enable publication before `renumber` preempts and
        // resumes running requests so resumed traffic executes under the kept schedule with
        // publishing active.
        let schedules = ask(schedulers, Message::RollbackSchedule)
            .and_then(|replies| every(replies, "the previous schedule"));
        let renumbered = renumber(schedulers, numerics, untrusted);

        let shaped = match limits {
            Some(limits) => ask(schedulers, |reply| {
                Message::SetGraphs(Arc::clone(limits), reply)
            })
            .map(drop),
            None => Ok(()),
        };
        // A device that did not roll back may still serve the generation: its regions and
        // models stay until the epoch ends.
        let (regions, models) = match &devices {
            Ok(()) => give_back(background, binding, generation),
            Err(_) => (Ok(()), Ok(())),
        };
        if devices.is_ok()
            && let Err(error) = reclaim_inside_boundary(background, workers, binding)
        {
            tracing::warn!(generation, %error, "boundary reclamation after rollback failed");
        }
        devices
            .and(schedules)
            .and(renumbered)
            .and(shaped)
            .and(regions)
            .and(models)
    };

    // The shapes the ranks serve again serve other functions than the generation's.
    match limits {
        Some(_) => at_halt(schedulers, back),
        None => at_boundary(schedulers, back),
    }
}

/// Has every scheduler key the blocks of the batches it forms from here on by `numerics`
/// (`Message::Numerics`), within a boundary of every scheduler that its caller holds. When
/// `force_preempt` is true (an untrusted rollback), running requests are preempted and resumed
/// from pre-trial trusted blocks even if `numerics` is unchanged.
///
/// # Errors
///
/// A scheduler that stopped.
fn renumber(schedulers: &[Sender<Message>], numerics: Numerics, force_preempt: bool) -> Result<()> {
    ask(schedulers, |reply| {
        Message::Numerics(numerics, force_preempt, reply)
    })
    .map(drop)
}

/// Maximum unreferenced GPU module images unloaded inside one quiescent boundary pause so
/// cross-epoch image accumulation never introduces a tens-of-milliseconds serving stall.
const MAX_BOUNDARY_IMAGE_UNLOADS: usize = 8;

/// Checks whether the process exceeds its warm NVML reservation on any bound device.
fn check_exceeding_reservation(binding: &WeightBinding) -> bool {
    match binding.exceeding_reservation() {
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
    }
}

/// Unique worker devices whose CUDA graph memory pool currently holds non-zero reserved bytes.
fn devices_with_reserved_graph_memory(
    workers: &[Arc<Worker>],
) -> Vec<(platform::DeviceId, (u64, u64))> {
    let mut seen = BTreeSet::new();
    let mut to_trim = Vec::new();
    for worker in workers {
        let Some(device) = worker.device() else {
            continue;
        };
        if !seen.insert(device) {
            continue;
        }
        match device.graph_memory_bytes() {
            Ok((used, reserved)) if reserved > 0 => to_trim.push((device, (used, reserved))),
            Ok(_) => {}
            Err(_) => to_trim.push((device, (0, 0))),
        }
    }
    to_trim
}

/// Reclaims what superseded generations left on this process's workers: unreferenced GPU module
/// images ([`Compiler::reclaim_unused_images`]), package modules no generation holds any more
/// (`crate::modules::release_unused_modules`), deferred CUDA graph and buffer releases
/// (`platform::reclaim::flush()`) and unused CUDA graph memory pools (`cuDeviceGraphMemTrim`), and
/// the host memory the released graphs' driver allocations leave free in the C heap's capture arena
/// (`crate::heap::release`, on a thread of its own).
///
/// Caller invariant: invoked only while every scheduler is paused at a quiescent batch boundary so
/// zero NCCL collectives are in flight on any rank (local or peer).
///
/// [`Compiler::reclaim_unused_images`]: crate::modules::kernels::Compiler::reclaim_unused_images
pub(crate) fn reclaim_local(
    background: &Background,
    workers: &[Arc<Worker>],
    binding: &WeightBinding,
) -> Result<()> {
    let compiler = crate::modules::kernels::compiler();
    let mut unloaded_images = compiler.map_or(0, |compiler| {
        compiler.reclaim_unused_images(false, Some(MAX_BOUNDARY_IMAGE_UNLOADS))
    });

    // The package modules (wasm) of the superseded generations: their schedulers, handlers and
    // runtimes released them before this boundary.
    let released_modules = crate::modules::release_unused_modules();

    // Flush deferred `cuGraphExecDestroy` / `cuGraphDestroy` / `cuMemFree` / `cuLibraryUnload`
    // queued during generation commit or rollback before checking NVML.
    platform::reclaim::flush(background)
        .context("flushing deferred CUDA releases at quiescent generation boundary")?;

    if let Some(compiler) = compiler.filter(|compiler| compiler.holds_unused_images())
        && check_exceeding_reservation(binding)
    {
        let unloaded = compiler.reclaim_unused_images(true, None);
        if unloaded > 0 {
            unloaded_images += unloaded;
            platform::reclaim::flush(background)
                .context("flushing the unloads of unreferenced module images")?;
        }
    }

    let mut seen_devices = BTreeSet::new();
    let mut trimmed_any = false;
    for worker in workers {
        let Some(device) = worker.device() else {
            continue;
        };
        if !seen_devices.insert(device) {
            continue;
        }
        let before_graph = device.graph_memory_bytes().ok();
        let should_trim = before_graph.is_none_or(|(_, reserved)| reserved > 0);
        if should_trim {
            trimmed_any = true;
            if let Err(error) = device.trim_graph_memory(background) {
                tracing::warn!(%device, %error, "trimming CUDA graph memory pool at generation boundary failed");
            }
        }
        let after_graph = if should_trim {
            device.graph_memory_bytes().ok()
        } else {
            before_graph
        };
        tracing::info!(
            %device,
            unloaded_images,
            released_modules,
            graph_used_before = before_graph.map(|(u, _)| u),
            graph_reserved_before = before_graph.map(|(_, r)| r),
            graph_used_after = after_graph.map(|(u, _)| u),
            graph_reserved_after = after_graph.map(|(_, r)| r),
            "reclaimed deferred CUDA resources and trimmed graph memory at batch boundary"
        );
    }

    if trimmed_any {
        let _ = platform::reclaim::flush(background);
    }

    crate::heap::release();

    binding
        .settle_process(background)
        .context("setting the process's reservation to what it holds once released")
}

/// Runs the strictly quiescent subset of local reclamation inside `at_boundary`: unloads at most
/// `MAX_BOUNDARY_IMAGE_UNLOADS` GPU module images, trims only devices with non-zero reserved graph
/// memory, and flushes only when a quiescent CUDA release actually ran.
fn reclaim_quiescent_local(
    background: &Background,
    devices_to_trim: &[(platform::DeviceId, (u64, u64))],
    exceeded: bool,
    released_modules: usize,
) -> Result<usize> {
    let compiler = crate::modules::kernels::compiler();
    let unloaded_images = compiler.map_or(0, |compiler| {
        compiler.reclaim_unused_images(exceeded, Some(MAX_BOUNDARY_IMAGE_UNLOADS))
    });
    if unloaded_images > 0 {
        platform::reclaim::flush(background)
            .context("flushing quiescent image unloads at generation boundary")?;
    }
    let mut trimmed_any = false;
    for &(device, (used_before, reserved_before)) in devices_to_trim {
        trimmed_any = true;
        if let Err(error) = device.trim_graph_memory(background) {
            tracing::warn!(%device, %error, "trimming CUDA graph memory pool at generation boundary failed");
        }
        let after_graph = device.graph_memory_bytes().ok();
        tracing::info!(
            %device,
            unloaded_images,
            released_modules,
            graph_used_before = Some(used_before),
            graph_reserved_before = Some(reserved_before),
            graph_used_after = after_graph.map(|(u, _)| u),
            graph_reserved_after = after_graph.map(|(_, r)| r),
            "reclaimed deferred CUDA resources and trimmed graph memory at batch boundary"
        );
    }
    if trimmed_any {
        let _ = platform::reclaim::flush(background);
    } else if unloaded_images > 0 || released_modules > 0 {
        tracing::info!(
            unloaded_images,
            released_modules,
            "reclaimed deferred CUDA resources at minimal batch boundary"
        );
    }
    Ok(unloaded_images)
}

/// Runs [`reclaim_local`] and peer reclamation (`DataOperation::Reclaim`) inside an already-held
/// quiescent batch boundary.
fn reclaim_inside_boundary(
    background: &Background,
    workers: &[Arc<Worker>],
    binding: &WeightBinding,
) -> Result<()> {
    if !binding.has_peers() {
        return reclaim_local(background, workers, binding);
    }
    let slot_ctx = crate::process::control::host::EpochContext::current();
    std::thread::scope(|scope| {
        let peers = slot_ctx.spawn_scoped(scope, || {
            binding.reclaim_peers().map_err(anyhow::Error::from)
        });
        let local = reclaim_local(background, workers, binding);
        let peers = peers
            .join()
            .map_err(|_| anyhow!("reclaiming peer buffers and images panicked"))?;
        peers?;
        local
    })
}

/// Reclaims resources after generation commit or discard while keeping the quiescent `at_boundary`
/// pause minimal: host Wasmtime drops, deferred CUDA graph/buffer flushes, NVML reservation
/// checks, capture-heap release, and `settle_process` all run outside `at_boundary`; only bounded
/// GPU module image unloads, non-zero graph pool trims, and peer reclamation run inside
/// `at_boundary`.
pub(crate) fn reclaim_at_boundary(
    background: &Background,
    schedulers: &[Sender<Message>],
    workers: &[Arc<Worker>],
    binding: &WeightBinding,
) -> Result<()> {
    if schedulers.is_empty() {
        return Ok(());
    }

    // 1. Pre-boundary work that does not contend with in-flight TP collectives.
    let released_modules = crate::modules::release_unused_modules();
    platform::reclaim::flush(background)
        .context("flushing deferred CUDA releases before generation boundary")?;

    let compiler = crate::modules::kernels::compiler();
    let exceeded = compiler.is_some_and(|compiler| compiler.holds_unused_images())
        && check_exceeding_reservation(binding);
    let devices_to_trim = devices_with_reserved_graph_memory(workers);
    let needs_images = compiler.is_some_and(|compiler| compiler.excess_unused_images(exceeded) > 0);
    let needs_boundary = needs_images || !devices_to_trim.is_empty() || binding.has_peers();

    // 2. Minimal quiescent boundary pause for collective-sensitive CUDA operations only.
    if needs_boundary {
        at_boundary(schedulers, || {
            if !binding.has_peers() {
                reclaim_quiescent_local(background, &devices_to_trim, exceeded, released_modules)
                    .map(|_| ())
            } else {
                let slot_ctx = crate::process::control::host::EpochContext::current();
                std::thread::scope(|scope| {
                    let peers = slot_ctx.spawn_scoped(scope, || {
                        binding.reclaim_peers().map_err(anyhow::Error::from)
                    });
                    let local = reclaim_quiescent_local(
                        background,
                        &devices_to_trim,
                        exceeded,
                        released_modules,
                    );
                    let peers = peers
                        .join()
                        .map_err(|_| anyhow!("reclaiming peer buffers and images panicked"))?;
                    peers?;
                    local.map(|_| ())
                })
            }
        })?;

        // Under genuine NVML reservation pressure (`exceeded`), unload any remaining unused images
        // in bounded waves across brief boundaries so live decode batches interleave between waves
        // instead of freezing behind one monolithic unload storm.
        if exceeded && let Some(compiler) = compiler {
            while compiler.holds_unused_images() {
                let unloaded = at_boundary(schedulers, || {
                    let count =
                        compiler.reclaim_unused_images(true, Some(MAX_BOUNDARY_IMAGE_UNLOADS));
                    if count > 0 {
                        platform::reclaim::flush(background)
                            .context("flushing bounded unloads of unreferenced module images")?;
                    }
                    Ok(count)
                })?;
                if unloaded == 0 {
                    break;
                }
            }
        }
    }

    // 3. Post-boundary host heap release and NVML quota settlement outside any serving pause.
    crate::heap::release();
    binding
        .settle_process(background)
        .context("setting the process's reservation to what it holds once released")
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
    background: &Background,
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
        Ok(()) => give_back(background, binding, generation),
        Err(_) => (Ok(()), Ok(())),
    };
    released.and(regions).and(models)
}

/// Gives back the regions and the models of generation `generation`, which no device serves or
/// holds any longer: each whatever the other did.
fn give_back(
    background: &Background,
    binding: &WeightBinding,
    generation: u64,
) -> (Result<()>, Result<()>) {
    let regions = binding
        .release_regions(background, generation)
        .with_context(|| format!("giving back the regions of generation {generation}"));
    let models = binding
        .release_models(background, generation)
        .with_context(|| format!("giving back the models of generation {generation}"));
    (regions, models)
}
