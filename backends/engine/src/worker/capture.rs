//! A worker's capture thread, and what it has made ready.
//!
//! Every worker of a device starts one capture thread beside its own. The thread holds two
//! instances of each runner's forward (`Runner::capturer`): one over graphs beside the runner's
//! ([`Graphs::beside`]) and one over planning graphs ([`Graphs::planning`]). It is passed a
//! generation's buckets in order ([`Work`]) at warm-up and when a generation update is prepared,
//! and for each bucket in turn:
//!
//! 1. examines it: a meta forward over the runner's region, whose launches state whether it
//!    keeps its graph or is captured under the generation's kernels ([`Graphs::examine`]); a
//!    bucket of a warm-up, whose launches the start's one profile pass states, and one a
//!    generation of another model examined before handing it over ([`Work::buckets`]), is
//!    captured without an examination;
//! 2. plans it ([`Graphs::plan`]): its forward is walked once over idle inputs under a planning
//!    context, which hands each native call to its module's plan entry, so the host work a
//!    launch of the call's shape does on its first use happens outside any capture; a warm-up
//!    plans every bucket, and a later generation the buckets named below;
//! 3. captures it on the capture stream ([`Graphs::capture`]);
//! 4. hands the result to its worker as a job (`Job::Captured`), which installs it in the
//!    runner's graphs between two batches ([`Graphs::install`]) and states the bucket ready
//!    ([`Readiness`]).
//!
//! A generation of other graph options hands, with its buckets, forward instances of the shapes
//! it prepared (`Runner::reshaped_capturer`), and a generation of another model forward
//! instances of the serving shapes computing with it (`Runner::instances`), which capture them
//! in place of the runners' own for that work; once the generation committed, the worker gives
//! the thread instances of what serves, which capture every later generation
//! ([`Capturer::renew`]).
//!
//! A warm-up plans before it captures anything: every worker's capture thread plans
//! every bucket of its warm-up at once with the process's other workers, each on its own device,
//! and captures only once every worker of the process has planned ([`Plans`]). So every
//! kernel's first use, and every plan a native module builds for a shape on its first launch
//! (cuBLASLt's algorithm choice, the loading of the kernels the algorithm runs, a collective
//! module's function attributes), happens while no capture of the process is open. Such work
//! waits for its device under a lock of the whole process (the driver's when it sets a kernel's
//! attributes, cuBLASLt's while it loads a kernel library). Taken while another thread of the
//! process held a capture open, that lock held the capturing thread in front of it, and the
//! capture never ended; taken beside other planning walks, it holds them only while the work
//! runs, since a planning walk waits for nothing but its own device. A capture then finds every
//! plan built and loads nothing. A bucket of a later generation is planned before its capture
//! when it launches a native kernel whose first use was not planned on the device
//! ([`Graphs::first_uses`]), when it is captured over the generation's own instances, or when it
//! was never planned on the device.
//!
//! The thread touches nothing of the runners' graphs, which the worker thread alone does: it
//! captures over its own instances, and a graph reaches the runner only through the worker's
//! queue. Its device work is the plan entries' runs, on streams no serving forward uses. A capture
//! records and runs nothing.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::Instant;

use crossbeam_channel::Sender;
use ops::Generation;
use platform::DeviceId;
use service::lock;

use crate::batch::BatchOutput;
use crate::runner::Forward;
use crate::runner::buckets::Bucket;
use crate::runner::graphs::{FirstUses, Graph, Launches, RetargetPlan};
use crate::worker::completion::{Fault, Status, Submission, SubmissionId, SubmissionState};
use crate::worker::queue::Queue;
use crate::worker::{Error, Job, Result};

/// A bucket of one of a worker's runners: the runner's index among the worker's, and the bucket.
/// The ranks of a group hold the same runners in the same order, each stating the same buckets,
/// so a key names one bucket on every rank.
pub(crate) type Key = (usize, Bucket);

pub(crate) use crate::runner::Pair;

/// Forward instances of runners, by each runner's index among its worker's.
pub(crate) type Instances = BTreeMap<usize, Pair>;

/// One bucket a generation hands the capture thread: its key, the launches of the graph it
/// serves from (`None` at warm-up, for a bucket of a shape the generation prepared, and for one
/// the generation captures first), and whether the generation examined it already, so it is
/// captured without another examination.
pub(crate) type Handed = (Key, Option<Launches>, bool);

/// A generation's buckets passed to the capture thread.
pub(crate) struct Work {
    /// The generation the buckets are captured under.
    pub(crate) kernels: Arc<Generation>,
    /// The generation that serves beside it, `None` at warm-up, when no bucket has a graph.
    pub(crate) serving: Option<Arc<Generation>>,
    /// The buckets in the order they are examined.
    pub(crate) buckets: Vec<Handed>,
    /// Pre-planned graph retargets executed concurrently on the background capture pool in MRU
    /// order so kernel-source updates never block the worker serving thread.
    pub(crate) retargets: Vec<(Key, RetargetPlan)>,
    /// The forward instances of the shapes the generation prepared, which capture their
    /// runners' buckets in place of the thread's own for this work.
    pub(crate) instances: Instances,
    /// Additional independent capture instances per runner used during warm-up to record
    /// CUDA graphs concurrently across threads once every planning walk has completed.
    pub(crate) extra_capturers: BTreeMap<usize, Vec<Box<dyn Forward>>>,
    /// Whether every bucket is captured again, whatever its examination finds: CUPTI samples
    /// the generation's graphs otherwise than the serving ones.
    pub(crate) recapture: bool,
    /// The serving generation's resident set (`Graphs::resident`): every bucket whose serving
    /// graph is instantiated, each with the device bytes its instantiation took. A graph captured
    /// for one of them beside serving is instantiated here, on the capture thread, stating those
    /// bytes, so that the serving thread's first replay of it after the switch only launches it.
    /// Every serving graph is instantiated from the end of the warm-up on, so a generation
    /// prepared beside serving instantiates every graph it captures here.
    pub(crate) resident: BTreeMap<Key, u64>,
    /// Set once the generation was rolled back: the thread examines no further bucket of it.
    pub(crate) cancelled: Arc<AtomicBool>,
    /// A warm-up's part in the process's planning walks ([`PlanPart`]): the thread plans every
    /// bucket and captures once every worker of the process planned. `None` for a generation
    /// prepared beside serving.
    pub(crate) plan_part: Option<PlanPart>,
}

/// The planning walks of one warm-up of a process: each of its workers plans every bucket of its
/// warm-up on its own device, all at once, and captures once every worker's planning walks ended
/// ([`PlanPart`]), so no planning of the process runs while a capture of it is open. Each
/// worker records whether its planning walks succeeded.
///
/// No lock is held across device work: a worker plans holding nothing, states its end, and
/// waits for the others' ends.
pub(crate) struct Plans {
    /// Each worker's end: `None` until it ends, then whether its planning walks succeeded.
    ended: Mutex<Vec<Option<bool>>>,
    changed: Condvar,
}

impl Plans {
    /// The planning walks of a warm-up of `workers` workers, each known by its index.
    pub(crate) fn new(workers: usize) -> Arc<Self> {
        Arc::new(Self {
            ended: Mutex::new(vec![None; workers]),
            changed: Condvar::new(),
        })
    }

    /// The part of worker `index` in the planning walks.
    ///
    /// # Panics
    ///
    /// When `index` is not below the workers' count.
    pub(crate) fn part(self: &Arc<Self>, index: usize) -> PlanPart {
        assert!(
            index < lock(&self.ended).len(),
            "worker {index} of a warm-up"
        );
        PlanPart {
            plans: Arc::clone(self),
            index,
            ended: false,
        }
    }

    /// Waits until `done` holds of the workers' ends.
    fn wait(&self, done: impl Fn(&[Option<bool>]) -> bool) -> Vec<Option<bool>> {
        let mut ended = lock(&self.ended);
        while !done(&ended) {
            ended = self
                .changed
                .wait(ended)
                .unwrap_or_else(PoisonError::into_inner);
        }
        ended.clone()
    }
}

/// A worker's part in a warm-up's [`Plans`]. A part dropped before it ended ends as failed,
/// so a worker whose warm-up failed before its planning walks holds no other worker back.
pub(crate) struct PlanPart {
    plans: Arc<Plans>,
    index: usize,
    ended: bool,
}

impl PlanPart {
    /// The only part of a warm-up of one worker.
    #[cfg(test)]
    pub(crate) fn alone() -> Self {
        Plans::new(1).part(0)
    }

    /// Whether another worker's planning walks already failed, which fails the warm-up whatever
    /// this worker's planning walks give, so it plans no further bucket.
    fn failed_elsewhere(&self) -> bool {
        lock(&self.plans.ended)
            .iter()
            .enumerate()
            .any(|(index, end)| index != self.index && *end == Some(false))
    }

    /// Ends this worker's planning walks, which `succeeded` or not.
    fn end(&mut self, succeeded: bool) {
        if self.ended {
            return;
        }
        self.ended = true;
        lock(&self.plans.ended)[self.index] = Some(succeeded);
        self.plans.changed.notify_all();
    }

    /// Waits until every worker's planning walks ended: whether they all succeeded.
    fn finished(&self) -> bool {
        let ended = self.plans.wait(|ended| ended.iter().all(Option::is_some));
        ended.iter().all(|end| *end == Some(true))
    }
}

impl Drop for PlanPart {
    fn drop(&mut self) {
        self.end(false);
    }
}

/// What a worker hands its capture thread, in order.
enum CaptureJob {
    /// A generation's buckets to capture.
    Work(Work),
    /// The forward instances a runner's buckets are captured over from here on: those of the
    /// shape it serves once a generation that reshaped it committed. The optional channel signals
    /// once the superseded pair has been dropped on the capture thread.
    Renew(usize, Pair, std::sync::mpsc::SyncSender<()>),
}

/// A worker's capture thread.
pub(crate) struct Capturer {
    work: Option<Sender<CaptureJob>>,
    thread: Option<JoinHandle<()>>,
}

impl Capturer {
    /// Starts the capture thread of `device` (`None` for a worker of no device) over
    /// `instances`, each runner's capture instance and planning instance in the worker's order
    /// of runners, handing what it makes to the worker through `queue`.
    ///
    /// # Errors
    ///
    /// When the thread cannot start.
    pub(crate) fn spawn(
        device: Option<DeviceId>,
        instances: Instances,
        queue: Arc<Queue>,
    ) -> Result<Self> {
        let (work, jobs) = crossbeam_channel::unbounded::<CaptureJob>();
        let mut instances = instances;
        let name = match device {
            Some(device) => format!("capture-{}", device.0),
            None => "capture-host".to_owned(),
        };

        let thread = std::thread::Builder::new()
            .name(name)
            .spawn(move || {
                // The device's context stays current on the thread, as on its worker's: a native
                // module reads the device from the runtime.
                let context = device.map(platform::PrimaryContext::retain);
                let _current = match &context {
                    Some(Ok(context)) => context.enter().ok(),
                    _ => None,
                };
                // The driver's host memory of what the thread captures and instantiates lies in
                // the capture arena, apart from the serving threads' (`crate::heap`).
                crate::heap::bind();

                // The native kernels whose first use was planned on the device, over every
                // generation the thread captures, and the buckets planned on the device: the
                // plans native modules build for a bucket's shapes on its first launch are built
                // by its planning walk.
                let mut used = FirstUses::new();
                let mut planned = BTreeSet::new();
                for job in jobs {
                    match job {
                        CaptureJob::Work(work) => {
                            capture(device, &instances, &queue, work, (&mut used, &mut planned));
                            // What the capture and its planning walks freed goes back to the
                            // system here, on this thread, rather than waiting for the next
                            // boundary.
                            crate::heap::purge();
                        }
                        CaptureJob::Renew(runner, pair, done) => {
                            let previous = instances.insert(runner, pair);
                            drop(previous);
                            let _ = done.send(());
                        }
                    }
                }
            })
            .map_err(|error| Error::transport_source("starting a capture thread", error))?;

        Ok(Self {
            work: Some(work),
            thread: Some(thread),
        })
    }

    /// Hands `work` to the thread, behind the work passed before it.
    ///
    /// # Errors
    ///
    /// When the thread has stopped.
    pub(crate) fn submit(&self, work: Work) -> Result<()> {
        self.send(CaptureJob::Work(work))
    }

    /// Has the thread capture runner `runner`'s buckets over `pair` from here on, behind the
    /// work passed before, and waits until the superseded forward instances have been dropped so
    /// subsequent boundary reclamation releases every CUDA handle they held.
    ///
    /// # Errors
    ///
    /// When the thread has stopped.
    pub(crate) fn renew(&self, runner: usize, pair: Pair) -> Result<()> {
        let (done, completed) = std::sync::mpsc::sync_channel(1);
        self.send(CaptureJob::Renew(runner, pair, done))?;
        let _ = completed.recv();
        Ok(())
    }

    fn send(&self, job: CaptureJob) -> Result<()> {
        self.work
            .as_ref()
            .and_then(|sender| sender.send(job).ok())
            .ok_or(Error::State("the worker's capture thread has stopped"))
    }
}

impl Drop for Capturer {
    fn drop(&mut self) {
        drop(self.work.take());
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            tracing::error!("a capture thread panicked");
        }
    }
}

/// Examines, plans and captures each bucket of `work` in order, and hands each result to
/// the worker. The first failure is passed too, and ends the work: no later bucket of the
/// generation is examined.
///
/// During warm-up (`work.serving.is_none()`) when `work.extra_capturers` provides additional
/// independent capture instances, any bucket that launches a native kernel whose first use was
/// not planned is planned and captured sequentially first, and all remaining buckets (which
/// execute nothing on the GPU and only record CUDA graphs under `CaptureMode::Relaxed`) are
/// captured concurrently across the primary and extra capture instances.
fn capture(
    device: Option<DeviceId>,
    instances: &Instances,
    queue: &Queue,
    mut work: Work,
    (used, planned): (&mut FirstUses, &mut BTreeSet<Key>),
) {
    let generation = work.kernels.number();

    // A warm-up plans every bucket and captures once every worker of the process planned.
    if let Some(plan_part) = work.plan_part.take()
        && let Err(failure) = plan_warm_up(device, instances, &work, (used, planned), plan_part)
    {
        let PlanningFailure { key, error } = *failure;
        if let Some(key) = key {
            let _ = queue.submit(Job::Captured {
                generation,
                key,
                result: Err(error),
            });
        }
        return;
    }

    // Process pre-planned kernel-source graph retargets first (hottest MRU buckets first) across
    // a small background worker pool so serving decode steps never pause during `cuGraphClone`.
    if !work.retargets.is_empty() {
        let retargets = std::mem::take(&mut work.retargets);
        let total = retargets.len();
        let began = Instant::now();
        let failed = AtomicBool::new(false);
        let total_nodes = AtomicUsize::new(0);
        let cancelled = &work.cancelled;

        // Share plans via a Mutex<Vec<Option<_>>> indexed by MRU order so threads claim the
        // hottest buckets first without copying plans.
        let next = AtomicUsize::new(0);
        let slots: Vec<Mutex<Option<(Key, RetargetPlan)>>> = retargets
            .into_iter()
            .map(|item| Mutex::new(Some(item)))
            .collect();
        let workers = total.clamp(1, 4);

        let run_retarget = || {
            while !cancelled.load(Ordering::Acquire) && !failed.load(Ordering::Acquire) {
                let idx = next.fetch_add(1, Ordering::Relaxed);
                let Some(slot) = slots.get(idx) else {
                    break;
                };
                let Some((key, plan)) = lock(slot).take() else {
                    continue;
                };
                let built = plan.build();
                let result = match built {
                    Ok((graph, nodes)) => {
                        total_nodes.fetch_add(nodes, Ordering::Relaxed);
                        Ok(Some(graph))
                    }
                    Err(error) => Err(error),
                };
                let is_err = result.is_err();
                let job = Job::Captured {
                    generation,
                    key,
                    result,
                };
                if queue.submit(job).is_err() || is_err {
                    failed.store(true, Ordering::Release);
                    break;
                }
            }
        };

        std::thread::scope(|scope| {
            for slot in 1..workers {
                let name = match device {
                    Some(d) => format!("retarget-{}-w{slot}", d.0),
                    None => format!("retarget-host-w{slot}"),
                };
                let _ = std::thread::Builder::new()
                    .name(name)
                    .spawn_scoped(scope, move || {
                        let ctx = device.map(platform::PrimaryContext::retain);
                        let _entered = match &ctx {
                            Some(Ok(c)) => c.enter().ok(),
                            _ => None,
                        };
                        crate::heap::bind();
                        run_retarget();
                    });
            }
            run_retarget();
        });

        tracing::info!(
            device = ?device,
            generation,
            retargeted = total,
            nodes = total_nodes.load(Ordering::Relaxed),
            elapsed_ms = began.elapsed().as_millis() as u64,
            "background graph retargeting finished"
        );
        if failed.load(Ordering::Acquire) || cancelled.load(Ordering::Acquire) {
            return;
        }
    }

    let parallel_warmup = work.serving.is_none() && !work.extra_capturers.is_empty();

    if !parallel_warmup {
        for ((runner, bucket), held, examined) in &work.buckets {
            if work.cancelled.load(Ordering::Acquire) {
                break;
            }

            let result = match work.instances.get(runner).or_else(|| instances.get(runner)) {
                Some((capture, planning)) => capture_bucket(
                    device,
                    (&**capture, &**planning),
                    (*runner, bucket),
                    (held.as_ref(), *examined),
                    (&work, used, planned),
                ),
                None => Err(Error::Invariant(format!(
                    "generation {generation} names runner {runner}, and the worker holds {}",
                    instances.len()
                ))),
            };
            let failed = result.is_err();

            let job = Job::Captured {
                generation,
                key: (*runner, bucket.clone()),
                result,
            };
            if queue.submit(job).is_err() || failed {
                break;
            }
        }
    } else {
        // Phase 1: plan and capture every bucket that launches a native kernel whose first use was
        // not planned, sequentially on this thread, so every native kernel's one-time host work
        // is done before parallel recording starts.
        let mut deferred: BTreeMap<usize, Vec<Bucket>> = BTreeMap::new();
        let mut stopped = false;
        for ((runner, bucket), held, examined) in &work.buckets {
            if work.cancelled.load(Ordering::Acquire) {
                stopped = true;
                break;
            }
            let Some((primary, planning)) =
                work.instances.get(runner).or_else(|| instances.get(runner))
            else {
                let err = Err(Error::Invariant(format!(
                    "generation {generation} names runner {runner}, and the worker holds {}",
                    instances.len()
                )));
                let _ = queue.submit(Job::Captured {
                    generation,
                    key: (*runner, bucket.clone()),
                    result: err,
                });
                stopped = true;
                break;
            };
            let needs_planning =
                match primary
                    .graphs()
                    .first_uses(bucket, None, &work.kernels, used)
                {
                    Ok(first) => !first.is_empty(),
                    Err(error) => {
                        let _ = queue.submit(Job::Captured {
                            generation,
                            key: (*runner, bucket.clone()),
                            result: Err(error),
                        });
                        stopped = true;
                        break;
                    }
                };
            if !*examined || held.is_some() || needs_planning {
                let result = capture_bucket(
                    device,
                    (&**primary, &**planning),
                    (*runner, bucket),
                    (held.as_ref(), *examined),
                    (&work, used, planned),
                );
                let failed = result.is_err();
                let job = Job::Captured {
                    generation,
                    key: (*runner, bucket.clone()),
                    result,
                };
                if queue.submit(job).is_err() || failed {
                    stopped = true;
                    break;
                }
            } else {
                deferred.entry(*runner).or_default().push(bucket.clone());
            }
        }

        // Phase 2: record all remaining buckets concurrently across independent capture instances.
        if !stopped {
            for (runner, buckets) in deferred {
                if work.cancelled.load(Ordering::Acquire) || buckets.is_empty() {
                    break;
                }
                let Some((primary, _)) = work
                    .instances
                    .get(&runner)
                    .or_else(|| instances.get(&runner))
                else {
                    break;
                };
                let extras = work.extra_capturers.remove(&runner).unwrap_or_default();
                let next = AtomicUsize::new(0);
                let failed = AtomicBool::new(false);
                let kernels = &work.kernels;
                let cancelled = &work.cancelled;

                let run_worker = |capturer: &dyn Forward| {
                    while !cancelled.load(Ordering::Acquire) && !failed.load(Ordering::Acquire) {
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        let Some(bucket) = buckets.get(idx) else {
                            break;
                        };
                        let result =
                            capture_bucket_recorded(device, capturer, (runner, bucket), kernels);
                        let is_err = result.is_err();
                        let job = Job::Captured {
                            generation,
                            key: (runner, bucket.clone()),
                            result,
                        };
                        if queue.submit(job).is_err() || is_err {
                            failed.store(true, Ordering::Release);
                            break;
                        }
                    }
                };

                std::thread::scope(|scope| {
                    for (slot, extra) in extras.into_iter().enumerate() {
                        let next_ref = &next;
                        let failed_ref = &failed;
                        let buckets_ref = &buckets;
                        let name = match device {
                            Some(d) => format!("capture-{}-w{}", d.0, slot + 1),
                            None => format!("capture-host-w{}", slot + 1),
                        };
                        let _ =
                            std::thread::Builder::new()
                                .name(name)
                                .spawn_scoped(scope, move || {
                                    let ctx = device.map(platform::PrimaryContext::retain);
                                    let _entered = match &ctx {
                                        Some(Ok(c)) => c.enter().ok(),
                                        _ => None,
                                    };
                                    crate::heap::bind();
                                    while !cancelled.load(Ordering::Acquire)
                                        && !failed_ref.load(Ordering::Acquire)
                                    {
                                        let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                                        let Some(bucket) = buckets_ref.get(idx) else {
                                            break;
                                        };
                                        let result = capture_bucket_recorded(
                                            device,
                                            &*extra,
                                            (runner, bucket),
                                            kernels,
                                        );
                                        let is_err = result.is_err();
                                        let job = Job::Captured {
                                            generation,
                                            key: (runner, bucket.clone()),
                                            result,
                                        };
                                        if queue.submit(job).is_err() || is_err {
                                            failed_ref.store(true, Ordering::Release);
                                            break;
                                        }
                                    }
                                });
                    }
                    run_worker(&**primary);
                });

                if failed.load(Ordering::Acquire) {
                    break;
                }
            }
        }
    }
}

/// A warm-up planning's failure: the bucket it is reported for, if the work has one, and its
/// error.
///
/// It is boxed where it is returned: the cold failure path carries it, and the success path
/// returns no more than a pointer.
struct PlanningFailure {
    key: Option<Key>,
    error: Error,
}

/// Plans every bucket of the warm-up `work` on this device, beside the other workers of the
/// process planning theirs, records the kernels and buckets it planned, ends the worker's
/// part (`plan_part`), and waits until every worker's planning walks ended, so that the thread
/// captures only once no worker of the process plans any more ([`Plans`]).
///
/// # Errors
///
/// The first bucket whose planning failed, with its key; or, keyed by the work's first bucket
/// (none for a work of no bucket), the failure of another worker's planning walks.
fn plan_warm_up(
    device: Option<DeviceId>,
    instances: &Instances,
    work: &Work,
    (used, planned): (&mut FirstUses, &mut BTreeSet<Key>),
    mut plan_part: PlanPart,
) -> std::result::Result<(), Box<PlanningFailure>> {
    let first_key = work.buckets.first().map(|(key, _, _)| key.clone());
    let elsewhere = || {
        Box::new(PlanningFailure {
            key: first_key.clone(),
            error: Error::State(
                "another worker of the process failed the planning walks of its warm-up",
            ),
        })
    };

    let began = Instant::now();
    // What the device's plan entries did over the warm-up: the calls, the runs they enqueued
    // (each a load or a measurement done once per device) and the time of those runs.
    let mut total = ops::plan::Planned::default();
    for ((runner, bucket), _, _) in &work.buckets {
        if work.cancelled.load(Ordering::Acquire) {
            break;
        }
        // The warm-up fails with another worker's planning walks: this one's would only delay
        // it.
        if plan_part.failed_elsewhere() {
            plan_part.end(false);
            return Err(elsewhere());
        }
        let key = (*runner, bucket.clone());
        let Some((capture, planning)) =
            work.instances.get(runner).or_else(|| instances.get(runner))
        else {
            plan_part.end(false);
            let error = Error::Invariant(format!(
                "generation {} names runner {runner}, and the worker holds {}",
                work.kernels.number(),
                instances.len()
            ));
            return Err(Box::new(PlanningFailure {
                key: Some(key),
                error,
            }));
        };
        let planned_bucket = capture
            .graphs()
            .first_uses(bucket, None, &work.kernels, used)
            .and_then(|first| {
                let cost = planning.graphs().plan(&**planning, bucket, &work.kernels)?;
                Ok((first, cost))
            });
        match planned_bucket {
            Ok((first, cost)) => {
                // The walk's time holds the plan entries' host work and their runs; the runs'
                // own share is `run_ms`.
                tracing::info!(
                    device = ?device,
                    runner,
                    %bucket,
                    first_uses = first.len(),
                    plan_ms = cost.walk.as_secs_f64() * 1e3,
                    calls = cost.planned.calls,
                    runs = cost.planned.runs,
                    run_ms = cost.planned.run_time.as_secs_f64() * 1e3,
                    "the warm-up planned a bucket"
                );
                total.calls += cost.planned.calls;
                total.runs += cost.planned.runs;
                total.run_time += cost.planned.run_time;
                for kernel in &first {
                    used.insert(Arc::as_ptr(kernel) as usize, Arc::downgrade(kernel));
                }
                planned.insert(key);
            }
            Err(error) => {
                plan_part.end(false);
                return Err(Box::new(PlanningFailure {
                    key: Some(key),
                    error,
                }));
            }
        }
    }
    plan_part.end(true);
    tracing::info!(
        device = ?device,
        buckets = work.buckets.len(),
        elapsed_ms = began.elapsed().as_millis() as u64,
        calls = total.calls,
        runs = total.runs,
        run_ms = total.run_time.as_millis() as u64,
        "the warm-up planned every bucket on the device"
    );

    if !plan_part.finished() {
        return Err(elsewhere());
    }
    Ok(())
}

/// Records `bucket`'s CUDA graph on `capture` when the bucket is already examined and planned.
fn capture_bucket_recorded(
    device: Option<DeviceId>,
    capture: &dyn Forward,
    (runner, bucket): (usize, &Bucket),
    kernels: &Arc<Generation>,
) -> Result<Option<Graph>> {
    let generation = kernels.number();
    registry::take_crossings();
    let graph = capture.graphs().capture(capture, bucket, kernels)?;
    let crossings = registry::take_crossings();
    let costs = graph.costs();
    tracing::info!(
        device = ?device,
        runner,
        %bucket,
        generation,
        examine_ms = 0.0_f64,
        plan_ms = 0.0_f64,
        first_uses = 0_usize,
        capture_ms = costs.capture.as_secs_f64() * 1e3,
        segments = costs.segments,
        kernel_nodes = costs.kernel_nodes,
        crossings,
        "a bucket was captured beside the serving graphs"
    );
    Ok(Some(graph))
}

/// The result of one bucket: its graph under `work`'s generation, or `None` when it keeps the
/// graph it serves from. A bucket the generation `examined` already (every bucket of a warm-up,
/// whose launches the start's profile pass states, and one a generation of another model
/// profiled) is captured without another examination. A bucket is planned first when it
/// launches a native kernel whose first use was not planned on the device (`used`), when it is
/// captured over the generation's own instances, or when it was never planned on the device
/// (`planned`): its planning builds the plans native modules make for its shapes, which a
/// capture does not build. The kernels and the bucket it planned are recorded there.
fn capture_bucket(
    device: Option<DeviceId>,
    (capture, planning): (&dyn Forward, &dyn Forward),
    (runner, bucket): (usize, &Bucket),
    (held, examined): (Option<&Launches>, bool),
    (work, used, planned): (&Work, &mut FirstUses, &mut BTreeSet<Key>),
) -> Result<Option<Graph>> {
    let generation = work.kernels.number();
    let began = Instant::now();

    let graphs = capture.graphs();
    let serving = work.serving.as_deref();
    let captured = examined || graphs.examine(capture, bucket, held, serving, &work.kernels)?;
    let examined = began.elapsed();
    if !captured && !work.recapture {
        return Ok(None);
    }

    let began = Instant::now();
    let first = graphs.first_uses(bucket, serving, &work.kernels, used)?;
    let key = (runner, bucket.clone());
    let own_instances = work.instances.contains_key(&runner);
    if !first.is_empty() || own_instances || !planned.contains(&key) {
        planning.graphs().plan(planning, bucket, &work.kernels)?;
        for kernel in &first {
            used.insert(Arc::as_ptr(kernel) as usize, Arc::downgrade(kernel));
        }
        planned.insert(key);
    }
    let plan_time = began.elapsed();

    // The capture runs the forward once, on this thread: the crossings of the module boundary it
    // makes are its forward's (none for a model of the base's built-in packages).
    registry::take_crossings();
    let mut graph = capture.graphs().capture(capture, bucket, &work.kernels)?;
    let crossings = registry::take_crossings();
    // A graph of a bucket whose serving graph is instantiated is instantiated here, beside
    // serving, so the switch replays it with its launch alone: neither `cuGraphInstantiate` nor
    // a driver call that waits for the driver's resource lock runs on the serving thread at the
    // switch. The device bytes it takes are those its serving graph's instantiation took, stated
    // with no driver call; they lie in the rank's standing update room. A warm-up's graphs are
    // instantiated by the worker once every one is installed (`Worker::instantiate`).
    let began = Instant::now();
    let resident = work.resident.get(&(runner, bucket.clone())).copied();
    let instantiated = match (work.serving.is_some(), device, resident) {
        (true, Some(device), Some(bytes)) => {
            graph.instantiate(device, Some(bytes))?;
            true
        }
        _ => false,
    };
    let instantiate_ms = began.elapsed().as_secs_f64() * 1e3;
    let costs = graph.costs();
    tracing::info!(
        device = ?device,
        runner,
        %bucket,
        generation,
        examine_ms = examined.as_secs_f64() * 1e3,
        plan_ms = plan_time.as_secs_f64() * 1e3,
        first_uses = first.len(),
        capture_ms = costs.capture.as_secs_f64() * 1e3,
        segments = costs.segments,
        kernel_nodes = costs.kernel_nodes,
        crossings,
        instantiated,
        instantiate_ms,
        "a bucket was captured beside the serving graphs"
    );
    Ok(Some(graph))
}

/// What a worker's capture thread has made ready, by generation: the buckets each generation
/// examines, those whose result the worker installed, and who waits for them
/// ([`Readiness::wait`]).
#[derive(Default)]
pub(crate) struct Readiness {
    generations: Mutex<BTreeMap<u64, Progress>>,
}

/// One generation's readiness on a worker.
#[derive(Default)]
struct Progress {
    /// Every bucket the generation examines, in order, once its preparation began.
    order: Option<Vec<Key>>,
    /// How many of the first buckets of `order` have no graph the serving generation serves
    /// them from: they switch before the generation serves whole.
    fresh: usize,
    /// The buckets whose result the worker installed.
    ready: BTreeSet<Key>,
    /// Why the generation will not be ready: a capture that failed, or a rollback.
    failed: Option<String>,
    /// The submissions waiting for buckets of the generation, each with the buckets it waits
    /// for (`None` for every one).
    waiters: Vec<(Option<Vec<Key>>, Arc<SubmissionState>)>,
}

impl Progress {
    /// How a wait for `keys` ends now: `None` while it goes on. A key the generation does not
    /// examine is a bucket this worker holds no graph of, which is ready.
    fn settled(&self, keys: Option<&[Key]>) -> Option<std::result::Result<(), String>> {
        if let Some(failed) = &self.failed {
            return Some(Err(failed.clone()));
        }

        let order = self.order.as_ref()?;
        let ready = match keys {
            Some(keys) => keys
                .iter()
                .all(|key| self.ready.contains(key) || !order.contains(key)),
            None => order.iter().all(|key| self.ready.contains(key)),
        };
        ready.then_some(Ok(()))
    }

    /// Takes the waiters whose wait ended, with how.
    fn settle(&mut self) -> Vec<(Arc<SubmissionState>, std::result::Result<(), String>)> {
        let mut settled = Vec::new();
        let mut waiting = Vec::new();

        for (keys, state) in std::mem::take(&mut self.waiters) {
            match self.settled(keys.as_deref()) {
                Some(result) => settled.push((state, result)),
                None => waiting.push((keys, state)),
            }
        }
        self.waiters = waiting;
        settled
    }
}

impl Readiness {
    /// The preparation of generation `generation` began: it examines the buckets of `order`, in
    /// that order, the first `fresh` of which have no graph that serves them.
    pub(crate) fn begin(&self, generation: u64, order: Vec<Key>, fresh: usize) {
        self.change(generation, |progress| {
            progress.order = Some(order);
            progress.fresh = fresh;
        });
    }

    /// The worker installed the result of `key` for generation `generation`.
    pub(crate) fn ready(&self, generation: u64, key: Key) {
        self.change(generation, |progress| {
            progress.ready.insert(key);
        });
    }

    /// Generation `generation` will not be ready, for `reason`: every wait for it fails.
    pub(crate) fn fail(&self, generation: u64, reason: String) {
        self.change(generation, |progress| {
            progress.failed.get_or_insert(reason);
        });
    }

    /// Forgets every generation up to `generation`, once its update ended: a later wait for one
    /// of them waits for a preparation that does not come.
    pub(crate) fn forget(&self, generation: u64) {
        lock(&self.generations).retain(|held, _| *held > generation);
    }

    /// The buckets generation `generation` examines, in order, and how many of the first of
    /// them no serving graph serves; `None` before its preparation began.
    pub(crate) fn order(&self, generation: u64) -> Option<(Vec<Key>, usize)> {
        lock(&self.generations)
            .get(&generation)
            .and_then(|progress| Some((progress.order.clone()?, progress.fresh)))
    }

    /// A submission that completes once the worker installed the result of every bucket of
    /// `keys` for generation `generation` (every bucket it examines when `keys` is `None`), and
    /// fails once the generation will not be ready. A bucket the generation does not examine is
    /// ready. A wait for a generation whose preparation has not begun waits for it to begin.
    pub(crate) fn wait(&self, generation: u64, keys: Option<Vec<Key>>) -> Submission {
        let (submission, state) = Submission::pending(SubmissionId(generation));

        let settled = {
            let mut generations = lock(&self.generations);
            let progress = generations.entry(generation).or_default();
            progress.waiters.push((keys, state));
            progress.settle()
        };
        finish(settled);
        submission
    }

    /// Changes generation `generation`'s progress and completes the waits that ended.
    fn change(&self, generation: u64, change: impl FnOnce(&mut Progress)) {
        let settled = {
            let mut generations = lock(&self.generations);
            let progress = generations.entry(generation).or_default();
            change(progress);
            progress.settle()
        };
        finish(settled);
    }
}

/// Completes `settled` waits, outside the readiness's lock: completing one calls its wakers.
fn finish(settled: Vec<(Arc<SubmissionState>, std::result::Result<(), String>)>) {
    for (state, result) in settled {
        let status = match result {
            Ok(()) => Status::Success((BatchOutput::default(), Vec::new())),
            Err(reason) => {
                let fault: Arc<Fault> = Arc::new(Error::Invalid(reason));
                Status::Failed(fault)
            }
        };
        state.finish(status);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::time::Duration;

    use super::Plans;

    /// How long a worker that must not capture yet is given to finish anyway.
    const HELD: Duration = Duration::from_millis(200);

    /// Every worker plans from the start, none waiting for another, and none captures
    /// before every worker's planning walks ended: a worker that ended its own waits for the rest.
    #[test]
    fn workers_plan_at_once_and_capture_once_every_one_ended() {
        let plans = Plans::new(2);
        let mut first = plans.part(0);
        let second = plans.part(1);

        let (finished, finishing) = mpsc::channel();
        let waiting = std::thread::spawn(move || {
            let mut second = second;
            // The second worker plans while the first still does.
            assert!(!second.failed_elsewhere());
            second.end(true);
            finished.send(second.finished()).unwrap();
        });
        assert!(
            finishing.recv_timeout(HELD).is_err(),
            "a worker captured before every worker's planning walks ended"
        );

        first.end(true);
        assert_eq!(finishing.recv_timeout(Duration::from_secs(10)), Ok(true));
        assert!(first.finished());
        waiting.join().unwrap();
    }

    /// A part dropped before it ended, as by a worker whose warm-up failed before its
    /// planning walks, ends as failed: every other worker learns it while it plans, so it stops,
    /// and learns the warm-up failed once every worker ended.
    #[test]
    fn a_dropped_part_fails_the_warm_up_of_every_worker() {
        let plans = Plans::new(2);
        drop(plans.part(0));
        let mut second = plans.part(1);

        assert!(second.failed_elsewhere());
        second.end(true);
        assert!(!second.finished());
    }
}
