//! A point's load: warm-up, then its measured requests at their arrivals, or a
//! timeline load whose changes act on the deployment while it runs.
//!
//! A load submits rows through a [`Submit`], which sends one row's request and
//! returns its closed record; `scheduled` is the arrival time on the run's
//! clock for a measured request and `None` for warm-up. Arrivals at a finite
//! rate are Poisson, their gaps drawn from NumPy's legacy generator seeded with
//! the load's seed, as the protocols this harness measures fixed them
//! ([`crate::pyrandom`]).

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::{Map, Value, json};
use service::lock;
use tokio::sync::{Semaphore, watch};
use tokio::task::JoinHandle;

use crate::pyrandom::Random;
use crate::record::{Clock, Example, Record, wall};
use crate::spec::{Action, CancelOrder, Change, Load, SIGNALS, Trigger};

/// Sends one row's request; `scheduled` is its arrival, `None` for warm-up.
pub type Submit =
    Arc<dyn Fn(Example, Option<f64>) -> Pin<Box<dyn Future<Output = Record> + Send>> + Send + Sync>;

/// A load's records and its measured window: wall-clock seconds bounding the
/// window (for aligning it with telemetry on that clock), and its duration on
/// the run's clock.
#[derive(Debug, Default)]
pub struct Measurement {
    pub warmup: Vec<Record>,
    pub measured: Vec<Record>,
    pub duration_s: f64,
    pub window_start: f64,
    pub window_end: f64,
}

/// A warm-up request failed: nothing was measured.
#[derive(Debug)]
pub struct WarmupFailure {
    pub records: Vec<Record>,
}

impl std::fmt::Display for WarmupFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let detail = self
            .records
            .iter()
            .find(|record| !record.is_success())
            .map_or_else(
                || "First classifier: None; status: None; error: None".to_owned(),
                Record::failure_summary,
            );
        write!(
            formatter,
            "Warmup failed -- check the benchmark arguments and server. {detail}",
        )
    }
}

impl std::error::Error for WarmupFailure {}

/// `submit` within an in-flight limit; the arrival time is taken before the
/// limit, so time queued there is the gap between `scheduled` and the request's
/// start.
fn limited(submit: &Submit, max_concurrency: Option<usize>) -> Submit {
    let Some(limit) = max_concurrency.filter(|limit| *limit > 0) else {
        return Arc::clone(submit);
    };
    let semaphore = Arc::new(Semaphore::new(limit));
    let submit = Arc::clone(submit);
    Arc::new(move |row: Example, scheduled: Option<f64>| {
        let semaphore = Arc::clone(&semaphore);
        let submit = Arc::clone(&submit);
        Box::pin(async move {
            let _slot = semaphore.acquire_owned().await;
            submit(row, scheduled).await
        })
    })
}

/// The load's warm-up, sent together and checked: the rows of an explicit
/// corpus, else the first row `requests` times. `inspect` sees the records
/// before their success is checked.
async fn warm_up(
    rows: &[Example],
    submit: &Submit,
    requests: usize,
    corpus: Option<&[Example]>,
    inspect: &(dyn Fn(&mut [Record]) + Sync),
) -> Result<Vec<Record>> {
    let excluded: Vec<Example> = match corpus {
        Some(corpus) => corpus.to_vec(),
        None => std::iter::repeat_n(rows[0].clone(), requests).collect(),
    };
    if excluded.is_empty() {
        return Ok(Vec::new());
    }
    let tasks: Vec<JoinHandle<Record>> = excluded
        .into_iter()
        .map(|row| tokio::spawn(submit(row, None)))
        .collect();
    let mut records = Vec::new();
    for task in tasks {
        records.push(task.await?);
    }
    inspect(&mut records);
    if !records.iter().all(Record::is_success) {
        return Err(WarmupFailure { records }.into());
    }
    Ok(records)
}

/// The window the measured records span: from the first start to the last
/// close.
fn window(warmup: Vec<Record>, measured: Vec<Record>, clock_offset: f64) -> Result<Measurement> {
    if measured.is_empty() {
        return Ok(Measurement {
            warmup,
            ..Measurement::default()
        });
    }
    let mut first = f64::MAX;
    let mut last = f64::MIN;
    for record in &measured {
        let (start, end) = record
            .window_bounds()
            .context("request dispatch returned an unclosed record")?;
        first = first.min(start);
        last = last.max(end);
    }
    Ok(Measurement {
        warmup,
        measured,
        duration_s: last - first,
        window_start: clock_offset + first,
        window_end: clock_offset + last,
    })
}

/// What a load is given beside its rows.
pub struct Driver<'a> {
    pub load: &'a Load,
    pub submit: Submit,
    pub clock: Clock,
    /// The generator the arrival gaps are drawn from, seeded with the load's seed.
    pub arrivals: Random,
    pub warmup_requests: usize,
    pub warmup_rows: Option<Vec<Example>>,
    pub inspect: Inspect,
}

/// What a load lets see its warm-up records before their success is checked.
pub type Inspect = Box<dyn Fn(&mut [Record]) + Send + Sync>;

/// Runs the warm-up and the measured requests: every row once at its arrival,
/// within the concurrency limit, then waits for all of them. When every row
/// names a session, the sessions run at once, each sending its next row once its
/// previous one responded (a trace measures each session's cold first request,
/// so it sends no warm-up); a trace needs an unbounded rate. `before_measure`
/// runs between the warm-up and the measured requests.
///
/// # Errors
///
/// [`WarmupFailure`] when a warm-up request failed; a session trace at a finite
/// rate or with a row without a session; the failure of `before_measure`, which
/// sends no measured request.
pub async fn run(
    rows: &[Example],
    mut context: Driver<'_>,
    before_measure: impl Future<Output = Result<()>>,
) -> Result<Measurement> {
    if rows.is_empty() {
        return Ok(Measurement::default());
    }
    let mut sessions: BTreeMap<String, Vec<(usize, Example)>> = BTreeMap::new();
    let traced = rows.iter().any(|row| row.session_id.is_some());
    if traced {
        ensure!(
            context.load.request_rate.is_infinite(),
            "closed-loop sessions require infinite request_rate"
        );
        for (index, row) in rows.iter().enumerate() {
            let session = row.session_id.clone().filter(|session| !session.is_empty());
            let session = session.context("closed-loop sessions require every session_id")?;
            sessions
                .entry(session)
                .or_default()
                .push((index, row.clone()));
        }
    }
    let limit = limited(&context.submit, context.load.max_concurrency);
    let warmup = warm_up(
        rows,
        &limit,
        if traced { 0 } else { context.warmup_requests },
        context.warmup_rows.as_deref(),
        &*context.inspect,
    )
    .await?;
    before_measure.await?;
    let offset = wall() - context.clock.now();
    let clock = context.clock;
    let measured = if traced {
        let tasks: Vec<JoinHandle<Vec<(usize, Record)>>> = sessions
            .into_values()
            .map(|sequence| {
                let submit = Arc::clone(&context.submit);
                tokio::spawn(async move {
                    let mut completed = Vec::new();
                    for (index, row) in sequence {
                        // Arrival follows this session's previous response.
                        completed.push((index, submit(row, Some(clock.now())).await));
                    }
                    completed
                })
            })
            .collect();
        let mut ordered = Vec::new();
        for task in tasks {
            ordered.extend(task.await?);
        }
        ordered.sort_by_key(|(index, _)| *index);
        ordered.into_iter().map(|(_, record)| record).collect()
    } else {
        let mut tasks = Vec::with_capacity(rows.len());
        for (index, row) in rows.iter().enumerate() {
            // A gap separates consecutive arrivals; none follows the last.
            if index > 0 && context.load.request_rate.is_finite() {
                let gap = context
                    .arrivals
                    .exponential(1.0 / context.load.request_rate);
                tokio::time::sleep(Duration::from_secs_f64(gap)).await;
            }
            tasks.push(tokio::spawn(limit(row.clone(), Some(clock.now()))));
        }
        let mut records = Vec::with_capacity(tasks.len());
        for task in tasks {
            records.push(task.await?);
        }
        records
    };
    window(warmup, measured, offset)
}

/// The phases in which an update has ended: a change waiting for another phase
/// of it waits no longer.
const ENDED_PHASES: [&str; 3] = ["committed", "rolled_back", "abandoned"];
/// The deployment's events a timeline records, as the store's subscription
/// streams them: what its node, engines and updates log
/// (`log`), its engine processes' transitions (`process`) and its revisions
/// (`revision`); request and span events are the records' and profiles' own.
/// `time` is nanoseconds since the Unix epoch on the host's clock.
const EVENTS: &str = "SELECT CAST(time AS BIGINT) AS time, kind, labels, fields, revision \
     FROM events WHERE kind IN ('log', 'process', 'revision')";

/// What a timeline load acts on: the deployment's admin socket, its
/// processes, and the environment and directory a change's command runs in.
pub struct Deployment {
    pub admin_socket: Option<PathBuf>,
    /// The deployment's executable, which a package change runs as `serve <package>`.
    pub executable: Option<PathBuf>,
    pub pids: Arc<dyn Fn() -> Vec<u32> + Send + Sync>,
    pub working_directory: PathBuf,
    /// The whole environment the deployment's first process was started with
    /// ([`crate::spec::Launch::process_environment`]).
    pub environment: BTreeMap<std::ffi::OsString, std::ffi::OsString>,
}

/// The timeline record a load fills as it proceeds (so a failed load leaves
/// what it observed): `load_start`, the run's clock at t = 0; `clock_offset`,
/// the wall clock less it; `issue_end_s`; per change its declaration,
/// `issued_s`, `ended_s` and what responded to it (and, for a change that tests
/// an update's phase, `phase_at_s`, `phase_update` and `in_phase`, checked by
/// [`phase_order`]); and every deployment log, process and revision event with
/// `received_s` and, from its own time, `at_s`. Times ending in `_s` are
/// seconds from t = 0.
pub type Timeline = Arc<Mutex<Map<String, Value>>>;

/// Runs the warm-up, then the timeline load and its changes.
///
/// Requests are issued from t = 0 until `duration_s`, on while a change has not
/// ended, and for `settle_s` after the last one ended; request `n` takes row
/// `n mod rows`. At an unbounded rate the load is a closed loop of
/// `max_concurrency` streams, each issuing its next request when its last one
/// ended (`failure_delay_s` after it, when it failed); at a finite rate, arrivals are Poisson within the concurrency limit.
/// `cancelled` makes the record of a request a cancel change disconnected, from
/// its row and its submission time. `before_measure` runs between the warm-up
/// and t = 0. With `quiet_s`, the deployment is left without a request for
/// that long after the warm-up, before `before_measure`, and again once the
/// last stream ended; the timeline records each interval's wall-clock bounds
/// as `quiet` (`[{"start", "end"}]`, seconds since the UNIX epoch).
///
/// # Errors
///
/// [`WarmupFailure`]; the failure of `before_measure`, which starts no timed
/// request or change; or the failure of a submission, after every request,
/// change and the event subscription have been stopped.
pub async fn timeline(
    rows: &[Example],
    mut context: Driver<'_>,
    changes: &[Change],
    deployment: Option<Arc<Deployment>>,
    record: Timeline,
    cancelled: Arc<dyn Fn(Example, f64) -> Record + Send + Sync>,
    before_measure: impl Future<Output = Result<()>>,
) -> Result<Measurement> {
    let load = context.load.clone();
    let duration = load
        .duration_s
        .context("a timeline load states load.duration_s")?;
    let limit = limited(&context.submit, load.max_concurrency);
    let warmup = warm_up(
        rows,
        &limit,
        context.warmup_requests,
        context.warmup_rows.as_deref(),
        &*context.inspect,
    )
    .await?;
    quiet(&record, load.quiet_s).await;
    before_measure.await?;

    // Before t = 0, so that the search is no part of the measured load.
    let targets: BTreeMap<String, Option<(u32, String)>> = changes
        .iter()
        .filter_map(|change| match &change.action {
            Action::Signal {
                process,
                host: None,
                ..
            } => {
                let target = deployment
                    .as_deref()
                    .and_then(|deployment| signal_target(process, deployment).ok());
                Some((change.name.clone(), target))
            }
            _ => None,
        })
        .collect();
    let clock = context.clock;
    let start = clock.now();
    let offset = wall() - start;
    let since = move || clock.now() - start;
    {
        let mut timeline = lock(&record);
        timeline.insert("load_start".into(), start.into());
        timeline.insert("clock_offset".into(), offset.into());
        // A change's entry starts as the fields its declaration states.
        let entries: Vec<Value> = changes
            .iter()
            .map(|change| {
                let declared = serde_json::to_value(change)?;
                let mut entry = Map::new();
                for (key, value) in declared.as_object().into_iter().flatten() {
                    let empty = value.is_null() || value.as_array().is_some_and(Vec::is_empty);
                    if !empty {
                        entry.insert(key.clone(), value.clone());
                    }
                }
                Ok(Value::Object(entry))
            })
            .collect::<Result<_>>()?;
        timeline.insert("changes".into(), Value::Array(entries));
        timeline.insert("events".into(), Value::Array(Vec::new()));
    }

    let state = Arc::new(State::new(changes.len()));
    let issuing = {
        let state = Arc::clone(&state);
        let settle = load.settle_s;
        move || {
            let now = since();
            let inner = lock(&state.inner);
            now < duration || inner.pending > 0 || now < inner.last_end + settle
        }
    };

    let mut background: Vec<JoinHandle<()>> = Vec::new();
    for (index, change) in changes.iter().enumerate() {
        let change = change.clone();
        let state = Arc::clone(&state);
        let record = Arc::clone(&record);
        let deployment = deployment.clone();
        let target = targets.get(&change.name).cloned().flatten();
        let timeout = load.request_timeout_s;
        let names: Vec<String> = changes.iter().map(|change| change.name.clone()).collect();
        background.push(tokio::spawn(async move {
            let result = apply(
                &change,
                ChangeContext {
                    names: &names,
                    state: &state,
                    record: &record,
                    deployment: deployment.as_deref(),
                },
                target,
                timeout,
                since,
            )
            .await;
            let ended = since();
            {
                let mut timeline = lock(&record);
                if let Some(entry) = entry(&mut timeline, index) {
                    match result {
                        Ok(response) => entry.extend(response),
                        Err(error) => {
                            entry.insert("error".into(), format!("{error:#}").into());
                        }
                    }
                    entry.insert("ended_s".into(), ended.into());
                }
            }
            {
                let mut inner = lock(&state.inner);
                inner.pending -= 1;
                inner.last_end = inner.last_end.max(ended);
                inner.done.insert(change.name.clone());
            }
            state.notify();
        }));
    }
    let (stop_events_tx, stop_events_rx) = watch::channel(false);
    let event_task = deployment
        .as_ref()
        .and_then(|deployment| deployment.admin_socket.clone())
        .map(|socket| {
            let events = EventSubscription {
                socket,
                record: Arc::clone(&record),
                start,
                offset,
                state: Arc::clone(&state),
                clock,
                retry_interval: Duration::from_secs_f64(load.event_retry_s),
            };
            tokio::spawn(read_events(events, stop_events_rx))
        });

    let outputs: Arc<Mutex<BTreeMap<usize, Record>>> = Arc::new(Mutex::new(BTreeMap::new()));
    let counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let rows: Arc<Vec<Example>> = Arc::new(rows.to_vec());
    let mut requests: Vec<JoinHandle<()>> = Vec::new();
    let result: Result<()> = async {
        if load.request_rate.is_infinite() {
            let streams = load.max_concurrency.context("a closed loop's streams")?;
            let failure_delay = load.failure_delay_s;
            for _ in 0..streams {
                let (submit, rows, outputs, counter, state, cancelled) = (
                    Arc::clone(&context.submit),
                    Arc::clone(&rows),
                    Arc::clone(&outputs),
                    Arc::clone(&counter),
                    Arc::clone(&state),
                    Arc::clone(&cancelled),
                );
                let issuing = issuing.clone();
                requests.push(tokio::spawn(async move {
                    while issuing() {
                        let index = counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        let row = rows[index % rows.len()].clone();
                        let submitted = clock.now();
                        let request = tokio::spawn(submit(row.clone(), Some(submitted)));
                        lock(&state.inner)
                            .flight
                            .insert(index, request.abort_handle());
                        let output = match request.await {
                            Ok(record) => {
                                lock(&state.inner).flight.remove(&index);
                                state.notify();
                                record
                            }
                            // A request a cancel change disconnected ends with
                            // its cancelled record, and the stream goes on.
                            Err(error) => {
                                let was_disconnected = {
                                    let mut inner = lock(&state.inner);
                                    inner.flight.remove(&index);
                                    if error.is_cancelled() && inner.disconnected.contains(&index) {
                                        inner.aborted.insert(index);
                                        true
                                    } else {
                                        false
                                    }
                                };
                                state.notify();
                                if was_disconnected {
                                    cancelled(row, submitted)
                                } else {
                                    return;
                                }
                            }
                        };
                        let failed = !output.is_success() && !output.is_cancelled();
                        lock(&outputs).insert(index, output);
                        if failed {
                            tokio::time::sleep(Duration::from_secs_f64(failure_delay)).await;
                        }
                    }
                }));
            }
        } else {
            let mut schedule = Schedule::new(&load, &rows)?;
            while issuing() {
                let now = since();
                let (row, rate, switched_mix) = schedule.next(now);
                if let Some(name) = switched_mix {
                    mark_mix(&record, name, now);
                }
                let index = counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let limit = Arc::clone(&limit);
                let outputs = Arc::clone(&outputs);
                requests.push(tokio::spawn(async move {
                    let output = limit(row, Some(clock.now())).await;
                    lock(&outputs).insert(index, output);
                }));
                let gap = context.arrivals.exponential(1.0 / rate);
                tokio::time::sleep(Duration::from_secs_f64(gap)).await;
            }
            if schedule.has_started() {
                end_mix(&record, since());
            }
        }
        for request in requests.drain(..) {
            request.await?;
        }
        Ok(())
    }
    .await;
    // Every change has ended once issuing stopped; stop the event subscription
    // cleanly via cancellation and abort any remaining tasks on every path.
    let _ = stop_events_tx.send(true);
    for task in requests.iter().chain(&background) {
        task.abort();
    }
    for task in background {
        let _ = task.await;
    }
    if let Some(task) = event_task {
        let _ = task.await;
    }
    result?;
    quiet(&record, load.quiet_s).await;
    let last_end = lock(&state.inner).last_end;
    lock(&record).insert(
        "issue_end_s".into(),
        duration.max(last_end + load.settle_s).into(),
    );
    let measured: Vec<Record> = std::mem::take(&mut *lock(&outputs)).into_values().collect();
    window(warmup, measured, offset)
}

/// Leaves the deployment without a request for `seconds` and appends the
/// interval's wall-clock bounds to the timeline's `quiet` intervals; nothing
/// for no time.
async fn quiet(record: &Timeline, seconds: f64) {
    if seconds <= 0.0 {
        return;
    }
    let start = wall();
    tokio::time::sleep(Duration::from_secs_f64(seconds)).await;
    let interval = json!({"start": start, "end": wall()});
    let mut timeline = lock(record);
    match timeline.get_mut("quiet").and_then(Value::as_array_mut) {
        Some(intervals) => intervals.push(interval),
        None => {
            timeline.insert("quiet".into(), Value::Array(vec![interval]));
        }
    }
}

/// The arrivals of a timeline load at a finite rate over time: one mix of
/// every row at the load's rate, or the load's mixes in turn, repeated.
struct Schedule {
    /// The names of the mixes, empty for the one mix of every row.
    mixes: Vec<(String, f64, f64)>,
    /// Per mix, its rows in file order.
    rows: Vec<Vec<Example>>,
    /// The length of one turn through the mixes, in seconds.
    cycle: f64,
    /// Per mix, how many requests have been issued so far.
    issued: Vec<usize>,
    /// The index of the active mix, once issuing begins.
    current: Option<usize>,
}

impl Schedule {
    fn new(load: &Load, rows: &[Example]) -> Result<Self> {
        if load.mix.is_empty() {
            return Ok(Self {
                mixes: vec![(String::new(), f64::INFINITY, load.request_rate)],
                rows: vec![rows.to_vec()],
                cycle: f64::INFINITY,
                issued: vec![0],
                current: None,
            });
        }
        let mut mixes = Vec::new();
        let mut selected = Vec::new();
        for mix in &load.mix {
            let matching: Vec<Example> = rows
                .iter()
                .filter(|row| row.metadata.get("mix").and_then(Value::as_str) == Some(&mix.name))
                .cloned()
                .collect();
            ensure!(
                !matching.is_empty(),
                "no row's metadata.mix is {:?}",
                mix.name
            );
            mixes.push((mix.name.clone(), mix.duration_s, mix.request_rate));
            selected.push(matching);
        }
        let cycle = load.mix.iter().map(|mix| mix.duration_s).sum();
        let count = mixes.len();
        Ok(Self {
            mixes,
            rows: selected,
            cycle,
            issued: vec![0; count],
            current: None,
        })
    }

    /// Selects the next row, arrival rate, and newly entered stated mix name
    /// (if a transition occurred) at `at` seconds after the load's start.
    fn next(&mut self, at: f64) -> (Example, f64, Option<&str>) {
        let (mix, rate) = self.at(at);
        let switched = self.current != Some(mix);
        if switched {
            self.current = Some(mix);
        }
        let mix_rows = &self.rows[mix];
        let row = mix_rows[self.issued[mix] % mix_rows.len()].clone();
        self.issued[mix] += 1;
        let started_mix = switched.then(|| self.name(mix)).flatten();
        (row, rate, started_mix)
    }

    fn has_started(&self) -> bool {
        self.current.is_some()
    }

    /// The mix in force `at` seconds after the load's start, and its rate.
    fn at(&self, at: f64) -> (usize, f64) {
        if self.mixes.len() == 1 && self.cycle.is_infinite() {
            return (0, self.mixes[0].2);
        }
        let mut offset = at.rem_euclid(self.cycle);
        for (index, (_, duration, rate)) in self.mixes.iter().enumerate() {
            if offset < *duration {
                return (index, *rate);
            }
            offset -= duration;
        }
        let last = self.mixes.len() - 1;
        (last, self.mixes[last].2)
    }

    /// The name a stated mix is recorded under; `None` for every row at the
    /// load's rate.
    fn name(&self, index: usize) -> Option<&str> {
        (self.cycle.is_finite()).then(|| self.mixes[index].0.as_str())
    }
}

/// Records in the timeline's `mixes` that the mix `name` began `at` seconds
/// after the load's start, ending the one before it.
fn mark_mix(record: &Timeline, name: &str, at: f64) {
    end_mix(record, at);
    let mut timeline = lock(record);
    let mixes = timeline
        .entry("mixes")
        .or_insert_with(|| Value::Array(Vec::new()));
    if let Some(mixes) = mixes.as_array_mut() {
        mixes.push(json!({"name": name, "start_s": at}));
    }
}

/// Ends the timeline's open mix, if any, `at` seconds after the load's start.
fn end_mix(record: &Timeline, at: f64) {
    let mut timeline = lock(record);
    if let Some(last) = timeline
        .get_mut("mixes")
        .and_then(Value::as_array_mut)
        .and_then(|mixes| mixes.last_mut())
        .and_then(Value::as_object_mut)
        && !last.contains_key("end_s")
    {
        last.insert("end_s".into(), at.into());
    }
}

/// Mutable coordination state shared across timeline tasks under one mutex.
struct Bookkeeping {
    pending: usize,
    last_end: f64,
    done: BTreeSet<String>,
    /// The changes whose action has been issued.
    issued: BTreeSet<String>,
    /// A closed loop's requests in flight, by issue index.
    flight: BTreeMap<usize, tokio::task::AbortHandle>,
    /// The issue indices a cancel change disconnected.
    disconnected: BTreeSet<usize>,
    /// The disconnected indices whose requests the cancellation ended (a request
    /// may end on its own before its abort lands).
    aborted: BTreeSet<usize>,
}

/// What the timeline's tasks share: one mutex over mutable state and one
/// monotonic revision channel whose receivers never miss a transition.
struct State {
    inner: Mutex<Bookkeeping>,
    updates: watch::Sender<u64>,
}

impl State {
    fn new(pending: usize) -> Self {
        let (updates, _) = watch::channel(0);
        Self {
            inner: Mutex::new(Bookkeeping {
                pending,
                last_end: 0.0,
                done: BTreeSet::new(),
                issued: BTreeSet::new(),
                flight: BTreeMap::new(),
                disconnected: BTreeSet::new(),
                aborted: BTreeSet::new(),
            }),
            updates,
        }
    }

    fn subscribe(&self) -> watch::Receiver<u64> {
        self.updates.subscribe()
    }

    fn notify(&self) {
        self.updates.send_modify(|revision| *revision += 1);
    }
}

fn entry(timeline: &mut Map<String, Value>, index: usize) -> Option<&mut Map<String, Value>> {
    timeline
        .get_mut("changes")
        .and_then(Value::as_array_mut)
        .and_then(|changes| changes.get_mut(index))
        .and_then(Value::as_object_mut)
}

/// Shared timeline state and deployment handle observed by an active change task.
struct ChangeContext<'a> {
    names: &'a [String],
    state: &'a State,
    record: &'a Timeline,
    deployment: Option<&'a Deployment>,
}

/// Waits for a change's time, acts, and returns what responded to it.
///
/// A change `after` another without a `phase` acts `delay_s` after that change
/// ended. One with a `phase` tests that phase of the update the other change
/// issued: it waits until the other change was issued and the update reported
/// the phase (an update event from the other change's issue on), and acts
/// `delay_s` after the phase began, while the phase is still active: the other
/// change has not ended and no later phase of its update has been reported.
/// The phase's event time is recorded as `phase_at_s` and its update as
/// `phase_update`; [`phase_order`] checks the trace afterwards.
async fn apply(
    change: &Change,
    ctx: ChangeContext<'_>,
    target: Option<(u32, String)>,
    timeout_s: f64,
    since: impl Fn() -> f64,
) -> Result<Map<String, Value>> {
    let ChangeContext {
        names,
        state,
        record,
        deployment,
    } = ctx;
    let index = names
        .iter()
        .position(|name| name == &change.name)
        .context("the change among the timeline's")?;
    let mut active: Option<(String, Phase)> = None;
    let at = match &change.trigger {
        Trigger::At { at_s } => *at_s,
        Trigger::After {
            after,
            phase: None,
            delay_s,
        } => {
            let position = names
                .iter()
                .position(|name| name == after)
                .context("an earlier change")?;
            let mut updates = state.subscribe();
            loop {
                updates.borrow_and_update();
                if lock(&state.inner).done.contains(after) {
                    break;
                }
                ensure!(
                    updates.changed().await.is_ok(),
                    "timeline state closed while waiting for change {after}"
                );
            }
            let reference = entry(&mut lock(record), position)
                .cloned()
                .unwrap_or_default();
            ensure!(!reference.contains_key("error"), "change {after} failed");
            reference
                .get("ended_s")
                .and_then(Value::as_f64)
                .unwrap_or_default()
                + delay_s
        }
        Trigger::After {
            after,
            phase: Some(phase),
            delay_s,
        } => {
            let position = names
                .iter()
                .position(|name| name == after)
                .context("an earlier change")?;
            ensure!(
                deployment.is_some_and(|deployment| deployment.admin_socket.is_some()),
                "no admin socket reports the update's phases"
            );
            // The event may never come; the wait is bounded as a request.
            let reached = tokio::time::timeout(
                Duration::from_secs_f64(timeout_s),
                phase_reached(phase, after, position, state, record),
            )
            .await
            .map_err(|_| anyhow!("no event reported the phase {phase} within {timeout_s}s"))??;
            if let Some(entry) = entry(&mut lock(record), index) {
                entry.insert("phase_at_s".into(), reached.at_s.into());
                entry.insert("phase_update".into(), reached.update.clone());
            }
            let at = reached.at_s + delay_s;
            active = Some((after.clone(), reached));
            at
        }
    };
    tokio::time::sleep(Duration::from_secs_f64((at - since()).max(0.0))).await;
    if let Some((after, phase)) = &active {
        still_active(phase, after, state, record)?;
    }
    let issued = since();
    if let Some(entry) = entry(&mut lock(record), index) {
        entry.insert("issued_s".into(), issued.into());
    }
    lock(&state.inner).issued.insert(change.name.clone());
    state.notify();
    if let Action::Cancel { count, order } = change.action {
        return disconnect(count, order, state).await;
    }
    act(&change.action, deployment, timeout_s, target).await
}

/// The update phase an event reports: the `phase` of a `log` event of source
/// `update`.
fn update_phase(event: &Value) -> Option<&str> {
    (event["kind"] == "log" && event["labels"]["source"] == "update")
        .then(|| event["fields"]["phase"].as_str())
        .flatten()
}

/// An update's phase as an event reported it: its name, the event's time on the
/// load's clock, and the update's label (`null` when the event names none).
#[derive(Debug, Clone)]
struct Phase {
    name: String,
    at_s: f64,
    update: Value,
}

/// The update events of the timeline from `after_s` on, in the order they
/// arrived, each with its phase and time.
fn phase_events(timeline: &Map<String, Value>, after_s: f64) -> Vec<Phase> {
    timeline
        .get("events")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|event| {
            let at_s = event.get("at_s").and_then(Value::as_f64)?;
            let name = update_phase(event)?;
            (at_s >= after_s).then(|| Phase {
                name: name.to_owned(),
                at_s,
                update: event["labels"]["update"].clone(),
            })
        })
        .collect()
}

/// The first event, from the issue of change `after` (at `position`) on, that
/// reports `phase` of the update it began.
///
/// # Errors
///
/// When change `after` failed, ended before the update reported the phase, or
/// the update ended in another phase first.
async fn phase_reached(
    phase: &str,
    after: &str,
    position: usize,
    state: &State,
    record: &Timeline,
) -> Result<Phase> {
    let mut updates = state.subscribe();
    loop {
        updates.borrow_and_update();
        let (is_issued, ended) = {
            let inner = lock(&state.inner);
            (inner.issued.contains(after), inner.done.contains(after))
        };
        if is_issued {
            let timeline = lock(record);
            let reference = timeline
                .get("changes")
                .and_then(Value::as_array)
                .and_then(|changes| changes.get(position))
                .cloned()
                .unwrap_or_default();
            let issued = reference
                .get("issued_s")
                .and_then(Value::as_f64)
                .unwrap_or_default();
            // The update is the one whose first event follows the issue.
            let events = phase_events(&timeline, issued);
            let update = events.first().map(|event| event.update.clone());
            for event in events
                .into_iter()
                .filter(|event| Some(&event.update) == update.as_ref())
            {
                if event.name == phase {
                    return Ok(event);
                }
                if ENDED_PHASES.contains(&event.name.as_str()) {
                    bail!("the update ended {} before {phase}", event.name);
                }
            }
            ensure!(
                reference.get("error").is_none(),
                "change {after} failed before its update reported {phase}"
            );
            ensure!(
                !ended,
                "change {after} ended before its update reported {phase}"
            );
        }
        ensure!(
            updates.changed().await.is_ok(),
            "timeline state closed while waiting for phase {phase}"
        );
    }
}

/// Refuses to act once `phase` is over: change `after`, which began its update,
/// has ended, or the update has reported a later phase.
fn still_active(phase: &Phase, after: &str, state: &State, record: &Timeline) -> Result<()> {
    ensure!(
        !lock(&state.inner).done.contains(after),
        "change {after} ended before the change's time in its phase {}",
        phase.name
    );
    let timeline = lock(record);
    if let Some(next) = phase_events(&timeline, phase.at_s)
        .into_iter()
        .find(|event| event.update == phase.update && event.name != phase.name)
    {
        bail!(
            "the update left its phase {} for {} before the change's time",
            phase.name,
            next.name
        );
    }
    Ok(())
}

/// Checks the trace of every change that tests an update's phase: it was
/// issued while the phase was active, at or after the phase's event, before the
/// change that began the update ended, and before any later phase of that
/// update. Marks each such change's entry `in_phase` and returns whether all of
/// them were; `None` when no change states a phase.
pub fn phase_order(timeline: &mut Map<String, Value>) -> Option<bool> {
    let changes = timeline.get("changes").and_then(Value::as_array)?.clone();
    let verdicts: Vec<(usize, bool)> = changes
        .iter()
        .enumerate()
        .filter(|(_, change)| change.get("phase").is_some())
        .map(|(index, change)| {
            let reference = changes
                .iter()
                .find(|other| other["name"] == change["after"]);
            let (Some(phase_at), Some(issued), Some(ended)) = (
                change.get("phase_at_s").and_then(Value::as_f64),
                change.get("issued_s").and_then(Value::as_f64),
                reference
                    .and_then(|reference| reference.get("ended_s"))
                    .and_then(Value::as_f64),
            ) else {
                return (index, false);
            };
            let left = phase_events(timeline, phase_at).into_iter().any(|event| {
                event.update == change["phase_update"]
                    && Some(event.name.as_str()) != change["phase"].as_str()
                    && event.at_s <= issued
            });
            (index, phase_at <= issued && issued < ended && !left)
        })
        .collect();
    if verdicts.is_empty() {
        return None;
    }
    if let Some(entries) = timeline.get_mut("changes").and_then(Value::as_array_mut) {
        for (index, in_phase) in &verdicts {
            if let Some(entry) = entries.get_mut(*index).and_then(Value::as_object_mut) {
                entry.insert("in_phase".into(), (*in_phase).into());
            }
        }
    }
    Some(verdicts.iter().all(|(_, in_phase)| *in_phase))
}

/// Cancels `count` requests in flight at once, by issue order: aborting a
/// request's task closes its connection mid-stream, as a client that goes away
/// does.
async fn disconnect(count: usize, order: CancelOrder, state: &State) -> Result<Map<String, Value>> {
    // Select live requests, mark them disconnected, and take their abort
    // handles atomically under one lock to avoid TOCTOU races.
    let (chosen, handles) = {
        let mut inner = lock(&state.inner);
        let live: Vec<usize> = inner
            .flight
            .iter()
            .filter(|(_, task)| !task.is_finished())
            .map(|(index, _)| *index)
            .collect();
        ensure!(
            live.len() >= count,
            "{} streams are in flight, fewer than {count}",
            live.len()
        );
        let chosen: Vec<usize> = match order {
            CancelOrder::Oldest => live[..count].to_vec(),
            CancelOrder::Newest => live[live.len() - count..].to_vec(),
        };
        inner.disconnected.extend(chosen.iter().copied());
        let handles: Vec<tokio::task::AbortHandle> = chosen
            .iter()
            .filter_map(|index| inner.flight.get(index).cloned())
            .collect();
        (chosen, handles)
    };
    let mut updates = state.subscribe();
    for handle in &handles {
        handle.abort();
    }
    // The change ends once every stream has observed its request's exit and
    // removed it from `flight`.
    loop {
        updates.borrow_and_update();
        let finished = {
            let inner = lock(&state.inner);
            !chosen.iter().any(|index| inner.flight.contains_key(index))
        };
        if finished {
            break;
        }
        ensure!(
            updates.changed().await.is_ok(),
            "timeline state closed while waiting for cancelled streams"
        );
    }
    let ended: Vec<usize> = {
        let inner = lock(&state.inner);
        chosen
            .iter()
            .copied()
            .filter(|index| inner.aborted.contains(index))
            .collect()
    };
    let mut response = Map::new();
    if ended.len() != count {
        response.insert(
            "error".into(),
            format!(
                "{} requests ended before their cancellation",
                count - ended.len()
            )
            .into(),
        );
    }
    response.insert("cancelled".into(), json!(ended));
    Ok(response)
}

/// A change's action: a policy package applied, a signal, or a command.
async fn act(
    action: &Action,
    deployment: Option<&Deployment>,
    timeout_s: f64,
    target: Option<(u32, String)>,
) -> Result<Map<String, Value>> {
    match action {
        Action::Signal {
            signal,
            process,
            host: Some(host),
        } => signal_on_host(signal, process, host, timeout_s).await,
        Action::Package(package) => {
            let deployment = deployment.context("no deployment to change")?;
            // The update is the deployment's command run again on the next package: it ends once
            // the change converged (status 0), was refused or rolled back.
            let executable = deployment
                .executable
                .as_ref()
                .context("the deployment states no executable to run again")?;
            let command = vec![
                executable.to_string_lossy().into_owned(),
                "serve".to_owned(),
                package.clone(),
            ];
            run_command(&command, deployment, timeout_s).await
        }
        Action::Signal {
            signal,
            process,
            host: None,
        } => {
            let deployment = deployment.context("no deployment to change")?;
            let target = match target {
                Some((pid, line)) if command_line(pid).as_deref() == Some(line.as_str()) => {
                    (pid, line)
                }
                _ => signal_target(process, deployment)?,
            };
            let number = SIGNALS
                .iter()
                .find(|(name, _)| name == signal)
                .map(|(_, number)| *number)
                .context("a known signal")?;
            send_signal(target.0, number)?;
            let mut response = Map::new();
            response.insert("pid".into(), target.0.into());
            response.insert("cmdline".into(), target.1.into());
            Ok(response)
        }
        Action::Command(command) => {
            let deployment = deployment.context("no deployment to change")?;
            run_command(command, deployment, timeout_s).await
        }
        Action::Cancel { .. } => unreachable!("cancel actions are handled in apply"),
    }
}

/// Runs `argv` as the deployment's processes run, in their directory and with their
/// environment, within `timeout_s`: its exit status and output, with an error unless it
/// succeeded.
async fn run_command(
    argv: &[String],
    deployment: &Deployment,
    timeout_s: f64,
) -> Result<Map<String, Value>> {
    let mut command = tokio::process::Command::new(&argv[0]);
    command
        .args(&argv[1..])
        .current_dir(&deployment.working_directory)
        .env_clear()
        .envs(&deployment.environment)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    let output = tokio::time::timeout(Duration::from_secs_f64(timeout_s), command.output())
        .await
        .map_err(|_| anyhow!("the command outlived {timeout_s}s"))??;
    let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&output.stderr));
    let mut response = Map::new();
    response.insert("returncode".into(), output.status.code().into());
    response.insert("output".into(), text.into());
    if !output.status.success() {
        response.insert(
            "error".into(),
            format!("exit status {:?}", output.status.code()).into(),
        );
    }
    Ok(response)
}

/// Sends a signal to a process.
pub(crate) fn send_signal(pid: u32, signal: i32) -> Result<()> {
    service::signal_process(pid, signal).with_context(|| format!("signalling {pid}"))
}

/// Signals the one process on the change's host that its pattern matches,
/// through this program on that host (`hlse-eval signal-process`) over ssh in
/// batch mode, which never prompts. The pattern travels on its standard input, so
/// no command line on that host carries it.
async fn signal_on_host(
    signal: &str,
    process: &str,
    host: &str,
    timeout_s: f64,
) -> Result<Map<String, Value>> {
    use tokio::io::AsyncWriteExt;
    let mut child = tokio::process::Command::new("ssh")
        .args([
            "-o",
            "BatchMode=yes",
            host,
            "--",
            "hlse-eval",
            "signal-process",
        ])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .context("starting ssh")?;
    let request = serde_json::to_vec(&json!({"process": process, "signal": signal}))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(&request).await?;
    }
    let output = tokio::time::timeout(Duration::from_secs_f64(timeout_s), child.wait_with_output())
        .await
        .map_err(|_| anyhow!("ssh {host} outlived {timeout_s}s"))??;
    ensure!(
        output.status.success(),
        "ssh {host} exited with {}: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr).trim()
    );
    let matches: Vec<(u32, String)> = serde_json::from_slice(&output.stdout)?;
    ensure!(
        matches.len() == 1,
        "{} processes on {host} match {process:?}: {matches:?}",
        matches.len()
    );
    let mut response = Map::new();
    response.insert("host".into(), host.into());
    response.insert("pid".into(), matches[0].0.into());
    response.insert("cmdline".into(), matches[0].1.clone().into());
    Ok(response)
}

/// `hlse-eval signal-process`: reads `{"process": PATTERN, "signal": NAME}`
/// on standard input, signals the one process of this user, other than itself
/// and its parent, whose command line (its arguments joined by spaces) the
/// pattern matches, and prints every match as JSON.
///
/// # Errors
///
/// When the request does not parse or the signal fails.
pub fn signal_process() -> Result<()> {
    let request: Value = serde_json::from_reader(std::io::stdin())?;
    let pattern = regex::Regex::new(
        request
            .get("process")
            .and_then(Value::as_str)
            .context("a process pattern")?,
    )?;
    let name = request
        .get("signal")
        .and_then(Value::as_str)
        .context("a signal")?;
    let number = SIGNALS
        .iter()
        .find(|(known, _)| *known == name)
        .map(|(_, number)| *number)
        .context("a known signal")?;
    let own = std::process::id();
    let parent = std::os::unix::process::parent_id();
    let user = std::os::unix::fs::MetadataExt::uid(&std::fs::metadata("/proc/self")?);
    let mut matches: Vec<(u32, String)> = Vec::new();
    for entry in std::fs::read_dir("/proc")?.flatten() {
        let Some(pid) = entry
            .file_name()
            .to_str()
            .and_then(|name| name.parse::<u32>().ok())
        else {
            continue;
        };
        if pid == own || pid == parent {
            continue;
        }
        let Ok(metadata) = std::fs::metadata(entry.path()) else {
            continue;
        };
        if std::os::unix::fs::MetadataExt::uid(&metadata) != user {
            continue;
        }
        if let Some(line) =
            command_line(pid).filter(|line| !line.is_empty() && pattern.is_match(line))
        {
            matches.push((pid, line));
        }
    }
    if matches.len() == 1 {
        send_signal(matches[0].0, number)?;
    }
    println!("{}", serde_json::to_string(&matches)?);
    Ok(())
}

/// A process's arguments joined by spaces, while it runs.
fn command_line(pid: u32) -> Option<String> {
    let arguments = std::fs::read(format!("/proc/{pid}/cmdline")).ok()?;
    let trimmed = arguments.strip_suffix(b"\0").unwrap_or(&arguments);
    Some(
        String::from_utf8_lossy(
            &trimmed
                .iter()
                .map(|byte| if *byte == 0 { b' ' } else { *byte })
                .collect::<Vec<_>>(),
        )
        .into_owned(),
    )
}

/// The one process of the deployment a signal's pattern matches.
fn signal_target(process: &str, deployment: &Deployment) -> Result<(u32, String)> {
    let pattern = regex::Regex::new(process)?;
    let matches: Vec<(u32, String)> = (deployment.pids)()
        .into_iter()
        .filter_map(|pid| Some((pid, command_line(pid)?)))
        .filter(|(_, line)| pattern.is_match(line))
        .collect();
    ensure!(
        matches.len() == 1,
        "{} processes of the deployment match {process:?}: {matches:?}",
        matches.len()
    );
    matches.into_iter().next().context("one match")
}

/// Context for streaming deployment events into a timeline record.
struct EventSubscription {
    socket: PathBuf,
    record: Timeline,
    start: f64,
    offset: f64,
    state: Arc<State>,
    clock: Clock,
    retry_interval: Duration,
}

/// Reads the deployment's events ([`EVENTS`]) into the timeline until
/// cancelled: every one the store keeps, from its oldest, through the store's
/// subscription, `at_s` placing an event's own time on the load's clock. While
/// the admin socket does not respond or the stream breaks, the first error of
/// each outage is recorded and the subscription reopened after `retry_interval`
/// from the last message read.
async fn read_events(subscription_cfg: EventSubscription, mut stop: watch::Receiver<bool>) {
    let EventSubscription {
        socket,
        record,
        start,
        offset,
        state,
        clock,
        retry_interval,
    } = subscription_cfg;
    let mut after: Option<u64> = None;
    let mut failing = false;
    while !*stop.borrow() {
        let opened = tokio::select! {
            biased;
            changed = stop.changed() => {
                if changed.is_err() || *stop.borrow() {
                    return;
                }
                continue;
            }
            result = super::admin::Subscription::open(&socket, EVENTS, after) => result,
        };
        let error = match opened {
            Ok(mut subscription) => loop {
                let next = tokio::select! {
                    biased;
                    changed = stop.changed() => {
                        if changed.is_err() || *stop.borrow() {
                            return;
                        }
                        continue;
                    }
                    item = subscription.next() => item,
                };
                match next {
                    Ok(Some(message)) => {
                        failing = false;
                        after = Some(message.id);
                        let received = clock.now() - start;
                        if let Some(events) = lock(&record)
                            .get_mut("events")
                            .and_then(Value::as_array_mut)
                        {
                            for row in message.rows {
                                let mut event = row.as_object().cloned().unwrap_or_default();
                                event.insert("received_s".into(), received.into());
                                if let Some(time) = event.get("time").and_then(Value::as_f64) {
                                    event.insert(
                                        "at_s".into(),
                                        (time / 1e9 - offset - start).into(),
                                    );
                                }
                                events.push(Value::Object(event));
                            }
                        }
                        state.notify();
                    }
                    Ok(None) => break anyhow!("the event subscription ended"),
                    Err(error) => break error,
                }
            },
            Err(error) => error,
        };
        if !failing {
            let received = clock.now() - start;
            if let Some(events) = lock(&record)
                .get_mut("events")
                .and_then(Value::as_array_mut)
            {
                events.push(json!({"error": format!("{error:#}"), "received_s": received}));
            }
        }
        failing = true;
        tokio::select! {
            biased;
            changed = stop.changed() => {
                if changed.is_err() || *stop.borrow() {
                    return;
                }
            }
            () = tokio::time::sleep(retry_interval) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn state_wakeup_never_misses_transition_before_wait() {
        let state = Arc::new(State::new(1));
        let mut updates = state.subscribe();

        // Mark change "first" done and notify BEFORE the waiter calls `changed()`.
        {
            let mut inner = lock(&state.inner);
            inner.pending -= 1;
            inner.done.insert("first".to_owned());
        }
        state.notify();

        // A waiter that checks locked state after `borrow_and_update()` observes
        // the transition immediately without blocking.
        updates.borrow_and_update();
        assert!(lock(&state.inner).done.contains("first"));

        // A waiter whose `borrow_and_update()` ran before a later notification
        // wakes immediately on `changed()`.
        let mut later = state.subscribe();
        later.borrow_and_update();
        lock(&state.inner).done.insert("second".to_owned());
        state.notify();
        tokio::time::timeout(Duration::from_secs(1), later.changed())
            .await
            .expect("watch notification must not be lost")
            .expect("sender stays alive");
        assert!(lock(&state.inner).done.contains("second"));
    }

    #[tokio::test]
    async fn disconnect_cancels_atomically_and_wakes_without_polling() {
        let state = Arc::new(State::new(1));
        let request = tokio::spawn(std::future::pending::<()>());
        lock(&state.inner).flight.insert(0, request.abort_handle());

        let watcher = {
            let state = Arc::clone(&state);
            tokio::spawn(async move {
                let err = request.await.expect_err("request must be aborted");
                assert!(err.is_cancelled());
                {
                    let mut inner = lock(&state.inner);
                    inner.flight.remove(&0);
                    if inner.disconnected.contains(&0) {
                        inner.aborted.insert(0);
                    }
                }
                state.notify();
            })
        };

        let response = tokio::time::timeout(
            Duration::from_secs(2),
            disconnect(1, CancelOrder::Oldest, &state),
        )
        .await
        .expect("disconnect must wake via watch notification")
        .expect("disconnect succeeds");
        watcher.await.expect("watcher completes");

        assert_eq!(response.get("cancelled"), Some(&json!([0])));
        assert!(response.get("error").is_none());
    }
}
