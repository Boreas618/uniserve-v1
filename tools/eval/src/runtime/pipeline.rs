//! One measurement point, from its rows to its result bundle.
//!
//! A run fixes its task and rows before the measured window, warms up and primes
//! outside it, measures, inspects media after it, and writes the bundle:
//! `examples.jsonl`, `client.json`, the record streams (`warmup_requests`,
//! `priming_requests`, `requests` and `gpu_samples`, all `.jsonl`), the media
//! indices, `server_metrics.json`, a timeline load's `timeline.json` and
//! `stats.jsonl`, `summary.json`, `summary.md`, and `run.json`, the lifecycle
//! record written last as the bundle's commit marker. A run that fails still
//! writes its streams and a failed `run.json`.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Map, Value, json};
use service::lock;

use super::bundle::{Bundle, Spool};
use super::load::{self, Deployment};
use super::telemetry;
use crate::pyrandom::Random;
use crate::record::{Clock, Example, Record, rows_identity, wall};
use crate::spec::{DatasetKind, Direction, Metric, Point, TaskName};
use crate::task::Task;
use crate::transport::TaskRequest;

/// Sends each request to the replica with the fewest in flight, ties in rotation
/// after the last choice (an idle deployment receives requests round-robin): the
/// least-outstanding-requests policy of common HTTP load balancers.
pub struct Router {
    base_urls: Vec<String>,
    state: Mutex<(Vec<usize>, usize)>,
}

impl Router {
    pub fn new(base_urls: Vec<String>) -> Self {
        let count = base_urls.len();
        Self {
            base_urls,
            state: Mutex::new((vec![0; count], count.saturating_sub(1))),
        }
    }

    /// The chosen origin's index and URL, counted busy until [`Router::release`].
    fn acquire(&self) -> (usize, String) {
        let mut state = lock(&self.state);
        let count = state.0.len();
        let start = state.1;
        let index = (1..=count)
            .map(|offset| (start + offset) % count)
            .min_by_key(|candidate| state.0[*candidate])
            .unwrap_or(0);
        state.1 = index;
        state.0[index] += 1;
        (index, self.base_urls[index].clone())
    }

    fn release(&self, index: usize) {
        lock(&self.state).0[index] -= 1;
    }
}

/// The output length a row's request asks for: the row's, else the point's
/// `max_tokens`, else 0 (no limit).
fn requested_output_len(point: &Point, example: &Example) -> u64 {
    example
        .output_len
        .or(point.sampling.max_tokens)
        .unwrap_or(0)
}

/// The lifecycle record of the run's current state.
fn run_state(
    status: &str,
    point: &Point,
    started_at: f64,
    launch: &Value,
    selected: Option<&Value>,
    completed: Option<(f64, bool)>,
) -> Value {
    let mut state = json!({
        "status": status,
        "benchmark": point.name,
        "workload": point.workload(),
        "started_at": started_at,
        "launch": launch,
    });
    if let Some(selected) = selected {
        state["selected_rows"] = selected.clone();
    }
    if let Some((completed_at, valid)) = completed {
        state["completed_at"] = completed_at.into();
        state["valid"] = valid.into();
    }
    state
}

/// What a run measures against.
pub struct Target<'a> {
    pub base_urls: Vec<String>,
    /// Each origin's admin socket, in the order of `base_urls`: where its
    /// deployment's observations are read; `None` for a server that reports
    /// none.
    pub admin_sockets: Vec<Option<PathBuf>>,
    pub launch: Value,
    pub timeout: Option<Duration>,
    pub deployment: Option<Arc<Deployment>>,
    pub output: &'a Path,
}

/// Runs one point and writes its bundle; returns its summary. A point whose
/// validation fails returns normally with `validation.valid` false; one with
/// changes is valid only if every change applied (`changes_applied`) and every
/// change that tests an update's phase acted inside it (`changes_in_phase`).
///
/// # Errors
///
/// When the bundle or the media directory is not empty (nothing is written), or
/// the run fails, after the records collected so far and a failed `run.json`
/// are written.
pub async fn run_point(point: &Point, target: Target<'_>) -> Result<Value> {
    let output = target.output;
    ensure!(
        !std::fs::read_dir(output).is_ok_and(|mut entries| entries.next().is_some()),
        "result directory is not empty: {}",
        output.display()
    );
    // Measured videos are named by request id, which every run of the point
    // shares: a run that found another's would keep a video it did not produce.
    if let Some(media) = point
        .video
        .media_dir
        .as_deref()
        .filter(|media| !media.is_empty())
    {
        ensure!(
            !std::fs::read_dir(media).is_ok_and(|mut entries| entries.next().is_some()),
            "media directory is not empty: {media}"
        );
    }
    let bundle = Bundle::create(output)?;
    let started_at = wall();
    for stream in [
        "warmup_requests.jsonl",
        "priming_requests.jsonl",
        "requests.jsonl",
        "gpu_samples.jsonl",
    ] {
        bundle.write_jsonl(stream, &[])?;
    }
    bundle.write_json(
        "run.json",
        &run_state("preparing", point, started_at, &target.launch, None, None),
    )?;
    let state = Arc::new(Mutex::new(Collection::default()));
    let result = measure(point, &target, &bundle, started_at, &state).await;
    match result {
        Ok(summary) => Ok(summary),
        Err(error) => {
            let collected = std::mem::take(&mut *lock(&state));
            let mut failure = run_state(
                "failed",
                point,
                started_at,
                &target.launch,
                collected.selected.as_ref(),
                Some((wall(), false)),
            );
            failure["error"] = json!({"type": error_type(&error), "message": format!("{error:#}")});
            if let Some(gpu) = &collected.gpu_summary {
                failure["gpu_storage"] = gpu.clone();
            }
            // Persisting the streams may fail again when persisting them was the
            // failure: that second error is recorded, and the first propagates.
            let persisted = async {
                if let Some(spool) = collected.spool {
                    tokio::task::spawn_blocking(move || spool.finish())
                        .await
                        .context("joining spool finalization")??;
                }
                bundle.write_jsonl("gpu_samples.jsonl", &collected.gpu_samples)?;
                write_records(
                    &bundle,
                    "warmup_requests.jsonl",
                    &mut lock(&collected.warmup),
                    None,
                )?;
                write_records(
                    &bundle,
                    "priming_requests.jsonl",
                    &mut lock(&collected.priming),
                    None,
                )?;
                // A spooled load's records are on disk already.
                if !spooled(point) {
                    write_records(
                        &bundle,
                        "requests.jsonl",
                        &mut lock(&collected.measured),
                        point.video.media_dir.as_deref(),
                    )?;
                }
                if point.load.timeline() {
                    bundle.write_json(
                        "timeline.json",
                        &Value::Object(lock(&collected.timeline).clone()),
                    )?;
                }
                if !collected.buckets.is_empty() {
                    bundle.write_jsonl("stats.jsonl", &collected.buckets)?;
                }
                Ok::<(), anyhow::Error>(())
            }
            .await;
            if let Err(artifact) = persisted {
                failure["artifact_error"] =
                    json!({"type": error_type(&artifact), "message": format!("{artifact:#}")});
            }
            bundle.write_json("run.json", &failure)?;
            Err(error)
        }
    }
}

/// Whether a point's measured records go to disk as their requests end: a
/// timeline load of a task whose responses carry no media.
fn spooled(point: &Point) -> bool {
    point.load.timeline() && matches!(point.task, TaskName::Text | TaskName::Gsm8k)
}

fn error_type(error: &anyhow::Error) -> &'static str {
    if error.downcast_ref::<load::WarmupFailure>().is_some() {
        "WarmupFailure"
    } else {
        "Error"
    }
}

/// What a run has collected, which a failure persists.
#[derive(Default)]
struct Collection {
    selected: Option<Value>,
    spool: Option<Spool>,
    warmup: Arc<Mutex<Vec<Record>>>,
    priming: Arc<Mutex<Vec<Record>>>,
    measured: Arc<Mutex<Vec<Record>>>,
    timeline: load::Timeline,
    /// A timeline load's `stats` rows, each with its origin.
    buckets: Vec<Value>,
    gpu_samples: Vec<Value>,
    gpu_summary: Option<Value>,
}

/// The part of a run a request belongs to: the warm-up, the queue priming, or
/// the measured load.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Phase {
    Warmup,
    Priming,
    Measured,
}

/// Requests prepared before the measured window, each bound to the phase and
/// the row it was built from: a row of one phase never sends the request of
/// another phase's row, even one with the same ID.
#[derive(Default)]
struct Prepared {
    requests: std::collections::HashMap<(Phase, String), (Example, TaskRequest)>,
}

impl Prepared {
    fn insert(&mut self, phase: Phase, row: &Example, request: TaskRequest) {
        self.requests
            .insert((phase, row.id.clone()), (row.clone(), request));
    }

    /// The request prepared for `row` in `phase`, when it was built from this
    /// very row; `None` sends a request built from the row itself.
    fn get(&self, phase: Phase, row: &Example) -> Option<&TaskRequest> {
        self.requests
            .get(&(phase, row.id.clone()))
            .filter(|(prepared, _)| prepared == row)
            .map(|(_, request)| request)
    }
}

/// The excluded rows of a manifest, every one in its frozen order.
fn manifest_rows(point: &Point, path: Option<&str>) -> Result<Option<Vec<Example>>> {
    let Some(path) = path.filter(|path| !path.is_empty()) else {
        return Ok(None);
    };
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
    let count = text.lines().filter(|line| !line.trim().is_empty()).count();
    let mut excluded = point.clone();
    excluded.dataset = "jsonl".into();
    excluded.dataset_path = Some(path.to_owned());
    excluded.load.num_prompts = count;
    Ok(Some(crate::dataset::load(&excluded)?))
}

/// Inputs prepared before the measured window opens.
struct PreparedRun {
    timeout: Duration,
    origins: Vec<String>,
    task: Arc<Task>,
    rows: Vec<Example>,
    warmup_rows: Option<Vec<Example>>,
    priming_rows: Option<Vec<Example>>,
    tokenizer: Option<Arc<tokenizers::Tokenizer>>,
    requests: Arc<Prepared>,
    selected: Value,
}

/// Outputs of the active load stage handed to finalization.
struct ExecutedRun {
    client: reqwest::Client,
    stores: Vec<(String, Option<PathBuf>)>,
    metrics_before: Map<String, Value>,
    measurement: load::Measurement,
    sampler: telemetry::GpuSampler,
}

async fn measure(
    point: &Point,
    target: &Target<'_>,
    bundle: &Bundle,
    started_at: f64,
    collected: &Arc<Mutex<Collection>>,
) -> Result<Value> {
    let prepared = prepare_run(point, target, bundle, started_at, collected)?;
    let executed = execute_load(point, target, bundle, &prepared, collected).await?;
    finalize_run(
        point, target, bundle, started_at, &prepared, executed, collected,
    )
    .await
}

/// Validates origins, loads the tokenizer and corpus once, pre-builds any video
/// requests, and writes the pre-run bundle metadata.
fn prepare_run(
    point: &Point,
    target: &Target<'_>,
    bundle: &Bundle,
    started_at: f64,
    collected: &Arc<Mutex<Collection>>,
) -> Result<PreparedRun> {
    let timeout = target
        .timeout
        .unwrap_or(Duration::from_secs_f64(point.load.request_timeout_s));
    let origins: Vec<String> = target
        .base_urls
        .iter()
        .map(|url| url.trim_end_matches('/').to_owned())
        .collect();
    ensure!(
        !origins.is_empty(),
        "a deployment requires at least one origin"
    );

    // Load the tokenizer once and share it between dataset construction and metrics.
    let tokenizer = if DatasetKind::of(&point.dataset)?.requires_tokenizer() {
        Some(Arc::new(crate::dataset::tokenizer(
            point
                .tokenizer
                .as_deref()
                .filter(|name| !name.is_empty())
                .unwrap_or(&point.model),
        )?))
    } else {
        None
    };

    // The task and the rows are fixed before the measured window opens.
    let task = Arc::new(Task::new(point.clone()));
    let rows = crate::dataset::load_with_tokenizer(point, tokenizer.as_deref())?;
    let mut ids: Vec<&str> = rows.iter().map(|row| row.id.as_str()).collect();
    ids.sort_unstable();
    ids.dedup();
    ensure!(
        ids.len() == rows.len(),
        "request IDs must be unique within a manifest"
    );
    let warmup_rows = manifest_rows(point, point.load.warmup_manifest.as_deref())?;
    let priming_rows = manifest_rows(point, point.load.priming_manifest.as_deref())?;

    // A video row's request reads its media now, outside every slot. Each phase
    // keeps the requests of its own rows: a warm-up without a manifest sends
    // the first row of the load it precedes (the priming's, else the measured
    // load's).
    let mut requests = Prepared::default();
    if point.task == TaskName::Video {
        let warmup: Vec<&Example> = match (&warmup_rows, &priming_rows) {
            (Some(warmup), _) => warmup.iter().collect(),
            (None, Some(priming)) => priming.first().into_iter().collect(),
            (None, None) => rows.first().into_iter().collect(),
        };
        for (phase, phase_rows) in [
            (Phase::Measured, rows.iter().collect::<Vec<_>>()),
            (Phase::Warmup, warmup),
            (Phase::Priming, priming_rows.iter().flatten().collect()),
        ] {
            for row in phase_rows {
                requests.insert(phase, row, task.build_request(row)?);
            }
        }
    }
    let selected = rows_identity(&rows);
    lock(collected).selected = Some(selected.clone());
    bundle.write_jsonl(
        "examples.jsonl",
        &rows.iter().map(Example::as_value).collect::<Vec<_>>(),
    )?;
    bundle.write_json(
        "client.json",
        &json!({
            "request_timeout_s": timeout.as_secs_f64(),
            "connection_limits": Value::Null,
            "keepalive_expiry_s": Value::Null,
            "media_buffer": "host_storage",
            "warmup_rows": rows_identity(warmup_rows.as_deref().unwrap_or_default()),
            "priming_rows": rows_identity(priming_rows.as_deref().unwrap_or_default()),
        }),
    )?;
    bundle.write_json(
        "run.json",
        &run_state(
            "running",
            point,
            started_at,
            &target.launch,
            Some(&selected),
            None,
        ),
    )?;
    Ok(PreparedRun {
        timeout,
        origins,
        task,
        rows,
        warmup_rows,
        priming_rows,
        tokenizer,
        requests: Arc::new(requests),
        selected,
    })
}

/// Runs warm-up, optional priming, and the measured load under GPU sampling.
async fn execute_load(
    point: &Point,
    target: &Target<'_>,
    bundle: &Bundle,
    prepared: &PreparedRun,
    collected: &Arc<Mutex<Collection>>,
) -> Result<ExecutedRun> {
    let router = Arc::new(Router::new(prepared.origins.clone()));

    // One client, an unbounded pool: the only client-side limit on requests in
    // flight is the load's max_concurrency. An idle connection is dropped after
    // 2 s, before the servers measured close theirs (uvicorn's keep-alive of 5 s
    // in vLLM and SGLang): a request sent on a connection the server is closing
    // meets a reset that no server caused. The client sets no TCP user timeout
    // (reqwest's default aborts a connection whose sent bytes stay unacknowledged
    // for 30 s): a server that is slow to read a large request body under a burst
    // has not failed the request, which only the point's `request_timeout_s` bounds.
    let builder = reqwest::Client::builder()
        .pool_max_idle_per_host(usize::MAX)
        .pool_idle_timeout(Duration::from_secs(2));
    #[cfg(target_os = "linux")]
    let builder = builder.tcp_user_timeout(None);
    let client = builder.build()?;
    let clock = Clock::new();
    let (warmup_records, priming_records, measured_records) = {
        let collected = lock(collected);
        (
            Arc::clone(&collected.warmup),
            Arc::clone(&collected.priming),
            Arc::clone(&collected.measured),
        )
    };
    // A timeline load of text writes each measured record to `requests.jsonl`
    // as its request ends and keeps only what the metrics read, so the
    // driver's memory stays bounded over a run of hours.
    let spool: Option<Spool> = spooled(point)
        .then(|| bundle.spool("requests.jsonl"))
        .transpose()?;
    lock(collected).spool = spool.clone();

    let make_submit = |measured_phase: Phase| -> load::Submit {
        let (client, router, task, requests) = (
            client.clone(),
            Arc::clone(&router),
            Arc::clone(&prepared.task),
            Arc::clone(&prepared.requests),
        );
        let spool = (measured_phase == Phase::Measured)
            .then(|| spool.clone())
            .flatten();
        let timeout = prepared.timeout;
        Arc::new(move |example: Example, scheduled: Option<f64>| {
            let spool = spool.clone();
            let (client, router, task, requests) = (
                client.clone(),
                Arc::clone(&router),
                Arc::clone(&task),
                Arc::clone(&requests),
            );
            Box::pin(async move {
                let phase = if scheduled.is_none() {
                    Phase::Warmup
                } else {
                    measured_phase
                };
                let request = match requests.get(phase, &example) {
                    Some(request) => Ok(request.clone()),
                    None => task.build_request(&example),
                };
                // Routing happens inside the slot: a request waits on its replica
                // as on any queueing server.
                let (index, base_url) = router.acquire();
                let record = match request {
                    Ok(request) => {
                        crate::transport::send(
                            crate::transport::Send {
                                client: &client,
                                clock: &clock,
                                base_url: &base_url,
                                example: &example,
                                task: task.point.task.as_str(),
                                prompt_len: example.prompt_len.unwrap_or(0),
                                output_len: requested_output_len(&task.point, &example),
                                scheduled_time: scheduled,
                                timeout,
                            },
                            &request,
                        )
                        .await
                    }
                    Err(error) => {
                        let mut record = Record::start(
                            &example,
                            task.point.task.as_str(),
                            &clock,
                            &task.point.endpoint,
                            &base_url,
                            scheduled,
                            0,
                            requested_output_len(&task.point, &example),
                            None,
                        );
                        record.mark_transport_failure(&clock, &error);
                        record
                    }
                };
                router.release(index);
                if phase == Phase::Measured
                    && let Some(spool) = &spool
                {
                    spool.write(&record.to_value());
                    return record.spooled();
                }
                record
            })
        })
    };
    let cancelled: Arc<dyn Fn(Example, f64) -> Record + Send + Sync> = {
        let task = Arc::clone(&prepared.task);
        let spool = spool.clone();
        Arc::new(move |example: Example, submitted: f64| {
            let record = Record::cancelled(
                &example,
                task.point.task.as_str(),
                &task.point.endpoint,
                submitted,
                requested_output_len(&task.point, &example),
                &clock,
            );
            if let Some(spool) = &spool {
                spool.write(&record.to_value());
                return record.spooled();
            }
            record
        })
    };
    let inspect: load::Inspect = {
        let task = Arc::clone(&prepared.task);
        Box::new(move |records: &mut [Record]| {
            if task.point.task == TaskName::Video {
                for record in records {
                    task.inspect_output(record);
                }
            }
        })
    };

    // Each origin's store: its counters' totals just before the measured
    // window, and, for a timeline load, the wall clock its rows are kept from.
    // A reading that fails ends the load before its window opens.
    let stores: Vec<(String, Option<PathBuf>)> = prepared
        .origins
        .iter()
        .cloned()
        .zip(target.admin_sockets.iter().cloned())
        .collect();
    let metrics_before: Arc<Mutex<Map<String, Value>>> = Arc::new(Mutex::new(Map::new()));
    let measured_from: Arc<Mutex<f64>> = Arc::new(Mutex::new(0.0));
    let snapshot = {
        let (client, stores, metrics_before, measured_from) = (
            client.clone(),
            stores.clone(),
            Arc::clone(&metrics_before),
            Arc::clone(&measured_from),
        );
        let timeout = prepared.timeout;
        async move {
            let totals = server_totals(&client, &stores, timeout).await?;
            *lock(&metrics_before) = totals;
            *lock(&measured_from) = wall();
            Ok(())
        }
    };

    // Sampling spans the excluded requests and the measured window, narrowed to
    // the GPUs the deployment selected when known.
    let mut sampler = telemetry::GpuSampler::start(launch_gpu_selectors(&target.launch));
    let mut arrivals = Random::numpy(u32::try_from(point.load.seed).context("a 32-bit load seed")?);
    let measurement: Result<load::Measurement> = async {
        let mut warmup_corpus = prepared.warmup_rows.clone();
        if let Some(priming) = &prepared.priming_rows {
            // The shape warm-up precedes the queue priming; priming has no pause
            // after it, and its inspection waits for the measurement.
            let primed = load::run(
                priming,
                load::Driver {
                    load: &crate::spec::Load {
                        request_rate: f64::INFINITY,
                        ..point.load.clone()
                    },
                    submit: make_submit(Phase::Priming),
                    clock,
                    arrivals: Random::numpy(0),
                    warmup_requests: point.load.warmup_requests,
                    warmup_rows: warmup_corpus.take(),
                    // The priming requests' records are not inspected.
                    inspect: Box::new(|_: &mut [Record]| {}),
                },
                async { Ok(()) },
            )
            .await?;
            *lock(&warmup_records) = primed.warmup;
            let priming_failed = !primed.measured.iter().all(Record::is_success);
            let failure_records = priming_failed.then(|| primed.measured.clone());
            *lock(&priming_records) = primed.measured;
            if let Some(records) = failure_records {
                bail!(load::WarmupFailure { records });
            }
            warmup_corpus = Some(Vec::new());
        }
        let context = load::Driver {
            load: &point.load,
            submit: make_submit(Phase::Measured),
            clock,
            arrivals: std::mem::replace(&mut arrivals, Random::numpy(0)),
            warmup_requests: if prepared.priming_rows.is_some() {
                0
            } else {
                point.load.warmup_requests
            },
            warmup_rows: warmup_corpus,
            inspect,
        };
        if point.load.timeline() {
            let timeline = Arc::clone(&lock(collected).timeline);
            load::timeline(
                &prepared.rows,
                context,
                &point.changes,
                target.deployment.clone(),
                timeline,
                Arc::clone(&cancelled),
                snapshot,
            )
            .await
        } else {
            load::run(&prepared.rows, context, snapshot).await
        }
    }
    .await;
    sampler.stop();
    // A timeline load keeps what each store bucketed from its start on, from
    // the start of the second it began in. They are read once the window
    // opened, whether or not the load then succeeded, and a failed read fails
    // a point whose load succeeded.
    let opened = *lock(&measured_from) > 0.0;
    let bucketed = if point.load.timeline() && opened {
        let from = (*lock(&measured_from) * 1e9) as i64;
        let from = from - from.rem_euclid(1_000_000_000);
        server_buckets(&stores, from, prepared.timeout)
            .await
            .map(|rows| lock(collected).buckets = rows)
    } else {
        Ok(())
    };
    {
        let mut collected = lock(collected);
        collected.gpu_samples = sampler.records();
        collected.gpu_summary = sampler.summary();
    }
    let measurement = match measurement {
        Ok(measurement) => measurement,
        Err(error) => {
            if let Some(failure) = error.downcast_ref::<load::WarmupFailure>() {
                let mut warmup = lock(&warmup_records);
                if warmup.is_empty() && lock(&priming_records).is_empty() {
                    *warmup = failure.records.clone();
                }
            }
            return Err(error);
        }
    };
    if let Err(error) = bucketed {
        if prepared.priming_rows.is_none() {
            *lock(&warmup_records) = measurement.warmup;
        }
        if !spooled(point) {
            *lock(&measured_records) = measurement.measured;
        }
        return Err(error);
    }
    let metrics_before = std::mem::take(&mut *lock(&metrics_before));
    Ok(ExecutedRun {
        client,
        stores,
        metrics_before,
        measurement,
        sampler,
    })
}

/// Inspects video outputs, computes summary/validation, and writes all bundle
/// artifacts ending with `run.json`.
async fn finalize_run(
    point: &Point,
    target: &Target<'_>,
    bundle: &Bundle,
    started_at: f64,
    prepared: &PreparedRun,
    executed: ExecutedRun,
    collected: &Arc<Mutex<Collection>>,
) -> Result<Value> {
    let ExecutedRun {
        client,
        stores,
        metrics_before,
        mut measurement,
        sampler,
    } = executed;
    let (warmup_records, priming_records, measured_records) = {
        let collected = lock(collected);
        (
            Arc::clone(&collected.warmup),
            Arc::clone(&collected.priming),
            Arc::clone(&collected.measured),
        )
    };
    if prepared.priming_rows.is_none() {
        *lock(&warmup_records) = std::mem::take(&mut measurement.warmup);
    }
    let mut records = std::mem::take(&mut measurement.measured);
    if point.task == TaskName::Video {
        for record in records.iter_mut().chain(lock(&priming_records).iter_mut()) {
            prepared.task.inspect_output(record);
        }
    }
    // Counters and provenance after the window. If a post-window read fails,
    // move `records` into `collected.measured` so `run_point`'s failure handler
    // persists them without ever cloning on the happy path.
    let metrics_after = match server_totals(&client, &stores, prepared.timeout).await {
        Ok(after) => after,
        Err(error) => {
            if !spooled(point) {
                *lock(&measured_records) = records;
            }
            return Err(error);
        }
    };
    let server_version = version(&client, &prepared.origins[0]).await;

    // A request a cancel change disconnected is the change's doing: counted
    // apart, left out of the metrics and the validation.
    let served: Vec<&Record> = records
        .iter()
        .filter(|record| !record.is_cancelled())
        .collect();
    let mut timeline = lock(&lock(collected).timeline).clone();
    // Whether each change that tests an update's phase acted inside it, as the
    // trace's own times show.
    let in_phase = load::phase_order(&mut timeline);
    let mut extra_checks: Vec<(&'static str, bool)> = Vec::new();
    {
        let priming = lock(&priming_records);
        if !priming.is_empty() {
            extra_checks.push(("priming_valid", priming.iter().all(Record::is_success)));
        }
    }
    // A run of changes that did not all apply is not a run of its point.
    if !point.changes.is_empty() {
        let applied = timeline
            .get("changes")
            .and_then(Value::as_array)
            .is_some_and(|changes| {
                changes
                    .iter()
                    .all(|entry| entry.get("issued_s").is_some() && entry.get("error").is_none())
            });
        extra_checks.push(("changes_applied", applied));
        if let Some(in_phase) = in_phase {
            extra_checks.push(("changes_in_phase", in_phase));
        }
    }
    let mut summary = match build_summary(
        point,
        &prepared.origins,
        &served,
        measurement.duration_s,
        &prepared.task,
        &prepared.selected,
        prepared.tokenizer.as_deref(),
        server_version.as_ref(),
        &target.launch,
        &extra_checks,
    ) {
        Ok(summary) => summary,
        Err(error) => {
            if !spooled(point) {
                *lock(&measured_records) = records;
            }
            return Err(error);
        }
    };
    if !point.changes.is_empty() {
        summary["cancelled_count"] = (records.len() - served.len()).into();
    }
    if let Some(gpu) = sampler.summary() {
        summary["gpu_storage"] = gpu;
    }
    let retained: usize = lock(&warmup_records)
        .iter()
        .chain(lock(&priming_records).iter())
        .chain(records.iter())
        .map(Record::video_body_bytes)
        .sum();
    summary["client"] = json!({"peak_rss_bytes": peak_rss(), "retained_body_bytes": retained});
    // The window's utilization of the GPUs the server was launched on, and the
    // counters the window advanced.
    summary["gpu_utilization"] = sampler
        .window_utilization(
            measurement.window_start,
            measurement.window_end,
            launch_gpus(&target.launch).as_deref(),
        )
        .unwrap_or(Value::Null);
    summary["server_metrics"] = Value::Object(
        prepared
            .origins
            .iter()
            .map(|origin| {
                (
                    origin.clone(),
                    telemetry::window_summary(
                        metrics_before.get(origin).and_then(Value::as_object),
                        metrics_after.get(origin).and_then(Value::as_object),
                    ),
                )
            })
            .collect(),
    );

    // The lifecycle record follows every result artifact: the bundle's commit.
    write_records(
        bundle,
        "warmup_requests.jsonl",
        &mut lock(&warmup_records),
        None,
    )?;
    write_records(
        bundle,
        "priming_requests.jsonl",
        &mut lock(&priming_records),
        None,
    )?;
    let spool = lock(collected).spool.take();
    match spool {
        Some(spool) => {
            tokio::task::spawn_blocking(move || spool.finish())
                .await
                .context("joining spool finalization")??;
        }
        None => write_records(
            bundle,
            "requests.jsonl",
            &mut records,
            point.video.media_dir.as_deref(),
        )?,
    }
    bundle.write_jsonl("gpu_samples.jsonl", &sampler.records())?;
    bundle.write_json(
        "server_metrics.json",
        &json!({"before": metrics_before, "after": metrics_after}),
    )?;
    if point.load.timeline() {
        bundle.write_json("timeline.json", &Value::Object(timeline))?;
        let buckets = std::mem::take(&mut lock(collected).buckets);
        bundle.write_jsonl("stats.jsonl", &buckets)?;
    }
    bundle.write_json("summary.json", &summary)?;
    bundle.write_text("summary.md", &render_markdown(&summary))?;
    let valid = summary["validation"]["valid"].as_bool().unwrap_or(false);
    bundle.write_json(
        "run.json",
        &run_state(
            "completed",
            point,
            started_at,
            &target.launch,
            Some(&prepared.selected),
            Some((wall(), valid)),
        ),
    )?;
    Ok(summary)
}

/// Each origin's counter totals ([`telemetry::totals`]), each read within
/// `within` from the exposition of the deployment's store; `null` for an
/// origin without an admin socket, a server that reports no observation store.
///
/// # Errors
///
/// When an origin's store refuses the read or does not respond within
/// `within`: the point's telemetry would be missing, so the point fails.
async fn server_totals(
    client: &reqwest::Client,
    stores: &[(String, Option<PathBuf>)],
    within: Duration,
) -> Result<Map<String, Value>> {
    let mut totals = Map::new();
    for (origin, socket) in stores {
        let read = match socket {
            Some(_) => Value::Object(
                telemetry::totals(client, origin, within)
                    .await
                    .with_context(|| format!("reading the counter totals of {origin}"))?,
            ),
            None => Value::Null,
        };
        totals.insert(origin.clone(), read);
    }
    Ok(totals)
}

/// Every origin's `stats` rows from `from_ns` on ([`telemetry::buckets`]),
/// each with its `origin`, each store read within `within`.
///
/// # Errors
///
/// When an origin's store refuses the read or does not respond within
/// `within`.
async fn server_buckets(
    stores: &[(String, Option<PathBuf>)],
    from_ns: i64,
    within: Duration,
) -> Result<Vec<Value>> {
    let mut rows = Vec::new();
    for (origin, socket) in stores {
        let Some(socket) = socket else { continue };
        let read = telemetry::buckets(socket, from_ns, within)
            .await
            .with_context(|| format!("reading the stats rows of {origin}"))?;
        rows.extend(read.into_iter().map(|mut row| {
            row["origin"] = origin.clone().into();
            row
        }));
    }
    Ok(rows)
}

/// The process's peak resident memory in bytes.
fn peak_rss() -> u64 {
    // SAFETY: getrusage(2) fills the structure it is given.
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: as above, on a valid pointer.
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &raw mut usage) };
    u64::try_from(usage.ru_maxrss).unwrap_or(0) * 1024
}

/// The GPU selectors (`CUDA_VISIBLE_DEVICES` entries) across a launch and any
/// replicas: `None` when any replica leaves `CUDA_VISIBLE_DEVICES` unset or
/// empty (meaning all host GPUs are visible).
fn launch_gpu_selectors(launch: &Value) -> Option<Vec<String>> {
    let entries: Vec<&Value> = match launch.get("replicas").and_then(Value::as_array) {
        Some(replicas) if !replicas.is_empty() => replicas.iter().collect(),
        _ => vec![launch],
    };
    let mut selectors = Vec::new();
    for entry in entries {
        let raw = entry
            .get("environment")?
            .get("CUDA_VISIBLE_DEVICES")?
            .as_str()?;
        let items: Vec<&str> = raw
            .split(',')
            .map(str::trim)
            .filter(|item| !item.is_empty())
            .collect();
        if items.is_empty() {
            return None;
        }
        for item in items {
            if !selectors.iter().any(|seen| seen == item) {
                selectors.push(item.to_owned());
            }
        }
    }
    (!selectors.is_empty()).then_some(selectors)
}

/// The GPU indices a launch selected with `CUDA_VISIBLE_DEVICES` across all
/// replicas: `None` for a UUID selector or none, which selects every sampled
/// GPU.
fn launch_gpus(launch: &Value) -> Option<Vec<u32>> {
    launch_gpu_selectors(launch)?
        .into_iter()
        .map(|item| item.parse().ok())
        .collect()
}

/// The server's `GET /version` object, when it serves one.
async fn version(client: &reqwest::Client, base_url: &str) -> Option<Value> {
    let response = client
        .get(format!("{}/version", base_url.trim_end_matches('/')))
        .timeout(Duration::from_secs(15))
        .send()
        .await
        .ok()?;
    if response.status().as_u16() != 200 {
        return None;
    }
    let value: Value = response.json().await.ok()?;
    value.is_object().then_some(value)
}

/// Writes a stream's media before the stream that names it: each image sample
/// under `samples/`, each video body at `<media_dir>/<request id>.mp4` or, without
/// a media directory, content-addressed under `samples/`. `requests.jsonl`
/// carries its media index and, for video, its validity beside it.
fn write_records(
    bundle: &Bundle,
    name: &str,
    records: &mut [Record],
    media_dir: Option<&str>,
) -> Result<()> {
    for record in records.iter_mut() {
        record.save_media(
            |image| bundle.write_image(image).map(|_| ()),
            |request_id, body| bundle.write_video(media_dir, request_id, body),
        )?;
    }
    bundle.write_jsonl(
        name,
        &records.iter().map(Record::to_value).collect::<Vec<_>>(),
    )?;
    if name == "requests.jsonl" {
        let run = bundle.path("run.json");
        let timing = bundle.path("requests.jsonl");
        bundle.write_jsonl(
            "media_index.jsonl",
            &records
                .iter()
                .map(|record| record.media_index_value(&run, &timing))
                .collect::<Vec<_>>(),
        )?;
        bundle.write_jsonl(
            "media_validity.jsonl",
            &records
                .iter()
                .filter_map(Record::media_validity_value)
                .collect::<Vec<_>>(),
        )?;
    }
    Ok(())
}

/// The value a dotted metric path names, when it is a finite number.
pub fn metric_value(metrics: &Value, metric: &Metric) -> Option<f64> {
    let mut value = metrics;
    for part in &metric.path {
        value = value.as_object()?.get(part)?;
    }
    if value.is_boolean() {
        return None;
    }
    value.as_f64().filter(|number| number.is_finite())
}

/// The summary: the workload's identity, the metrics with the task's own, the
/// validation (the task's checks and one per protected metric, which any
/// measured finite value passes), warnings and provenance.
///
/// # Errors
///
/// When a task check's name repeats another's.
#[expect(
    clippy::too_many_arguments,
    reason = "the summary's sources, each one's own"
)]
pub fn build_summary(
    point: &Point,
    base_urls: &[String],
    records: &[&Record],
    duration_s: f64,
    task: &Task,
    selected: &Value,
    tokenizer: Option<&tokenizers::Tokenizer>,
    server_version: Option<&Value>,
    launch: &Value,
    extra_checks: &[(&str, bool)],
) -> Result<Value> {
    let mut metrics = crate::metrics::summarize(records, duration_s, tokenizer);
    metrics.extend(task.summary_metrics(records));
    let metrics = Value::Object(metrics);
    let mut checks = crate::record::Validation::default();
    for metric in &point.metrics {
        checks.add_check(
            format!("metric:{}", metric.name()),
            metric_value(&metrics, metric).is_some(),
        );
    }
    for (name, ok) in extra_checks {
        checks.add_check(*name, *ok);
    }
    let validation = task.validate(records)?.merged(checks)?;
    // Provenance warnings recorded alongside the run's summary.
    let mut warnings: Vec<String> = Vec::new();
    if server_version.is_none() {
        warnings.push("server_version_unavailable".into());
    }
    if launch.get("dirty").and_then(Value::as_bool) == Some(true) {
        warnings.push("dirty_workspace".into());
    }
    if launch.pointer("/checkpoint/error").is_some() {
        warnings.push("checkpoint_unidentified".into());
    }
    let mut classifiers: Map<String, Value> = Map::new();
    for record in records {
        record.count_classifier(&mut classifiers);
    }
    Ok(json!({
        "status": "completed",
        "benchmark": point.name,
        "task": point.task.as_str(),
        "model": point.model,
        "dataset": point.dataset,
        "endpoint": point.endpoint,
        "base_urls": base_urls,
        "workload": point.workload(),
        "selected_rows": selected,
        "elapsed_s": duration_s,
        "request_count": records.len(),
        "ok_count": records.iter().filter(|record| record.is_success()).count(),
        "failed_count": records.iter().filter(|record| !record.is_success()).count(),
        "classifiers": classifiers,
        "metrics": metrics,
        "metric_definitions": point.metrics.iter().map(|metric| json!({"path": metric.name(), "direction": metric.direction})).collect::<Vec<_>>(),
        "validation": validation.to_value(),
        "warnings": warnings,
        "server_version": server_version,
        "launch": launch,
    }))
}

/// The protected metrics and the validation, as Markdown.
pub fn render_markdown(summary: &Value) -> String {
    let valid = summary["validation"]["valid"].as_bool() == Some(true);
    let mut lines = vec![
        format!("# {}", summary["benchmark"].as_str().unwrap_or_default()),
        String::new(),
        format!(
            "- requests: {}/{} successful",
            summary["ok_count"].as_u64().unwrap_or(0),
            summary["request_count"].as_u64().unwrap_or(0)
        ),
        format!(
            "- elapsed: {:.3} s",
            summary["elapsed_s"].as_f64().unwrap_or(0.0)
        ),
        format!("- validation: {}", if valid { "pass" } else { "fail" }),
        String::new(),
        "| Metric | Value | Direction |".into(),
        "| --- | ---: | --- |".into(),
    ];
    for definition in summary["metric_definitions"]
        .as_array()
        .into_iter()
        .flatten()
    {
        let path = definition["path"].as_str().unwrap_or_default();
        let direction = definition["direction"].as_str().unwrap_or_default();
        let metric = Metric {
            path: path.split('.').map(str::to_owned).collect(),
            direction: if direction == "higher" {
                Direction::Higher
            } else {
                Direction::Lower
            },
        };
        let rendered = metric_value(&summary["metrics"], &metric)
            .map_or_else(|| "n/a".to_owned(), crate::metrics::general);
        lines.push(format!("| `{path}` | {rendered} | {direction} |"));
    }
    let failed: Vec<String> = summary["validation"]["checks"]
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(_, ok)| ok.as_bool() != Some(true))
        .map(|(name, _)| format!("`{name}`"))
        .collect();
    if !failed.is_empty() {
        lines.push(String::new());
        lines.push(format!("Failed checks: {}.", failed.join(", ")));
    }
    if let Some(warnings) = summary["warnings"]
        .as_array()
        .filter(|warnings| !warnings.is_empty())
    {
        lines.push(String::new());
        lines.push(format!(
            "Warnings: {}.",
            warnings
                .iter()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    lines.join("\n") + "\n"
}

#[cfg(test)]
mod tests {
    use serde_json::{Map, json};

    use super::{Phase, Prepared};
    use crate::record::Example;
    use crate::transport::TaskRequest;

    fn row(id: &str, prompt: &str) -> Example {
        Example {
            id: id.to_owned(),
            prompt: prompt.to_owned(),
            ..Example::default()
        }
    }

    fn request(prompt: &str) -> TaskRequest {
        let mut payload = Map::new();
        payload.insert("prompt".into(), json!(prompt));
        TaskRequest::chat("/v1/videos/sync", payload, false)
    }

    /// A measured row and a warm-up row that share an ID each send their own
    /// request, whichever was prepared last; a row that differs from the one a
    /// request was prepared from gets none (its request is built from it).
    #[test]
    fn a_prepared_request_is_sent_only_for_its_own_phase_and_row() {
        let (measured, warmup) = (row("seed0", "measured"), row("seed0", "warm-up"));
        let mut prepared = Prepared::default();
        prepared.insert(Phase::Measured, &measured, request("measured"));
        prepared.insert(Phase::Warmup, &warmup, request("warm-up"));
        prepared.insert(Phase::Priming, &warmup, request("warm-up"));

        let sent = |phase, example: &Example| {
            prepared
                .get(phase, example)
                .map(|request| request.payload()["prompt"].clone())
        };
        assert_eq!(sent(Phase::Measured, &measured), Some(json!("measured")));
        assert_eq!(sent(Phase::Warmup, &warmup), Some(json!("warm-up")));
        assert_eq!(sent(Phase::Priming, &warmup), Some(json!("warm-up")));
        assert_eq!(sent(Phase::Measured, &warmup), None);
        assert_eq!(sent(Phase::Warmup, &measured), None);
    }

    #[test]
    fn launch_gpus_collects_across_replicas_and_commas() {
        let single = json!({
            "environment": { "CUDA_VISIBLE_DEVICES": "0, 2" }
        });
        assert_eq!(
            super::launch_gpu_selectors(&single),
            Some(vec!["0".to_owned(), "2".to_owned()])
        );
        assert_eq!(super::launch_gpus(&single), Some(vec![0, 2]));

        let multi = json!({
            "environment": { "CUDA_VISIBLE_DEVICES": "0" },
            "replicas": [
                { "environment": { "CUDA_VISIBLE_DEVICES": "0,1" } },
                { "environment": { "CUDA_VISIBLE_DEVICES": "1, 2" } }
            ]
        });
        assert_eq!(super::launch_gpus(&multi), Some(vec![0, 1, 2]));

        let uuid = json!({
            "environment": { "CUDA_VISIBLE_DEVICES": "GPU-abc,GPU-def" }
        });
        assert_eq!(
            super::launch_gpu_selectors(&uuid),
            Some(vec!["GPU-abc".to_owned(), "GPU-def".to_owned()])
        );
        assert_eq!(super::launch_gpus(&uuid), None);

        let unbounded_replica = json!({
            "replicas": [
                { "environment": { "CUDA_VISIBLE_DEVICES": "0" } },
                { "environment": {} }
            ]
        });
        assert_eq!(super::launch_gpu_selectors(&unbounded_replica), None);
    }
}
