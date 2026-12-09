//! What the servers and the GPUs report while a point runs.
//!
//! A server's observations are its deployment's observation store. Every
//! counter's total (series ending in `_total`, and a histogram's observation
//! count and sum as `_count` and `_sum`) is read just before the measured window
//! opens and after it closes; the window's summary is how far each advanced (a
//! gauge's difference between two instants means nothing). The totals are read
//! from the deployment's Prometheus exposition at its origin's `/metrics`
//! (`docs/admin.md`), which the store renders from each series' running total
//! in time proportional to its series: the same totals summed with SQL over the
//! `stats` table (`/admin/query`) make the deployment's query package read every
//! retained bucket of every series, which for a mixture-of-experts model (one
//! routed-token series per layer and expert, tens of thousands of rows a second)
//! exceeds the package's budget within a minute of load. A timeline load also
//! keeps every counter and gauge row the store bucketed from its start on, read
//! through the admin socket with `/admin/query` ([`crate::runtime::admin`]). Each read
//! waits at most as long as the point waits for any response of the server, and
//! a server with an admin socket whose read fails or does not respond within it
//! fails the point.
//! The GPUs are sampled through `nvidia-smi`, scoped to the launch's target
//! devices (`--id`) when specified, and otherwise reporting every visible GPU:
//! memory in MiB, utilization in percent.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use anyhow::{Context, Result};
use serde_json::{Map, Value, json};
use service::{lock, wait_timeout};

/// The rows of `sql` over the store at `socket`, within `within`.
///
/// # Errors
///
/// When the query fails, or the store does not respond within `within`.
async fn read(socket: &Path, sql: &str, within: Duration) -> Result<Vec<Value>> {
    tokio::time::timeout(within, super::admin::query(socket, sql))
        .await
        .with_context(|| {
            format!(
                "the observation store at {} did not respond within {within:?}",
                socket.display()
            )
        })?
}

/// A series' key: its metric's name and its labels sorted by key, as the
/// Prometheus text format writes a series (`name{key="value",...}`; a series
/// without labels is its name alone).
pub fn series(name: &str, labels: &Map<String, Value>) -> String {
    if labels.is_empty() {
        return name.to_owned();
    }
    let mut pairs: Vec<(&String, String)> = labels
        .iter()
        .map(|(key, value)| {
            (
                key,
                value
                    .as_str()
                    .map_or_else(|| value.to_string(), str::to_owned),
            )
        })
        .collect();
    pairs.sort();
    let inner: Vec<String> = pairs
        .into_iter()
        .map(|(key, value)| format!("{key}={}", Value::String(value)))
        .collect();
    format!("{name}{{{}}}", inner.join(","))
}

/// The metric name of a series key.
pub fn metric(series: &str) -> &str {
    series.split('{').next().unwrap_or_default()
}

/// The totals the deployment at `origin` exposes now, by series: each
/// counter's (`name`, of the series named `_total`), each histogram's
/// observation count (`name_count`) and sum (`name_sum`), read from its
/// Prometheus exposition (`GET <origin>/metrics`) within `within`.
///
/// # Errors
///
/// When the exposition is refused or does not arrive within `within`.
pub async fn totals(
    client: &reqwest::Client,
    origin: &str,
    within: Duration,
) -> Result<Map<String, Value>> {
    let url = format!("{}/metrics", origin.trim_end_matches('/'));
    let text = async {
        let response = client.get(&url).send().await?.error_for_status()?;
        response.text().await
    };
    let text = tokio::time::timeout(within, text)
        .await
        .with_context(|| format!("{url} did not respond within {within:?}"))?
        .with_context(|| format!("reading {url}"))?;
    Ok(exposition_totals(&text))
}

/// The totals of a Prometheus text exposition, by series ([`series`]): the
/// samples whose metric name ends in `_total`, `_count` or `_sum`. Comments,
/// a histogram's buckets, gauges and a line that does not parse are left out.
pub fn exposition_totals(text: &str) -> Map<String, Value> {
    let mut totals = Map::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((name, labels, value)) = sample(line) else {
            continue;
        };
        if !["_total", "_count", "_sum"]
            .iter()
            .any(|suffix| name.ends_with(suffix))
        {
            continue;
        }
        totals.insert(series(name, &labels), value.into());
    }
    totals
}

/// One exposition sample line, `name{key="value",...} value [timestamp]`: its
/// metric name, its labels (escapes `\\`, `\"` and `\n` read back) and its
/// value.
fn sample(line: &str) -> Option<(&str, Map<String, Value>, f64)> {
    let end = line.find(|c: char| c == '{' || c.is_whitespace())?;
    let name = &line[..end];
    let mut rest = &line[end..];
    let mut labels = Map::new();
    if let Some(inner) = rest.strip_prefix('{') {
        let mut chars = inner.char_indices().peekable();
        let mut closed = None;
        while let Some((start, c)) = chars.next() {
            match c {
                '}' => {
                    closed = Some(start + 1);
                    break;
                }
                ',' | ' ' => continue,
                _ => {}
            }
            // A label: its name up to `=`, then a quoted value.
            let equals = inner[start..].find('=')? + start;
            let key = inner[start..equals].trim();
            while chars.peek().is_some_and(|(at, _)| *at <= equals) {
                chars.next();
            }
            if chars.next()?.1 != '"' {
                return None;
            }
            let mut value = String::new();
            loop {
                match chars.next()?.1 {
                    '"' => break,
                    '\\' => match chars.next()?.1 {
                        'n' => value.push('\n'),
                        other => value.push(other),
                    },
                    other => value.push(other),
                }
            }
            labels.insert(key.to_owned(), Value::String(value));
        }
        rest = &inner[closed?..];
    }
    let value = rest.split_whitespace().next()?.parse().ok()?;
    Some((name, labels, value))
}

/// How far each total advanced between two readings; a series absent from the
/// first started at zero, and one that did not advance (or by a non-finite
/// amount) is left out.
pub fn counter_deltas(
    before: &Map<String, Value>,
    after: &Map<String, Value>,
) -> Map<String, Value> {
    after
        .iter()
        .filter_map(|(key, value)| {
            let delta = value.as_f64()? - before.get(key).and_then(Value::as_f64).unwrap_or(0.0);
            (delta != 0.0 && delta.is_finite()).then(|| (key.clone(), Value::from(delta)))
        })
        .collect()
}

/// The window's counter deltas; unavailable for a server without an admin
/// socket, which has no reading.
pub fn window_summary(
    before: Option<&Map<String, Value>>,
    after: Option<&Map<String, Value>>,
) -> Value {
    match (before, after) {
        (Some(before), Some(after)) => {
            json!({"available": true, "counter_deltas": counter_deltas(before, after)})
        }
        _ => json!({"available": false, "counter_deltas": {}}),
    }
}

/// The counter and gauge rows the store at `socket` bucketed from `from_ns`
/// (nanoseconds since the Unix epoch, on the host's clock) on, in time order:
/// each row's bucket start (`time`, nanoseconds), metric, labels, value (a
/// counter's increase within the bucket, a gauge's latest reading in it) and
/// configuration revision; read within `within`.
///
/// # Errors
///
/// When the query fails or the store does not respond within `within`.
pub async fn buckets(socket: &Path, from_ns: i64, within: Duration) -> Result<Vec<Value>> {
    let sql = format!(
        "SELECT CAST(time AS BIGINT) AS time, name, labels, value, revision FROM stats \
         WHERE histogram IS NULL AND CAST(time AS BIGINT) >= {from_ns} ORDER BY time, name"
    );
    read(socket, &sql, within).await
}

/// One GPU's reading.
#[derive(Debug, Clone, Copy)]
struct Reading {
    index: u32,
    memory_used_mib: u64,
    utilization_gpu_pct: u64,
}

/// One reading per GPU (scoped to `gpu_ids` when provided), in `nvidia-smi`'s
/// order; none when `nvidia-smi` fails or is unavailable.
fn read_gpus(gpu_ids: Option<&str>) -> Vec<Reading> {
    let mut command = std::process::Command::new("nvidia-smi");
    if let Some(ids) = gpu_ids.filter(|ids| !ids.is_empty()) {
        command.arg(format!("--id={ids}"));
    }
    let Ok(output) = command
        .args([
            "--query-gpu=index,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter_map(|line| {
            let parts: Vec<&str> = line.split(',').map(str::trim).collect();
            let [index, memory, utilization] = parts.as_slice() else {
                return None;
            };
            Some(Reading {
                index: index.parse().ok()?,
                memory_used_mib: memory.parse().ok()?,
                utilization_gpu_pct: utilization.parse().ok()?,
            })
        })
        .collect()
}

/// The samples taken: each one's wall-clock time and every GPU's reading.
type Samples = Arc<Mutex<Vec<(f64, Vec<Reading>)>>>;

/// Samples the target GPUs at the configured interval on a thread of its own
/// until stopped, waking immediately via a condition variable on shutdown.
pub struct GpuSampler {
    interval: Duration,
    samples: Samples,
    stop: Arc<(Mutex<bool>, Condvar)>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl GpuSampler {
    /// Starts sampling the target GPU IDs (`None` samples every visible GPU) at
    /// `interval`; without `nvidia-smi` it samples nothing.
    pub fn start(gpu_ids: Option<Vec<String>>, interval: Duration) -> Self {
        let samples = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new((Mutex::new(false), Condvar::new()));
        let id_filter = gpu_ids
            .map(|ids| ids.join(","))
            .filter(|csv| !csv.is_empty());
        let thread = {
            let (samples, stop) = (Arc::clone(&samples), Arc::clone(&stop));
            std::thread::spawn(move || {
                let (stopped, wake) = &*stop;
                let mut guard = lock(stopped);
                while !*guard {
                    drop(guard);
                    let readings = read_gpus(id_filter.as_deref());
                    if !readings.is_empty() {
                        lock(&samples).push((crate::record::wall(), readings));
                    }
                    guard = lock(stopped);
                    if *guard {
                        break;
                    }
                    (guard, _) = wait_timeout(wake, guard, interval);
                }
            })
        };
        Self {
            interval,
            samples,
            stop,
            thread: Some(thread),
        }
    }

    /// Stops sampling immediately and joins the thread.
    pub fn stop(&mut self) {
        let (stopped, wake) = &*self.stop;
        *lock(stopped) = true;
        wake.notify_all();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }

    /// The raw samples, one line each: the wall-clock time and every GPU's reading.
    pub fn records(&self) -> Vec<Value> {
        lock(&self.samples)
            .iter()
            .map(|(time, readings)| {
                json!({
                    "time": time,
                    "gpus": readings.iter().map(|reading| json!({
                        "index": reading.index,
                        "memory_used_mib": reading.memory_used_mib,
                        "utilization_gpu_pct": reading.utilization_gpu_pct,
                    })).collect::<Vec<_>>(),
                })
            })
            .collect()
    }

    /// The peaks over the whole sampling span (per GPU position, their total,
    /// the largest single GPU) and the mean of the per-sample utilization summed
    /// over the GPUs, which exceeds 100 on a host of several; `None` without a
    /// sample.
    pub fn summary(&self) -> Option<Value> {
        let samples = lock(&self.samples);
        if samples.is_empty() {
            return None;
        }
        let mut peak_memory: Vec<u64> = Vec::new();
        let mut peak_utilization: Vec<u64> = Vec::new();
        let (mut peak_total, mut utilization_total) = (0u64, 0u64);
        for (_, readings) in samples.iter() {
            peak_memory.resize(peak_memory.len().max(readings.len()), 0);
            peak_utilization.resize(peak_utilization.len().max(readings.len()), 0);
            for (position, reading) in readings.iter().enumerate() {
                peak_memory[position] = peak_memory[position].max(reading.memory_used_mib);
                peak_utilization[position] =
                    peak_utilization[position].max(reading.utilization_gpu_pct);
            }
            peak_total =
                peak_total.max(readings.iter().map(|reading| reading.memory_used_mib).sum());
            utilization_total += readings
                .iter()
                .map(|reading| reading.utilization_gpu_pct)
                .sum::<u64>();
        }
        Some(json!({
            "peak_per_gpu_mib": peak_memory,
            "peak_total_mib": peak_total,
            "peak_single_gpu_mib": peak_memory.iter().copied().max().unwrap_or(0),
            "peak_utilization_gpu_pct": peak_utilization,
            "mean_total_utilization_gpu_pct": utilization_total as f64 / samples.len() as f64,
            "samples": samples.len(),
            "interval_s": self.interval.as_secs_f64(),
        }))
    }

    /// Each selected GPU's utilization over a wall-clock window (both ends
    /// included): its sample count, mean and median, keyed by index; `None` when
    /// no sample fell in it. `indices` `None` takes every GPU.
    pub fn window_utilization(
        &self,
        start: f64,
        end: f64,
        indices: Option<&[u32]>,
    ) -> Option<Value> {
        let mut per_gpu: BTreeMap<u32, Vec<u64>> = BTreeMap::new();
        for (time, readings) in lock(&self.samples).iter() {
            if *time < start || *time > end {
                continue;
            }
            for reading in readings {
                if indices.is_none_or(|indices| indices.contains(&reading.index)) {
                    per_gpu
                        .entry(reading.index)
                        .or_default()
                        .push(reading.utilization_gpu_pct);
                }
            }
        }
        if per_gpu.is_empty() {
            return None;
        }
        let gpus: Map<String, Value> = per_gpu
            .into_iter()
            .map(|(index, mut values)| {
                values.sort_unstable();
                let middle = values.len() / 2;
                let median = if values.len() % 2 == 0 {
                    (values[middle - 1] + values[middle]) as f64 / 2.0
                } else {
                    values[middle] as f64
                };
                (
                    index.to_string(),
                    json!({
                        "samples": values.len(),
                        "mean_pct": values.iter().sum::<u64>() as f64 / values.len() as f64,
                        "p50_pct": median,
                    }),
                )
            })
            .collect();
        Some(json!({"interval_s": self.interval.as_secs_f64(), "gpus": gpus}))
    }
}

impl Drop for GpuSampler {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A quoted label value keeps the commas, braces and escaped quotes it
    /// holds, and the labels key the series in name order whatever order they
    /// came in; a histogram's buckets are no total.
    #[test]
    fn an_exposition_reads_quoted_labels_back() {
        let text = "# HELP hlse_kernel_launches_total launches\n\
                    hlse_kernel_launches_total{op=\"a,b\",kernel=\"k{\\\"x\\\"}\"} 7 1700000000\n\
                    hlse_ttft_seconds_bucket{le=\"0.5\"} 3\n";
        assert_eq!(
            Value::Object(exposition_totals(text)),
            json!({r#"hlse_kernel_launches_total{kernel="k{\"x\"}",op="a,b"}"#: 7.0})
        );
    }
}
