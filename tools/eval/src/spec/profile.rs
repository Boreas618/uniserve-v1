//! Profile TOML loading, environment expansion, and server launch resolution.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use anyhow::{Context, Result, bail, ensure};
use indexmap::IndexMap;
use regex::Regex;
use serde::Deserialize;
use serde_json::Value;

use super::{
    Action, Change, DatasetKind, Direction, Image, Launch, Load, Metric, PUBLISHED_ENVIRONMENT,
    Point, Profile, Sampling, Server, TOKEN_SAMPLING_CONTROLS, TaskName, Video,
};

#[expect(
    clippy::expect_used,
    reason = "the pattern is a constant that compiles"
)]
static ENV_REF: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}").expect("a valid pattern"));

/// Matches `${NAME}` and `${NAME:-default}` in a single pass so values
/// substituted from the environment are never re-scanned.
#[expect(
    clippy::expect_used,
    reason = "the pattern is a constant that compiles"
)]
static ENV_EXPR: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}").expect("a valid pattern")
});

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawProfile {
    root: Option<String>,
    artifact_root: Option<String>,
    #[serde(default)]
    servers: IndexMap<String, toml::Value>,
    #[serde(default)]
    benchmarks: IndexMap<String, toml::Value>,
    #[serde(default)]
    suites: IndexMap<String, RawSuite>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSuite {
    points: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawServer {
    command: Option<Vec<String>>,
    host: Option<String>,
    port: Option<u64>,
    #[serde(default)]
    environment: BTreeMap<String, String>,
    ready_path: Option<String>,
    #[serde(default)]
    ready_fd: bool,
    stop_grace_s: Option<f64>,
    ready_connect_timeout_s: Option<f64>,
    ready_probe_timeout_s: Option<f64>,
    ready_retry_interval_s: Option<f64>,
    replicas: Option<Vec<RawReplica>>,
    #[serde(default)]
    publish_environment: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawReplica {
    command: Vec<String>,
    host: Option<String>,
    port: u64,
    #[serde(default)]
    environment: BTreeMap<String, String>,
    ready_path: Option<String>,
    ready_fd: Option<bool>,
    stop_grace_s: Option<f64>,
    ready_connect_timeout_s: Option<f64>,
    ready_probe_timeout_s: Option<f64>,
    ready_retry_interval_s: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPoint {
    server: String,
    task: String,
    model: String,
    dataset: String,
    dataset_revision: Option<String>,
    dataset_path: Option<String>,
    tokenizer: Option<String>,
    endpoint: Option<String>,
    question: Option<String>,
    load: Option<toml::Value>,
    sampling: Option<toml::Value>,
    image: Option<toml::Value>,
    video: Option<toml::Value>,
    #[serde(default)]
    metrics: IndexMap<String, Direction>,
    provenance: Option<toml::Table>,
    changes: Option<toml::Value>,
}

/// Loads and validates a profile.
///
/// Environment references are expanded here; an unset `${NAME}` without a
/// default stays in the value, which `plan` shows and `run` refuses
/// ([`require_resolved`]).
///
/// # Errors
///
/// The first violation of the schema, naming its table.
pub fn load(path: &Path) -> Result<Profile> {
    let path = path
        .canonicalize()
        .with_context(|| format!("reading the profile {}", path.display()))?;
    let text = std::fs::read_to_string(&path)
        .with_context(|| format!("reading the profile {}", path.display()))?;
    let raw: RawProfile =
        toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
    let parent = path.parent().unwrap_or(Path::new("/"));
    let root_value = raw.root.as_deref().unwrap_or(".");
    let root = parent
        .join(root_value)
        .canonicalize()
        .with_context(|| format!("the profile's root {root_value}"))?;

    let mut servers = IndexMap::new();
    for (name, value) in &raw.servers {
        servers.insert(name.clone(), server(name, value)?);
    }
    let mut benchmarks = IndexMap::new();
    for (name, value) in &raw.benchmarks {
        benchmarks.insert(name.clone(), point(name, value, &servers, &root)?);
    }
    own_media(&benchmarks)?;
    let mut suites = IndexMap::new();
    for (name, value) in raw.suites {
        suites.insert(name.clone(), suite(&name, value, &benchmarks)?);
    }
    let artifact_root = raw.artifact_root.map(|artifact| root.join(artifact));
    Ok(Profile {
        root,
        artifact_root,
        servers,
        benchmarks,
        suites,
    })
}

/// Expands `${NAME:-default}` to `NAME`'s value when it is set (empty
/// included) and `default` otherwise, and `${NAME}` to `NAME`'s value when it
/// is set, leaving it in place otherwise; recursively through arrays and object
/// values.
pub fn expand_environment(value: &Value) -> Value {
    expand_json_named(value, &|_| true)
}

fn expand_json_named(value: &Value, expands: &dyn Fn(&str) -> bool) -> Value {
    match value {
        Value::String(text) => Value::String(expand_text(text, expands)),
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| expand_json_named(item, expands))
                .collect(),
        ),
        Value::Object(entries) => Value::Object(
            entries
                .iter()
                .map(|(key, item)| (key.clone(), expand_json_named(item, expands)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// Recursively expands string environment references inside a TOML value
/// without lossy conversion through JSON.
fn expand_toml(value: &toml::Value, expands: &dyn Fn(&str) -> bool) -> toml::Value {
    match value {
        toml::Value::String(text) => toml::Value::String(expand_text(text, expands)),
        toml::Value::Array(items) => toml::Value::Array(
            items
                .iter()
                .map(|item| expand_toml(item, expands))
                .collect(),
        ),
        toml::Value::Table(entries) => toml::Value::Table(
            entries
                .iter()
                .map(|(key, item)| (key.clone(), expand_toml(item, expands)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// Single-pass expansion of `${NAME}` and `${NAME:-default}` for names accepted
/// by `expands`. Values returned by the environment are never re-expanded, so
/// an environment variable containing `${OTHER}` stays literal.
fn expand_text(text: &str, expands: &dyn Fn(&str) -> bool) -> String {
    expand_text_with(text, expands, &|name| std::env::var(name).ok())
}

fn expand_text_with(
    text: &str,
    expands: &dyn Fn(&str) -> bool,
    lookup: &dyn Fn(&str) -> Option<String>,
) -> String {
    ENV_EXPR
        .replace_all(text, |captures: &regex::Captures<'_>| {
            let name = &captures[1];
            if !expands(name) {
                return captures[0].to_owned();
            }
            match (lookup(name), captures.get(2)) {
                (Some(value), _) => value,
                (None, Some(default)) => default.as_str().to_owned(),
                (None, None) => captures[0].to_owned(),
            }
        })
        .into_owned()
}

/// Rejects any non-finite float (`inf`, `-inf`, `nan`) inside a TOML subtree
/// destined for a JSON map, preventing silent `null` or string corruption.
fn ensure_finite_toml(value: &toml::Value, context: &str) -> Result<()> {
    match value {
        toml::Value::Float(number) => {
            ensure!(
                number.is_finite(),
                "{context}: non-finite float {number} is not valid in JSON"
            );
            Ok(())
        }
        toml::Value::Array(items) => {
            for (index, item) in items.iter().enumerate() {
                ensure_finite_toml(item, &format!("{context}[{index}]"))?;
            }
            Ok(())
        }
        toml::Value::Table(entries) => {
            for (key, item) in entries {
                ensure_finite_toml(item, &format!("{context}.{key}"))?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Strict conversion from a TOML value to JSON, rejecting non-finite floats.
fn toml_to_json(value: toml::Value, context: &str) -> Result<Value> {
    match value {
        toml::Value::String(text) => Ok(Value::String(text)),
        toml::Value::Integer(number) => Ok(Value::from(number)),
        toml::Value::Float(number) => serde_json::Number::from_f64(number)
            .map(Value::Number)
            .with_context(|| format!("{context}: non-finite float {number} is not valid in JSON")),
        toml::Value::Boolean(flag) => Ok(Value::Bool(flag)),
        toml::Value::Datetime(datetime) => Ok(Value::String(datetime.to_string())),
        toml::Value::Array(items) => items
            .into_iter()
            .enumerate()
            .map(|(index, item)| toml_to_json(item, &format!("{context}[{index}]")))
            .collect::<Result<Vec<_>>>()
            .map(Value::Array),
        toml::Value::Table(entries) => entries
            .into_iter()
            .map(|(key, item)| {
                Ok((
                    key.clone(),
                    toml_to_json(item, &format!("{context}.{key}"))?,
                ))
            })
            .collect::<Result<serde_json::Map<_, _>>>()
            .map(Value::Object),
    }
}

/// The environment names still referenced in a value, sorted.
pub fn unresolved(value: &Value) -> Vec<String> {
    let mut names = BTreeSet::new();
    collect_unresolved(value, &mut names);
    names.into_iter().collect()
}

fn collect_unresolved(value: &Value, names: &mut BTreeSet<String>) {
    match value {
        Value::String(text) => {
            for captures in ENV_REF.captures_iter(text) {
                names.insert(captures[1].to_owned());
            }
        }
        Value::Array(items) => items
            .iter()
            .for_each(|item| collect_unresolved(item, names)),
        Value::Object(entries) => entries
            .values()
            .for_each(|item| collect_unresolved(item, names)),
        _ => {}
    }
}

/// Refuses a value that still names an unset environment variable.
///
/// # Errors
///
/// Naming `context` and every unresolved name.
pub fn require_resolved(value: &Value, context: &str) -> Result<()> {
    let names = unresolved(value);
    ensure!(
        names.is_empty(),
        "{context} has unresolved environment variables: {}",
        names.join(", ")
    );
    Ok(())
}

/// One `[servers.<name>]` table. A table with `replicas` lists two or more
/// single-process tables, each inheriting the table's `host`, `ready_path` and
/// `ready_fd` unless it names its own and its `environment` beneath its own, on
/// distinct listeners. `publish_environment` (table level only) names the
/// variables beyond [`PUBLISHED_ENVIRONMENT`] whose values a bundle records.
fn server(name: &str, raw: &toml::Value) -> Result<Server> {
    let context = format!("servers.{name}");
    ensure!(raw.is_table(), "{context} must be a TOML table");
    let expanded: RawServer = expand_toml(raw, &|_| true)
        .try_into()
        .map_err(|error| anyhow::anyhow!("{context}: {error}"))?;
    let mut published: BTreeSet<String> = PUBLISHED_ENVIRONMENT
        .iter()
        .map(|entry| (*entry).to_owned())
        .collect();
    published.extend(expanded.publish_environment.iter().cloned());

    // The commands as a bundle records them: the profile's text with only the
    // published variables' references expanded.
    let recorded: RawServer = expand_toml(raw, &|var| published.contains(var))
        .try_into()
        .map_err(|error| anyhow::anyhow!("{context}: {error}"))?;

    check_environment(&expanded.environment, &context)?;
    let host = check_host(expanded.host, &context)?;
    let ready_path = check_ready_path(expanded.ready_path, &context)?;
    let ready_fd = expanded.ready_fd;
    let stop_grace_s =
        check_positive_seconds(expanded.stop_grace_s, 60.0, "stop_grace_s", &context)?;
    let ready_connect_timeout_s = check_positive_seconds(
        expanded.ready_connect_timeout_s,
        1.0,
        "ready_connect_timeout_s",
        &context,
    )?;
    let ready_probe_timeout_s = check_positive_seconds(
        expanded.ready_probe_timeout_s,
        5.0,
        "ready_probe_timeout_s",
        &context,
    )?;
    let ready_retry_interval_s = check_positive_seconds(
        expanded.ready_retry_interval_s,
        0.1,
        "ready_retry_interval_s",
        &context,
    )?;

    let Some(replicas) = expanded.replicas else {
        let command = check_command(expanded.command, &context)?;
        let published_command = check_command(recorded.command, &context)?;
        let port = check_port(expanded.port, &context)?;
        return Ok(Server {
            name: name.to_owned(),
            command,
            published_command,
            host,
            port,
            environment: expanded.environment,
            published,
            replicas: Vec::new(),
            ready_path,
            ready_fd,
            stop_grace_s,
            ready_connect_timeout_s,
            ready_probe_timeout_s,
            ready_retry_interval_s,
        });
    };

    ensure!(
        expanded.command.is_none() && expanded.port.is_none(),
        "{context} declares replicas and cannot also declare a command or port"
    );
    ensure!(
        replicas.len() >= 2,
        "{context}.replicas must list two or more"
    );
    let recorded_replicas = recorded
        .replicas
        .with_context(|| format!("{context}.replicas missing in recorded profile"))?;
    let mut instances = Vec::with_capacity(replicas.len());
    for (index, (replica, recorded_replica)) in
        replicas.into_iter().zip(recorded_replicas).enumerate()
    {
        let where_ = format!("{context}.replicas[{index}]");
        check_environment(&replica.environment, &where_)?;
        let command = check_command(Some(replica.command), &where_)?;
        let published_command = check_command(Some(recorded_replica.command), &where_)?;
        let replica_host = match replica.host {
            Some(custom) => check_host(Some(custom), &where_)?,
            None => host.clone(),
        };
        let port = check_port(Some(replica.port), &where_)?;
        let replica_ready_path = match replica.ready_path {
            Some(custom) => check_ready_path(Some(custom), &where_)?,
            None => ready_path.clone(),
        };
        let replica_ready_fd = replica.ready_fd.unwrap_or(ready_fd);
        let replica_stop_grace_s =
            check_positive_seconds(replica.stop_grace_s, stop_grace_s, "stop_grace_s", &where_)?;
        let replica_ready_connect_timeout_s = check_positive_seconds(
            replica.ready_connect_timeout_s,
            ready_connect_timeout_s,
            "ready_connect_timeout_s",
            &where_,
        )?;
        let replica_ready_probe_timeout_s = check_positive_seconds(
            replica.ready_probe_timeout_s,
            ready_probe_timeout_s,
            "ready_probe_timeout_s",
            &where_,
        )?;
        let replica_ready_retry_interval_s = check_positive_seconds(
            replica.ready_retry_interval_s,
            ready_retry_interval_s,
            "ready_retry_interval_s",
            &where_,
        )?;
        let mut environment = expanded.environment.clone();
        environment.extend(replica.environment);
        instances.push(Server {
            name: format!("{name}.replica-{index}"),
            command,
            published_command,
            host: replica_host,
            port,
            environment,
            published: published.clone(),
            replicas: Vec::new(),
            ready_path: replica_ready_path,
            ready_fd: replica_ready_fd,
            stop_grace_s: replica_stop_grace_s,
            ready_connect_timeout_s: replica_ready_connect_timeout_s,
            ready_probe_timeout_s: replica_ready_probe_timeout_s,
            ready_retry_interval_s: replica_ready_retry_interval_s,
        });
    }
    let mut listeners: Vec<(String, u16)> = instances
        .iter()
        .map(|item| (item.host.clone(), item.port))
        .collect();
    listeners.sort();
    listeners.dedup();
    ensure!(
        listeners.len() == instances.len(),
        "{context}.replicas must use distinct ports"
    );
    Ok(Server {
        name: name.to_owned(),
        command: instances[0].command.clone(),
        published_command: instances[0].published_command.clone(),
        host,
        port: instances[0].port,
        environment: expanded.environment,
        published,
        replicas: instances,
        ready_path,
        ready_fd,
        stop_grace_s,
        ready_connect_timeout_s,
        ready_probe_timeout_s,
        ready_retry_interval_s,
    })
}

fn check_positive_seconds(
    value: Option<f64>,
    default: f64,
    field: &str,
    context: &str,
) -> Result<f64> {
    let seconds = value.unwrap_or(default);
    ensure!(
        seconds.is_finite() && seconds > 0.0,
        "{context}.{field} must be finite and positive"
    );
    Ok(seconds)
}

fn check_command(command: Option<Vec<String>>, context: &str) -> Result<Vec<String>> {
    command
        .filter(|items| !items.is_empty())
        .with_context(|| format!("{context}.command must be a non-empty string array"))
}

fn check_port(port: Option<u64>, context: &str) -> Result<u16> {
    let port = port
        .filter(|port| (1..65536).contains(port))
        .with_context(|| format!("{context}.port must be a valid TCP port"))?;
    Ok(u16::try_from(port)?)
}

fn check_ready_path(path: Option<String>, context: &str) -> Result<Option<String>> {
    match path {
        None => Ok(None),
        Some(path) if path.starts_with('/') => Ok(Some(path)),
        Some(_) => bail!("{context}.ready_path must be an absolute URL path"),
    }
}

fn check_host(host: Option<String>, context: &str) -> Result<String> {
    match host {
        None => Ok("127.0.0.1".to_owned()),
        Some(host) if !host.is_empty() => Ok(host),
        Some(_) => bail!("{context}.host must be a non-empty string"),
    }
}

/// Each deployment runs under a runtime directory the harness creates and
/// removes, so a profile may not state `XDG_RUNTIME_DIR`.
fn check_environment(entries: &BTreeMap<String, String>, context: &str) -> Result<()> {
    ensure!(
        !entries.contains_key("XDG_RUNTIME_DIR"),
        "{context}.environment may not set XDG_RUNTIME_DIR: each deployment runs under a runtime \
         directory of its own"
    );
    Ok(())
}

/// Resolves relative paths of `point` against `root`. Empty strings and paths
/// with unresolved `${VAR}` placeholders stay as written. A relative
/// `tokenizer` becomes the directory under `root` only when that directory
/// exists (otherwise it stays a Hub repository ID).
fn resolve_paths(point: &mut Point, root: &Path) {
    let resolve = |slot: &mut Option<String>| {
        if let Some(path) = slot.as_deref()
            && !path.is_empty()
            && !ENV_REF.is_match(path)
            && !Path::new(path).is_absolute()
        {
            *slot = Some(root.join(path).display().to_string());
        }
    };
    resolve(&mut point.dataset_path);
    resolve(&mut point.load.warmup_manifest);
    resolve(&mut point.load.priming_manifest);
    resolve(&mut point.video.media_dir);
    resolve(&mut point.video.reference_root);
    for change in &mut point.changes {
        if let Action::Package(path) = &mut change.action
            && !path.is_empty()
            && !path.contains("://")
            && !path.starts_with("git@")
            && !ENV_REF.is_match(path)
            && !Path::new(path).is_absolute()
        {
            *path = root.join(&*path).display().to_string();
        }
    }
    if let Some(tokenizer) = point.tokenizer.as_deref()
        && !tokenizer.is_empty()
        && !Path::new(tokenizer).is_absolute()
        && root.join(tokenizer).is_dir()
    {
        point.tokenizer = Some(root.join(tokenizer).display().to_string());
    }
}

/// One `[benchmarks.<name>]` table, which the task and dataset it names accept.
fn point(
    name: &str,
    raw: &toml::Value,
    servers: &IndexMap<String, Server>,
    root: &Path,
) -> Result<Point> {
    let context = format!("benchmarks.{name}");
    ensure!(raw.is_table(), "{context} must be a TOML table");
    let expanded = expand_toml(raw, &|_| true);
    let raw_point: RawPoint = expanded
        .try_into()
        .map_err(|error| anyhow::anyhow!("{context}: {error}"))?;
    ensure!(
        servers.contains_key(&raw_point.server),
        "{context}.server must name a declared server"
    );
    let task: TaskName = raw_point.task.parse()?;
    ensure!(
        !raw_point.dataset.is_empty(),
        "{context}.dataset must be a non-empty string"
    );
    let dataset_kind = DatasetKind::of(&raw_point.dataset)?;
    ensure!(
        !raw_point.model.is_empty(),
        "{context}.model must be a non-empty string"
    );

    let metrics = parse_metrics(raw_point.metrics, &context)?;
    let load: Load = match raw_point.load {
        None => Load::default(),
        Some(value) => {
            ensure!(value.is_table(), "{context}.load must be a TOML table");
            value
                .try_into()
                .map_err(|error| anyhow::anyhow!("{context}.load: {error}"))?
        }
    };
    load.check()
        .map_err(|error| anyhow::anyhow!("{context}.load: {error}"))?;
    let changes = parse_changes(
        raw_point.changes,
        &servers[&raw_point.server],
        &load,
        &context,
    )?;
    let sampling = parse_sampling(raw_point.sampling, task, &format!("{context}.sampling"))?;
    let image: Image = match raw_point.image {
        None => Image::default(),
        Some(value) => {
            ensure!(value.is_table(), "{context}.image must be a TOML table");
            value
                .try_into()
                .map_err(|error| anyhow::anyhow!("{context}.image: {error}"))?
        }
    };
    image
        .check()
        .map_err(|error| anyhow::anyhow!("{context}.image: {error}"))?;
    let video: Video = match raw_point.video {
        None => Video::default(),
        Some(value) => {
            ensure!(value.is_table(), "{context}.video must be a TOML table");
            if let Some(extra) = value.as_table().and_then(|table| table.get("extra_params")) {
                ensure_finite_toml(extra, &format!("{context}.video.extra_params"))?;
            }
            value
                .try_into()
                .map_err(|error| anyhow::anyhow!("{context}.video: {error}"))?
        }
    };
    video
        .check()
        .map_err(|error| anyhow::anyhow!("{context}.video: {error}"))?;

    let endpoint = task.check_endpoint(raw_point.endpoint, &context)?;
    let question = task.check_question(raw_point.question, &context)?;
    dataset_kind.check_point(
        raw_point.tokenizer.as_deref(),
        raw_point.dataset_path.as_deref(),
        &context,
    )?;
    task.check_image(&image, &context)?;
    task.check_video(&video, &format!("{context}.video"))?;
    let provenance = match raw_point.provenance {
        None => serde_json::Map::new(),
        Some(table) => {
            match toml_to_json(toml::Value::Table(table), &format!("{context}.provenance"))? {
                Value::Object(map) => map,
                _ => bail!("{context}.provenance must be a TOML table"),
            }
        }
    };
    let mut point = Point {
        name: name.to_owned(),
        server: raw_point.server,
        task,
        model: raw_point.model,
        dataset: raw_point.dataset,
        dataset_revision: raw_point.dataset_revision,
        dataset_path: raw_point.dataset_path,
        tokenizer: raw_point.tokenizer,
        endpoint,
        question,
        provenance,
        load,
        sampling,
        image,
        video,
        metrics,
        changes,
    };
    resolve_paths(&mut point, root);
    Ok(point)
}

/// A point's media directory belongs to its run, which requires it empty and
/// moves it aside on a rerun: two points may not share one.
fn own_media(benchmarks: &IndexMap<String, Point>) -> Result<()> {
    let mut owners: BTreeMap<&str, &str> = BTreeMap::new();
    for (name, point) in benchmarks {
        let Some(directory) = point
            .video
            .media_dir
            .as_deref()
            .filter(|directory| !directory.is_empty())
        else {
            continue;
        };
        if let Some(owner) = owners.insert(directory, name) {
            bail!(
                "benchmarks.{name}.video.media_dir is also the media directory of benchmarks.{owner}"
            );
        }
    }
    Ok(())
}

/// The protected metrics: dotted paths into the summary's `metrics`, each
/// `higher` or `lower`, the direction it improves in.
fn parse_metrics(table: IndexMap<String, Direction>, context: &str) -> Result<Vec<Metric>> {
    let mut metrics = Vec::with_capacity(table.len());
    for (path, direction) in table {
        let parts: Vec<String> = path.split('.').map(str::to_owned).collect();
        ensure!(
            parts.iter().all(|part| !part.is_empty()),
            "{context} has an invalid metric path {path:?}"
        );
        metrics.push(Metric {
            path: parts,
            direction,
        });
    }
    ensure!(
        !metrics.is_empty(),
        "a benchmark point must protect at least one metric"
    );
    Ok(metrics)
}

/// A point's `[[changes]]`: unique names, each `after` naming an earlier
/// change; a change that waits for an update's phase needs a single-process
/// server that reports its readiness records (`ready_fd`); a `cancel`
/// disconnects at most the streams of a closed loop.
fn parse_changes(
    raw: Option<toml::Value>,
    server: &Server,
    load: &Load,
    context: &str,
) -> Result<Vec<Change>> {
    let Some(raw) = raw else {
        return Ok(Vec::new());
    };
    let items = match raw {
        toml::Value::Array(items) => items,
        _ => bail!("{context}.changes must be an array of tables"),
    };
    ensure!(
        load.timeline(),
        "{context}.changes apply on a timeline load and require load.duration_s"
    );
    let mut changes: Vec<Change> = Vec::with_capacity(items.len());
    for (index, item) in items.into_iter().enumerate() {
        let where_ = format!("{context}.changes[{index}]");
        ensure!(item.is_table(), "{where_} must be a TOML table");
        let change: Change = item
            .try_into()
            .map_err(|error| anyhow::anyhow!("{where_}: {error}"))?;
        ensure!(
            !changes.iter().any(|earlier| earlier.name == change.name),
            "{where_} repeats the name {:?}",
            change.name
        );
        if let Some(after) = change.after() {
            ensure!(
                changes.iter().any(|earlier| earlier.name == after),
                "{where_}.after must name an earlier change"
            );
        }
        ensure!(
            !change.calls_admin() || (server.replicas.is_empty() && server.ready_fd),
            "{where_} uses the admin socket, which servers.{} reports only as a single process \
             with ready_fd",
            server.name
        );
        if let Some(cancel) = change.cancel_count() {
            ensure!(
                load.request_rate.is_infinite() && cancel <= load.max_concurrency.unwrap_or(0),
                "{where_}.cancel disconnects at most the max_concurrency streams of a closed loop \
                 (request_rate = inf)"
            );
        }
        changes.push(change);
    }
    Ok(changes)
}

/// The sampling table, with the task's streaming default and the
/// `server_sampling` declaration.
fn parse_sampling(raw: Option<toml::Value>, task: TaskName, context: &str) -> Result<Sampling> {
    let mut table = match raw {
        None => toml::Table::new(),
        Some(toml::Value::Table(table)) => table,
        Some(_) => bail!("{context} must be a TOML table"),
    };
    let server_sampling = match table.remove("server_sampling") {
        None => false,
        Some(toml::Value::Boolean(flag)) => flag,
        Some(_) => bail!("{context}.server_sampling must be a boolean"),
    };
    if server_sampling {
        let named: Vec<&str> = TOKEN_SAMPLING_CONTROLS
            .iter()
            .copied()
            .filter(|control| table.contains_key(*control))
            .collect();
        ensure!(
            named.is_empty(),
            "{context} declares server_sampling and sets token-sampling controls: {}",
            named.join(", ")
        );
    }
    if let Some(extra) = table.get("extra_body") {
        ensure_finite_toml(extra, &format!("{context}.extra_body"))?;
    }
    table
        .entry("stream")
        .or_insert_with(|| toml::Value::Boolean(task.default_stream()));
    let mut sampling: Sampling = toml::Value::Table(table)
        .try_into()
        .map_err(|error| anyhow::anyhow!("{context}: {error}"))?;
    if server_sampling {
        sampling.temperature = None;
        sampling.top_p = None;
        sampling.ignore_eos = None;
    }
    sampling
        .check()
        .map_err(|error| anyhow::anyhow!("{context}: {error}"))?;
    Ok(sampling)
}

fn suite(name: &str, raw: RawSuite, benchmarks: &IndexMap<String, Point>) -> Result<Vec<String>> {
    let context = format!("suites.{name}");
    ensure!(
        !raw.points.is_empty(),
        "{context}.points must be a non-empty string array"
    );
    let mut unique = raw.points.clone();
    unique.sort();
    unique.dedup();
    ensure!(
        unique.len() == raw.points.len(),
        "{context}.points must be unique"
    );
    let unknown: Vec<&str> = raw
        .points
        .iter()
        .map(String::as_str)
        .filter(|point| !benchmarks.contains_key(*point))
        .collect();
    ensure!(
        unknown.is_empty(),
        "{context} names unknown points: {}",
        unknown.join(", ")
    );
    Ok(raw.points)
}

/// The first executable file named `name` in a directory of `PATH`, as an
/// absolute path.
fn on_path(name: &Path) -> Option<PathBuf> {
    use std::os::unix::fs::PermissionsExt as _;

    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|directory| directory.join(name))
        .find(|candidate| {
            std::fs::metadata(candidate)
                .is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
        })
        .and_then(|found| std::path::absolute(found).ok())
}

/// The launch of one single-process server, its executable replaced by
/// `executable` when given. The executable resolves as a shell resolves a
/// command: a bare name through `PATH`, a relative path against
/// `root`; a bare name `PATH` does not hold stays as written, and starting it
/// fails naming it.
pub fn launch(server: &Server, executable: Option<&Path>, root: &Path) -> Launch {
    let mut command = server.command.clone();
    let selected = executable.map_or_else(|| PathBuf::from(&command[0]), Path::to_path_buf);
    let absolute = if selected.is_absolute() {
        selected
    } else if selected.components().count() == 1 {
        on_path(&selected).unwrap_or(selected)
    } else {
        root.join(selected)
    };
    command[0] = absolute.display().to_string();
    let mut published_command = server.published_command.clone();
    published_command[0].clone_from(&command[0]);
    // The evaluator's environment as it is now: what the process inherits of
    // it, every variable the profile states replacing the inherited one.
    let inherited = std::env::vars_os()
        .filter(|(name, _)| {
            name.to_str()
                .is_none_or(|name| !server.environment.contains_key(name))
        })
        .collect();
    Launch {
        command,
        published_command,
        working_directory: root.to_path_buf(),
        environment: server.environment.clone(),
        inherited,
        published: server.published.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expand_text_is_single_pass_and_handles_defaults() {
        let env = BTreeMap::from([
            ("FIRST".to_owned(), "${SECOND}".to_owned()),
            ("SECOND".to_owned(), "expanded-second".to_owned()),
            ("EMPTY".to_owned(), String::new()),
        ]);
        let lookup = |name: &str| env.get(name).cloned();
        // Single-pass substitution must not re-expand placeholders produced by an earlier value.
        assert_eq!(
            expand_text_with("${FIRST}", &|_| true, &lookup),
            "${SECOND}"
        );
        assert_eq!(
            expand_text_with("${MISSING:-fallback}", &|_| true, &lookup),
            "fallback"
        );
        // Set-but-empty stays empty per `expand_environment`'s documented contract.
        assert_eq!(
            expand_text_with("${EMPTY:-fallback}", &|_| true, &lookup),
            ""
        );
        assert_eq!(
            expand_text_with("${MISSING}", &|_| true, &lookup),
            "${MISSING}"
        );
        assert_eq!(
            expand_text_with("${FIRST}", &|name| name != "FIRST", &lookup),
            "${FIRST}"
        );
    }

    #[test]
    fn profile_rejects_non_finite_floats_and_seed_overflow() {
        let dir = tempfile::tempdir().unwrap();
        let bad_float = dir.path().join("bad_float.toml");
        std::fs::write(
            &bad_float,
            r#"
[servers.s]
host = "127.0.0.1"
port = 8000
command = ["hlse", "serve", "./pkg"]

[benchmarks.b]
server = "s"
task = "text"
model = "m"
dataset = "jsonl"
dataset_path = "rows.jsonl"
load = { num_prompts = 1, request_rate = inf, max_concurrency = 1, seed = 1 }
sampling = { extra_body = { x = inf } }
metrics = { output_throughput = "higher" }
"#,
        )
        .unwrap();
        assert!(
            load(&bad_float).is_err(),
            "non-finite extra_body float must fail"
        );

        let bad_seed = dir.path().join("bad_seed.toml");
        std::fs::write(
            &bad_seed,
            r#"
[servers.s]
host = "127.0.0.1"
port = 8000
command = ["hlse", "serve", "./pkg"]

[benchmarks.b]
server = "s"
task = "text"
model = "m"
dataset = "jsonl"
dataset_path = "rows.jsonl"
load = { num_prompts = 1, request_rate = inf, max_concurrency = 1, seed = 4294967296 }
metrics = { output_throughput = "higher" }
"#,
        )
        .unwrap();
        let err = load(&bad_seed).expect_err("seed above u32::MAX must fail");
        assert!(
            format!("{err:#}").contains("unsigned 32-bit integer"),
            "unexpected error: {err:#}"
        );
    }
}
