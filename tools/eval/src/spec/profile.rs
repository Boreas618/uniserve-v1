//! Profile TOML loading, environment expansion, and server launch resolution.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use indexmap::IndexMap;
use serde_json::Value;

use super::{
    Change, DatasetKind, Direction, Image, Launch, Load, Metric, PUBLISHED_ENVIRONMENT, Point,
    Profile, Sampling, Server, TOKEN_SAMPLING_CONTROLS, TaskName, Video,
};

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
    let raw: toml::Table =
        toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
    let raw = to_json(toml::Value::Table(raw));
    let raw = object(&raw, &path.display().to_string())?;
    reject_unknown(
        raw,
        &["root", "artifact_root", "servers", "benchmarks", "suites"],
        &path.display().to_string(),
    )?;
    let parent = path.parent().unwrap_or(Path::new("/"));
    let root_value = raw.get("root").and_then(Value::as_str).unwrap_or(".");
    let root = parent
        .join(root_value)
        .canonicalize()
        .with_context(|| format!("the profile's root {root_value}"))?;

    let mut servers = IndexMap::new();
    for (name, value) in table(raw, "servers")? {
        servers.insert(name.clone(), server(name, value)?);
    }
    let mut benchmarks = IndexMap::new();
    for (name, value) in table(raw, "benchmarks")? {
        benchmarks.insert(name.clone(), point(name, value, &servers, &root)?);
    }
    own_media(&benchmarks)?;
    let mut suites = IndexMap::new();
    for (name, value) in table(raw, "suites")? {
        suites.insert(name.clone(), suite(name, value, &benchmarks)?);
    }
    let artifact_root = raw
        .get("artifact_root")
        .and_then(Value::as_str)
        .map(|artifact| root.join(artifact));
    Ok(Profile {
        root,
        artifact_root,
        servers,
        benchmarks,
        suites,
    })
}

/// TOML's values as JSON values: tables become objects in their order.
fn to_json(value: toml::Value) -> Value {
    match value {
        toml::Value::String(text) => Value::String(text),
        toml::Value::Integer(number) => Value::from(number),
        toml::Value::Float(number) => serde_json::Number::from_f64(number)
            .map(Value::Number)
            // JSON has no infinity: the one infinite value a profile states is
            // an unbounded request rate, which reads `"inf"` too.
            .unwrap_or_else(|| Value::String(if number > 0.0 { "inf" } else { "nan" }.into())),
        toml::Value::Boolean(flag) => Value::Bool(flag),
        toml::Value::Datetime(datetime) => Value::String(datetime.to_string()),
        toml::Value::Array(items) => Value::Array(items.into_iter().map(to_json).collect()),
        toml::Value::Table(entries) => Value::Object(
            entries
                .into_iter()
                .map(|(key, item)| (key, to_json(item)))
                .collect(),
        ),
    }
}

/// Expands `${NAME:-default}` to `NAME`'s value when it is set (empty
/// included) and `default` otherwise, and `${NAME}` to `NAME`'s value when it
/// is set, leaving it in place otherwise; recursively through arrays and object
/// values.
pub fn expand_environment(value: &Value) -> Value {
    expand_named(value, &|_| true)
}

/// [`expand_environment`] of the references whose name `expands` accepts; every
/// other reference stays as written, default included.
fn expand_named(value: &Value, expands: &dyn Fn(&str) -> bool) -> Value {
    match value {
        Value::String(text) => Value::String(expand_text(text, expands)),
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| expand_named(item, expands))
                .collect(),
        ),
        Value::Object(entries) => Value::Object(
            entries
                .iter()
                .map(|(key, item)| (key.clone(), expand_named(item, expands)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// One string's references expanded, those `expands` accepts. The default of
/// `${NAME:-default}` ends at the first `}`.
fn expand_text(text: &str, expands: &dyn Fn(&str) -> bool) -> String {
    let with_default = environment_with_default();
    let expanded = with_default.replace_all(text, |captures: &regex::Captures<'_>| {
        if !expands(&captures[1]) {
            return captures[0].to_owned();
        }
        std::env::var(&captures[1]).unwrap_or_else(|_| captures[2].to_owned())
    });
    environment_reference()
        .replace_all(&expanded, |captures: &regex::Captures<'_>| {
            if !expands(&captures[1]) {
                return captures[0].to_owned();
            }
            std::env::var(&captures[1]).unwrap_or_else(|_| captures[0].to_owned())
        })
        .into_owned()
}

#[expect(
    clippy::expect_used,
    reason = "the pattern is a constant that compiles"
)]
fn environment_reference() -> regex::Regex {
    regex::Regex::new(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}").expect("a valid pattern")
}

#[expect(
    clippy::expect_used,
    reason = "the pattern is a constant that compiles"
)]
fn environment_with_default() -> regex::Regex {
    regex::Regex::new(r"\$\{([A-Za-z_][A-Za-z0-9_]*):-(.*?)\}").expect("a valid pattern")
}

/// The environment names still referenced in a value, sorted.
pub fn unresolved(value: &Value) -> Vec<String> {
    let mut names = std::collections::BTreeSet::new();
    collect_unresolved(value, &mut names);
    names.into_iter().collect()
}

fn collect_unresolved(value: &Value, names: &mut std::collections::BTreeSet<String>) {
    match value {
        Value::String(text) => {
            for captures in environment_reference().captures_iter(text) {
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

fn object<'a>(value: &'a Value, context: &str) -> Result<&'a serde_json::Map<String, Value>> {
    value
        .as_object()
        .with_context(|| format!("{context} must be a TOML table"))
}

fn table<'a>(
    raw: &'a serde_json::Map<String, Value>,
    key: &str,
) -> Result<Vec<(&'a String, &'a Value)>> {
    match raw.get(key) {
        None => Ok(Vec::new()),
        Some(value) => Ok(object(value, key)?.iter().collect()),
    }
}

fn reject_unknown(
    value: &serde_json::Map<String, Value>,
    allowed: &[&str],
    context: &str,
) -> Result<()> {
    let mut unknown: Vec<&str> = value
        .keys()
        .map(String::as_str)
        .filter(|key| !allowed.contains(key))
        .collect();
    unknown.sort_unstable();
    ensure!(
        unknown.is_empty(),
        "{context} has unknown fields: {}",
        unknown.join(", ")
    );
    Ok(())
}

/// One `[servers.<name>]` table. A table with `replicas` lists two or more
/// single-process tables, each inheriting the table's `host`, `ready_path` and
/// `ready_fd` unless it names its own and its `environment` beneath its own, on
/// distinct listeners. `publish_environment` (table level only) names the
/// variables beyond [`PUBLISHED_ENVIRONMENT`] whose values a bundle records.
fn server(name: &str, raw: &Value) -> Result<Server> {
    let context = format!("servers.{name}");
    let expanded = expand_environment(raw);
    let value = object(&expanded, &context)?;
    reject_unknown(
        value,
        &[
            "command",
            "host",
            "port",
            "environment",
            "ready_path",
            "ready_fd",
            "replicas",
            "publish_environment",
        ],
        &context,
    )?;
    let published = published_names(value, &context)?;
    // The commands as a bundle records them: the profile's text with only the
    // published variables' references expanded.
    let recorded = expand_named(raw, &|name| published.contains(name));
    let Some(replicas) = value.get("replicas") else {
        let mut server = process(name, value, &context)?;
        server.published_command = command(&recorded, &context)?;
        server.published = published;
        return Ok(server);
    };
    ensure!(
        !["command", "port"]
            .iter()
            .any(|key| value.contains_key(*key)),
        "{context} declares replicas and cannot also declare a command or port"
    );
    let replicas = replicas
        .as_array()
        .filter(|items| items.len() >= 2)
        .with_context(|| format!("{context}.replicas must list two or more"))?;
    let host = host(value, &context)?;
    let shared = environment(value, &context)?;
    let ready_path = ready_path(value, &context)?;
    let ready_fd = ready_fd(value, &context)?;
    let mut instances = Vec::new();
    for (index, item) in replicas.iter().enumerate() {
        let where_ = format!("{context}.replicas[{index}]");
        let item = object(item, &where_)?;
        reject_unknown(
            item,
            &[
                "command",
                "host",
                "port",
                "environment",
                "ready_path",
                "ready_fd",
            ],
            &where_,
        )?;
        let mut merged = serde_json::Map::new();
        merged.insert("host".into(), Value::String(host.clone()));
        if let Some(path) = &ready_path {
            merged.insert("ready_path".into(), Value::String(path.clone()));
        }
        merged.insert("ready_fd".into(), Value::Bool(ready_fd));
        for (key, item) in item {
            merged.insert(key.clone(), item.clone());
        }
        let mut environment = shared.clone();
        environment.extend(self::environment(item, &where_)?);
        merged.insert(
            "environment".into(),
            Value::Object(
                environment
                    .into_iter()
                    .map(|(key, item)| (key, Value::String(item)))
                    .collect(),
            ),
        );
        let mut instance = process(&format!("{name}.replica-{index}"), &merged, &where_)?;
        instance.published_command = command(&recorded["replicas"][index], &where_)?;
        instance.published = published.clone();
        instances.push(instance);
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
        environment: shared,
        published,
        replicas: instances,
        ready_path,
        ready_fd,
    })
}

/// A table's `command`: a non-empty array of strings.
fn command(value: &Value, context: &str) -> Result<Vec<String>> {
    value
        .get("command")
        .and_then(Value::as_array)
        .filter(|items| !items.is_empty())
        .and_then(|items| {
            items
                .iter()
                .map(|item| item.as_str().map(str::to_owned))
                .collect()
        })
        .with_context(|| format!("{context}.command must be a non-empty string array"))
}

/// The variables whose values a bundle of the server records:
/// [`PUBLISHED_ENVIRONMENT`] and the names the table's `publish_environment`
/// lists.
fn published_names(
    value: &serde_json::Map<String, Value>,
    context: &str,
) -> Result<BTreeSet<String>> {
    let mut names: BTreeSet<String> = PUBLISHED_ENVIRONMENT
        .iter()
        .map(|name| (*name).to_owned())
        .collect();
    if let Some(listed) = value.get("publish_environment") {
        let listed: Vec<String> = listed
            .as_array()
            .and_then(|items| {
                items
                    .iter()
                    .map(|item| item.as_str().map(str::to_owned))
                    .collect()
            })
            .with_context(|| format!("{context}.publish_environment must be a string array"))?;
        names.extend(listed);
    }
    Ok(names)
}

fn process(name: &str, value: &serde_json::Map<String, Value>, context: &str) -> Result<Server> {
    let command = command(&Value::Object(value.clone()), context)?;
    let port = value
        .get("port")
        .and_then(Value::as_u64)
        .filter(|port| (1..65536).contains(port))
        .with_context(|| format!("{context}.port must be a valid TCP port"))?;
    Ok(Server {
        name: name.to_owned(),
        published_command: command.clone(),
        command,
        host: host(value, context)?,
        port: u16::try_from(port)?,
        environment: environment(value, context)?,
        published: BTreeSet::new(),
        replicas: Vec::new(),
        ready_path: ready_path(value, context)?,
        ready_fd: ready_fd(value, context)?,
    })
}

/// Whether the server reports readiness records on the descriptor it is
/// passed (`--ready-fd`); default false.
fn ready_fd(value: &serde_json::Map<String, Value>, context: &str) -> Result<bool> {
    match value.get("ready_fd") {
        None => Ok(false),
        Some(Value::Bool(stated)) => Ok(*stated),
        Some(_) => bail!("{context}.ready_fd must be a boolean"),
    }
}

fn ready_path(value: &serde_json::Map<String, Value>, context: &str) -> Result<Option<String>> {
    match value.get("ready_path") {
        None => Ok(None),
        Some(Value::String(path)) if path.starts_with('/') => Ok(Some(path.clone())),
        Some(_) => bail!("{context}.ready_path must be an absolute URL path"),
    }
}

fn host(value: &serde_json::Map<String, Value>, context: &str) -> Result<String> {
    match value.get("host") {
        None => Ok("127.0.0.1".to_owned()),
        Some(Value::String(host)) if !host.is_empty() => Ok(host.clone()),
        Some(_) => bail!("{context}.host must be a non-empty string"),
    }
}

/// A table's launch environment. Each deployment runs under a runtime
/// directory the harness creates and removes, so its host services end with
/// it: a profile may not state `XDG_RUNTIME_DIR`.
fn environment(
    value: &serde_json::Map<String, Value>,
    context: &str,
) -> Result<BTreeMap<String, String>> {
    let Some(raw) = value.get("environment") else {
        return Ok(BTreeMap::new());
    };
    let entries = raw
        .as_object()
        .and_then(|entries| {
            entries
                .iter()
                .map(|(key, item)| item.as_str().map(|item| (key.clone(), item.to_owned())))
                .collect::<Option<BTreeMap<_, _>>>()
        })
        .with_context(|| format!("{context}.environment must contain string values"))?;
    ensure!(
        !entries.contains_key("XDG_RUNTIME_DIR"),
        "{context}.environment may not set XDG_RUNTIME_DIR: each deployment runs under a runtime \
         directory of its own"
    );
    Ok(entries)
}

/// The path-valued fields of a benchmark table, by the nested table that holds
/// them (`None` for the benchmark table itself).
const PATH_FIELDS: &[(Option<&str>, &[&str])] = &[
    (None, &["dataset_path"]),
    (Some("load"), &["warmup_manifest", "priming_manifest"]),
    (Some("video"), &["media_dir", "reference_root"]),
];

/// A benchmark table whose relative paths are joined to `root`. An empty path
/// stays empty (unset, as `${NAME:-}` leaves it) and an unresolved one stays as
/// written. A relative `tokenizer` becomes the directory under `root` when that
/// directory exists, and stays a repository id otherwise.
fn resolve_paths(value: &mut serde_json::Map<String, Value>, root: &Path) {
    let rooted = |path: &str| -> String {
        if path.is_empty()
            || !unresolved(&Value::String(path.to_owned())).is_empty()
            || Path::new(path).is_absolute()
        {
            path.to_owned()
        } else {
            root.join(path).display().to_string()
        }
    };
    for (nested, fields) in PATH_FIELDS {
        let target = match nested {
            None => Some(&mut *value),
            Some(key) => value.get_mut(*key).and_then(Value::as_object_mut),
        };
        let Some(target) = target else { continue };
        for field in *fields {
            if let Some(Value::String(path)) = target.get(*field) {
                let resolved = rooted(path);
                target.insert((*field).to_owned(), Value::String(resolved));
            }
        }
    }
    // Each change's package directory.
    for change in value
        .get_mut("changes")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
        .filter_map(Value::as_object_mut)
    {
        // A git address is no path of the profile's directory.
        if let Some(Value::String(path)) = change.get("package")
            && !path.contains("://")
            && !path.starts_with("git@")
        {
            let resolved = rooted(path);
            change.insert("package".into(), Value::String(resolved));
        }
    }
    if let Some(Value::String(tokenizer)) = value.get("tokenizer")
        && !tokenizer.is_empty()
        && !Path::new(tokenizer).is_absolute()
        && root.join(tokenizer).is_dir()
    {
        let resolved = root.join(tokenizer).display().to_string();
        value.insert("tokenizer".into(), Value::String(resolved));
    }
}

fn settings<T: serde::de::DeserializeOwned + Default>(
    value: Option<&Value>,
    context: &str,
) -> Result<T> {
    match value {
        None => Ok(T::default()),
        Some(value) => {
            object(value, context)?;
            serde_json::from_value(value.clone())
                .map_err(|error| anyhow::anyhow!("{context}: {error}"))
        }
    }
}

/// One `[benchmarks.<name>]` table, which the task and dataset it names accept.
fn point(
    name: &str,
    raw: &Value,
    servers: &IndexMap<String, Server>,
    root: &Path,
) -> Result<Point> {
    let context = format!("benchmarks.{name}");
    let expanded = expand_environment(raw);
    let mut value = object(&expanded, &context)?.clone();
    reject_unknown(
        &value,
        &[
            "server",
            "task",
            "model",
            "dataset",
            "dataset_revision",
            "dataset_path",
            "tokenizer",
            "endpoint",
            "question",
            "load",
            "sampling",
            "image",
            "video",
            "metrics",
            "provenance",
            "changes",
        ],
        &context,
    )?;
    resolve_paths(&mut value, root);
    let server_name = value
        .get("server")
        .and_then(Value::as_str)
        .filter(|server| servers.contains_key(*server))
        .with_context(|| format!("{context}.server must name a declared server"))?;
    let task: TaskName = value
        .get("task")
        .and_then(Value::as_str)
        .with_context(|| format!("{context}.task must be a string"))?
        .parse()?;
    let dataset = value
        .get("dataset")
        .and_then(Value::as_str)
        .filter(|dataset| !dataset.is_empty())
        .with_context(|| format!("{context}.dataset must be a non-empty string"))?;
    let dataset_kind = DatasetKind::of(dataset)?;
    let model = value
        .get("model")
        .and_then(Value::as_str)
        .filter(|model| !model.is_empty())
        .with_context(|| format!("{context}.model must be a non-empty string"))?;

    let metrics = metrics(value.get("metrics"), &context)?;
    let load: Load = settings(value.get("load"), &format!("{context}.load"))?;
    load.check()
        .map_err(|error| anyhow::anyhow!("{context}.load: {error}"))?;
    let changes = changes(value.get("changes"), &servers[server_name], &load, &context)?;
    let sampling = sampling(value.get("sampling"), task, &format!("{context}.sampling"))?;
    let image: Image = settings(value.get("image"), &format!("{context}.image"))?;
    image
        .check()
        .map_err(|error| anyhow::anyhow!("{context}.image: {error}"))?;
    let video: Video = settings(value.get("video"), &format!("{context}.video"))?;
    video
        .check()
        .map_err(|error| anyhow::anyhow!("{context}.video: {error}"))?;

    let string = |key: &str| -> Result<Option<String>> {
        match value.get(key) {
            None => Ok(None),
            Some(Value::String(text)) => Ok(Some(text.clone())),
            Some(_) => bail!("{context}.{key} must be a string"),
        }
    };
    let endpoint = task.check_endpoint(string("endpoint")?, &context)?;
    let question = task.check_question(string("question")?, &context)?;
    let tokenizer = string("tokenizer")?;
    let dataset_path = string("dataset_path")?;
    dataset_kind.check_point(tokenizer.as_deref(), dataset_path.as_deref(), &context)?;
    task.check_image(&image, &context)?;
    task.check_video(&video, &format!("{context}.video"))?;
    let provenance = match value.get("provenance") {
        None => serde_json::Map::new(),
        Some(provenance) => object(provenance, &format!("{context}.provenance"))?.clone(),
    };
    Ok(Point {
        name: name.to_owned(),
        server: server_name.to_owned(),
        task,
        model: model.to_owned(),
        dataset: dataset.to_owned(),
        dataset_revision: string("dataset_revision")?,
        dataset_path,
        tokenizer,
        endpoint,
        question,
        provenance,
        load,
        sampling,
        image,
        video,
        metrics,
        changes,
    })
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
fn metrics(raw: Option<&Value>, context: &str) -> Result<Vec<Metric>> {
    let table = object(raw.unwrap_or(&Value::Null), &format!("{context}.metrics"))?;
    let mut metrics = Vec::new();
    for (path, direction) in table {
        let direction = match direction.as_str() {
            Some("higher") => Direction::Higher,
            Some("lower") => Direction::Lower,
            _ => bail!("{context}.metrics.{path} must be 'higher' or 'lower'"),
        };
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
/// change; a change that applies a package or waits for an update's phase needs
/// a single-process server that reports its readiness records (`ready_fd`),
/// whose admin socket it uses; a `cancel` disconnects at most the streams of a
/// closed loop.
fn changes(
    raw: Option<&Value>,
    server: &Server,
    load: &Load,
    context: &str,
) -> Result<Vec<Change>> {
    let Some(raw) = raw else {
        return Ok(Vec::new());
    };
    let items = raw
        .as_array()
        .with_context(|| format!("{context}.changes must be an array of tables"))?;
    ensure!(
        load.timeline(),
        "{context}.changes apply on a timeline load and require load.duration_s"
    );
    let mut changes: Vec<Change> = Vec::new();
    for (index, item) in items.iter().enumerate() {
        let where_ = format!("{context}.changes[{index}]");
        object(item, &where_)?;
        let change: Change = serde_json::from_value(item.clone())
            .map_err(|error| anyhow::anyhow!("{where_}: {error}"))?;
        change
            .check()
            .map_err(|error| anyhow::anyhow!("{where_}: {error}"))?;
        ensure!(
            !changes.iter().any(|earlier| earlier.name == change.name),
            "{where_} repeats the name {:?}",
            change.name
        );
        if let Some(after) = &change.after {
            ensure!(
                changes.iter().any(|earlier| &earlier.name == after),
                "{where_}.after must name an earlier change"
            );
        }
        ensure!(
            !change.calls_admin() || (server.replicas.is_empty() && server.ready_fd),
            "{where_} uses the admin socket, which servers.{} reports only as a single process \
             with ready_fd",
            server.name
        );
        if let Some(cancel) = change.cancel {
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
fn sampling(raw: Option<&Value>, task: TaskName, context: &str) -> Result<Sampling> {
    let mut value = match raw {
        None => serde_json::Map::new(),
        Some(raw) => object(raw, context)?.clone(),
    };
    let server_sampling = match value.remove("server_sampling") {
        None => false,
        Some(Value::Bool(flag)) => flag,
        Some(_) => bail!("{context}.server_sampling must be a boolean"),
    };
    if server_sampling {
        let named: Vec<&str> = TOKEN_SAMPLING_CONTROLS
            .iter()
            .copied()
            .filter(|control| value.contains_key(*control))
            .collect();
        ensure!(
            named.is_empty(),
            "{context} declares server_sampling and sets token-sampling controls: {}",
            named.join(", ")
        );
    }
    if !value.contains_key("stream") {
        value.insert("stream".into(), Value::Bool(task.default_stream()));
    }
    let mut sampling: Sampling = serde_json::from_value(Value::Object(value))
        .map_err(|error| anyhow::anyhow!("{context}: {error}"))?;
    if server_sampling {
        sampling.temperature = None;
        sampling.top_p = None;
        sampling.ignore_eos = None;
    }
    Ok(sampling)
}

fn suite(name: &str, raw: &Value, benchmarks: &IndexMap<String, Point>) -> Result<Vec<String>> {
    let context = format!("suites.{name}");
    let value = object(raw, &context)?;
    reject_unknown(value, &["points"], &context)?;
    let points: Vec<String> = value
        .get("points")
        .and_then(Value::as_array)
        .filter(|items| !items.is_empty())
        .and_then(|items| {
            items
                .iter()
                .map(|item| item.as_str().map(str::to_owned))
                .collect()
        })
        .with_context(|| format!("{context}.points must be a non-empty string array"))?;
    let mut unique = points.clone();
    unique.sort();
    unique.dedup();
    ensure!(
        unique.len() == points.len(),
        "{context}.points must be unique"
    );
    let unknown: Vec<&str> = points
        .iter()
        .map(String::as_str)
        .filter(|point| !benchmarks.contains_key(*point))
        .collect();
    ensure!(
        unknown.is_empty(),
        "{context} names unknown points: {}",
        unknown.join(", ")
    );
    Ok(points)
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
/// command: a bare name through `PATH` ([`on_path`]), a relative path against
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
