//! Structural workspace layering, `clippy.toml`, crate classification, and
//! `deny.toml` synchronization checks migrated from the deleted Python/Bash
//! ownership scripts into native Rust tests.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use serde_json::Value as JsonValue;
use toml::Value as TomlValue;

const SERVED_CLASSES: &[&str] = &[
    "ledger",
    "interface",
    "numerics",
    "wiring",
    "plugin",
    "backend",
];
const OUTSIDE_CLASSES: &[&str] = &["tool", "test"];
const BOUNDARY_CRATES: &[&str] = &["platform", "wasmtime"];
const RULE_NAMES: &[&str] = &["unsafe", "wrappers", "disallowed"];

const MANDATORY_DENY_LINTS: &[(&str, &str)] = &[
    ("rust", "unsafe_op_in_unsafe_fn"),
    ("rust", "unreachable_pub"),
    ("clippy", "unwrap_used"),
    ("clippy", "expect_used"),
    ("clippy", "undocumented_unsafe_blocks"),
];

const DAEMON_FORBIDDEN: &[&str] = &[
    "engine",
    "tensor",
    "ops",
    "weights",
    "media",
    "wasmtime",
    "axum",
    "datafusion",
    "arrow",
    "hf-hub",
    "reqwest",
    "zeromq",
];
const STORAGE_FORBIDDEN: &[&str] = &["daemon", "engine", "tensor", "weights"];
const PLUGIN_FORBIDDEN: &[&str] = &[
    "daemon",
    "engine",
    "storage-server",
    "hlse-cli",
    "platform",
    "wasmtime",
];

struct WorkspaceSnapshot {
    root: PathBuf,
    workspace_toml: TomlValue,
    /// Workspace member name -> manifest path.
    members: BTreeMap<String, PathBuf>,
    /// Resolved package name -> direct normal (non-dev, non-build) dependencies.
    normal_edges: BTreeMap<String, BTreeSet<String>>,
    /// Workspace member name -> direct shipped (normal or build, non-dev) dependencies.
    shipped_edges: BTreeMap<String, BTreeSet<String>>,
}

fn require<T>(value: Option<T>, context: &str) -> T {
    match value {
        Some(inner) => inner,
        None => panic!("missing required value: {context}"),
    }
}

fn require_ok<T, E: std::fmt::Display>(value: Result<T, E>, context: &str) -> T {
    match value {
        Ok(inner) => inner,
        Err(err) => panic!("{context}: {err}"),
    }
}

fn workspace_root() -> PathBuf {
    require(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent),
        "tests/ownership lies two levels below the workspace root",
    )
    .to_path_buf()
}

fn read_toml(path: &Path) -> TomlValue {
    let text = require_ok(
        std::fs::read_to_string(path),
        &format!("failed to read {}", path.display()),
    );
    require_ok(
        toml::from_str(&text),
        &format!("failed to parse {}", path.display()),
    )
}

fn run_cargo_metadata(root: &Path, extra_args: &[&str]) -> JsonValue {
    let output = require_ok(
        Command::new("cargo")
            .arg("metadata")
            .arg("--format-version=1")
            .arg("--locked")
            .arg("--offline")
            .args(extra_args)
            .current_dir(root)
            .output(),
        "failed to invoke `cargo metadata`",
    );
    assert!(
        output.status.success(),
        "`cargo metadata {}` failed:\n{}",
        extra_args.join(" "),
        String::from_utf8_lossy(&output.stderr)
    );
    require_ok(
        serde_json::from_slice(&output.stdout),
        "valid cargo metadata JSON",
    )
}

fn default_core_reaches_serde(root: &Path) -> bool {
    let output = require_ok(
        Command::new("cargo")
            .args([
                "tree",
                "-p",
                "hlse-core",
                "--no-default-features",
                "-e",
                "normal",
                "--prefix",
                "none",
                "--format",
                "{p}",
                "--locked",
                "--offline",
            ])
            .current_dir(root)
            .output(),
        "failed to invoke `cargo tree -p hlse-core`",
    );
    assert!(
        output.status.success(),
        "`cargo tree -p hlse-core --no-default-features` failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut lines = stdout.lines();
    assert!(
        lines
            .next()
            .is_some_and(|line| line.starts_with("hlse-core v")),
        "`cargo tree -p hlse-core` did not start at hlse-core:\n{stdout}"
    );
    stdout
        .lines()
        .any(|line| line.split_whitespace().next() == Some("serde"))
}

fn snapshot() -> &'static WorkspaceSnapshot {
    static SNAPSHOT: OnceLock<WorkspaceSnapshot> = OnceLock::new();
    SNAPSHOT.get_or_init(|| {
        let root = workspace_root();
        let workspace_toml = read_toml(&root.join("Cargo.toml"));
        let graph = run_cargo_metadata(&root, &["--all-features"]);

        let mut pkg_name_by_id: BTreeMap<String, String> = BTreeMap::new();
        let mut manifest_by_id: BTreeMap<String, PathBuf> = BTreeMap::new();
        for pkg in require(graph["packages"].as_array(), "packages array in metadata") {
            let id = require(pkg["id"].as_str(), "pkg id").to_owned();
            let name = require(pkg["name"].as_str(), "pkg name").to_owned();
            let manifest = PathBuf::from(require(pkg["manifest_path"].as_str(), "manifest_path"));
            pkg_name_by_id.insert(id.clone(), name);
            manifest_by_id.insert(id, manifest);
        }

        let member_ids: BTreeSet<String> = require(
            graph["workspace_members"].as_array(),
            "workspace_members array",
        )
        .iter()
        .map(|value| require(value.as_str(), "member id").to_owned())
        .collect();

        let mut members = BTreeMap::new();
        for id in &member_ids {
            members.insert(pkg_name_by_id[id].clone(), manifest_by_id[id].clone());
        }

        let mut normal_edges: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let mut shipped_edges: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for node in require(graph["resolve"]["nodes"].as_array(), "resolve.nodes array") {
            let id = require(node["id"].as_str(), "node id");
            let name = pkg_name_by_id[id].clone();
            let is_member = member_ids.contains(id);
            let normal = normal_edges.entry(name.clone()).or_default();
            let mut shipped = if is_member {
                Some(shipped_edges.entry(name).or_default())
            } else {
                None
            };

            for dep in require(node["deps"].as_array(), "node.deps array") {
                let dep_name = pkg_name_by_id[require(dep["pkg"].as_str(), "dep pkg")].clone();
                let dep_kinds = require(dep["dep_kinds"].as_array(), "dep_kinds array");
                let has_normal = dep_kinds.iter().any(|dk| dk["kind"].is_null());
                let has_shipped = dep_kinds
                    .iter()
                    .any(|dk| dk["kind"].as_str() != Some("dev"));
                if has_normal {
                    normal.insert(dep_name.clone());
                }
                if has_shipped && let Some(set) = shipped.as_deref_mut() {
                    set.insert(dep_name);
                }
            }
        }

        WorkspaceSnapshot {
            root,
            workspace_toml,
            members,
            normal_edges,
            shipped_edges,
        }
    })
}

fn rules_table(snap: &WorkspaceSnapshot) -> &toml::map::Map<String, TomlValue> {
    require(
        snap.workspace_toml
            .get("workspace")
            .and_then(|v| v.get("metadata"))
            .and_then(|v| v.get("rules"))
            .and_then(TomlValue::as_table),
        "[workspace.metadata.rules] table in root Cargo.toml",
    )
}

fn classify_members(
    snap: &WorkspaceSnapshot,
    errors: &mut Vec<String>,
) -> BTreeMap<String, String> {
    let rules = rules_table(snap);
    let classes_table = require(
        rules.get("classes").and_then(TomlValue::as_table),
        "[workspace.metadata.rules.classes] table",
    );
    let mut classes = BTreeMap::new();
    for (class_name, value) in classes_table {
        if !SERVED_CLASSES.contains(&class_name.as_str())
            && !OUTSIDE_CLASSES.contains(&class_name.as_str())
        {
            errors.push(format!("unknown class `{class_name}`"));
        }
        let crates = require(
            value.as_array(),
            &format!("class `{class_name}` must be an array"),
        );
        for item in crates {
            let crate_name = require(item.as_str(), "crate name string");
            if !snap.members.contains_key(crate_name) {
                errors.push(format!(
                    "class `{class_name}` names no workspace member `{crate_name}`"
                ));
            } else if classes
                .insert(crate_name.to_owned(), class_name.clone())
                .is_some()
            {
                errors.push(format!("`{crate_name}` is listed in two classes"));
            }
        }
    }
    for crate_name in snap.members.keys() {
        if !classes.contains_key(crate_name) {
            errors.push(format!("workspace member `{crate_name}` is in no class"));
        }
    }
    classes
}

fn reachable(start: &str, edges: &BTreeMap<String, BTreeSet<String>>) -> BTreeSet<String> {
    let mut seen = BTreeSet::new();
    let mut stack: Vec<String> = edges.get(start).into_iter().flatten().cloned().collect();
    while let Some(current) = stack.pop() {
        if !seen.insert(current.clone()) {
            continue;
        }
        if let Some(next) = edges.get(&current) {
            stack.extend(next.iter().cloned());
        }
    }
    seen.remove(start);
    seen
}

fn entry_path(entry: &TomlValue) -> String {
    match entry {
        TomlValue::String(path) => path.clone(),
        TomlValue::Table(table) => require(
            table.get("path").and_then(TomlValue::as_str),
            "disallowed entry table must have string `path`",
        )
        .to_owned(),
        other => panic!("unexpected disallowed entry: {other}"),
    }
}

fn disallowed_paths(config_path: &Path) -> BTreeSet<String> {
    let parsed = read_toml(config_path);
    let mut paths = BTreeSet::new();
    for key in ["disallowed-methods", "disallowed-types"] {
        if let Some(items) = parsed.get(key).and_then(TomlValue::as_array) {
            for entry in items {
                paths.insert(entry_path(entry));
            }
        }
    }
    paths
}

fn lint_level(
    lints: &toml::map::Map<String, TomlValue>,
    table: &str,
    lint: &str,
) -> Option<String> {
    let value = lints.get(table)?.as_table()?.get(lint)?;
    match value {
        TomlValue::String(level) => Some(level.clone()),
        TomlValue::Table(entry) => entry
            .get("level")
            .and_then(TomlValue::as_str)
            .map(str::to_owned),
        _ => None,
    }
}

fn forbids_unsafe(
    manifest: &TomlValue,
    workspace_lints: &toml::map::Map<String, TomlValue>,
) -> bool {
    let Some(lints) = manifest.get("lints").and_then(TomlValue::as_table) else {
        return false;
    };
    let effective = if lints.get("workspace").and_then(TomlValue::as_bool) == Some(true) {
        workspace_lints
    } else {
        lints
    };
    lint_level(effective, "rust", "unsafe_code").as_deref() == Some("forbid")
}

#[test]
fn workspace_classes_and_layering_boundaries() {
    let snap = snapshot();
    let mut errors = Vec::new();
    let classes = classify_members(snap, &mut errors);
    let workspace_names: BTreeSet<&str> = snap.members.keys().map(String::as_str).collect();

    // Served crates must never ship any tool or test crate.
    let outside: BTreeSet<&str> = classes
        .iter()
        .filter(|(_, kind)| OUTSIDE_CLASSES.contains(&kind.as_str()))
        .map(|(name, _)| name.as_str())
        .collect();
    for (crate_name, kind) in &classes {
        if !SERVED_CLASSES.contains(&kind.as_str()) {
            continue;
        }
        if let Some(shipped) = snap.shipped_edges.get(crate_name) {
            let leaked: Vec<&str> = shipped
                .iter()
                .map(String::as_str)
                .filter(|dep| outside.contains(dep))
                .collect();
            if !leaked.is_empty() {
                errors.push(format!("`{crate_name}` ships {}", leaked.join(", ")));
            }
        }
    }

    // `hlse-core` must depend on zero workspace crates and zero `serde` in its default build.
    if let Some(core_deps) = snap.normal_edges.get("hlse-core") {
        let ws_deps: Vec<&str> = core_deps
            .iter()
            .map(String::as_str)
            .filter(|dep| workspace_names.contains(dep) && *dep != "hlse-core")
            .collect();
        if !ws_deps.is_empty() {
            errors.push(format!(
                "`hlse-core` depends on workspace crates: {}",
                ws_deps.join(", ")
            ));
        }
    }
    if default_core_reaches_serde(&snap.root) {
        errors.push("default `hlse-core` build unexpectedly depends on `serde`".to_owned());
    }

    // Daemon executes no package code and holds no numerical or HTTP/Hub protocol crates.
    let daemon_reached = reachable("daemon", &snap.normal_edges);
    let daemon_bad: Vec<&str> = DAEMON_FORBIDDEN
        .iter()
        .copied()
        .filter(|forbidden| daemon_reached.contains(*forbidden))
        .collect();
    if !daemon_bad.is_empty() {
        errors.push(format!(
            "`daemon` reaches forbidden crates: {}",
            daemon_bad.join(", ")
        ));
    }

    // Engine never reaches daemon.
    if reachable("engine", &snap.normal_edges).contains("daemon") {
        errors.push("`engine` depends on `daemon`".to_owned());
    }

    // Storage Server reaches none of daemon, engine, tensor, weights.
    let storage_reached = reachable("storage-server", &snap.normal_edges);
    let storage_bad: Vec<&str> = STORAGE_FORBIDDEN
        .iter()
        .copied()
        .filter(|forbidden| storage_reached.contains(*forbidden))
        .collect();
    if !storage_bad.is_empty() {
        errors.push(format!(
            "`storage-server` reaches forbidden crates: {}",
            storage_bad.join(", ")
        ));
    }

    // Tensor stands alone among workspace crates; weights reaches devices only through ops.
    if let Some(tensor_deps) = snap.normal_edges.get("tensor") {
        let ws_deps: Vec<&str> = tensor_deps
            .iter()
            .map(String::as_str)
            .filter(|dep| workspace_names.contains(dep) && *dep != "tensor")
            .collect();
        if !ws_deps.is_empty() {
            errors.push(format!(
                "`tensor` depends on workspace crates: {}",
                ws_deps.join(", ")
            ));
        }
    }
    if snap
        .normal_edges
        .get("weights")
        .is_some_and(|deps| deps.contains("platform"))
    {
        errors.push("`weights` directly depends on `platform`".to_owned());
    }

    // Plugins reach none of the Layer-2 runtimes or boundary crates.
    for (crate_name, kind) in &classes {
        if kind != "plugin" {
            continue;
        }
        let reached = reachable(crate_name, &snap.normal_edges);
        let bad: Vec<&str> = PLUGIN_FORBIDDEN
            .iter()
            .copied()
            .filter(|forbidden| reached.contains(*forbidden))
            .collect();
        if !bad.is_empty() {
            errors.push(format!(
                "plugin `{crate_name}` reaches forbidden crates: {}",
                bad.join(", ")
            ));
        }
    }

    assert!(
        errors.is_empty(),
        "workspace class/layering violations:\n  - {}",
        errors.join("\n  - ")
    );
}

#[test]
fn deny_toml_wrappers_match_shipped_dependents() {
    let snap = snapshot();
    let deny_toml = read_toml(&snap.root.join("deny.toml"));
    let deny_list = require(
        deny_toml
            .get("bans")
            .and_then(|v| v.get("deny"))
            .and_then(TomlValue::as_array),
        "[bans].deny in deny.toml",
    );

    let mut granted: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for entry in deny_list {
        let Some(table) = entry.as_table() else {
            continue;
        };
        let Some(crate_name) = table.get("crate").and_then(TomlValue::as_str) else {
            continue;
        };
        let wrappers: BTreeSet<String> = table
            .get("wrappers")
            .and_then(TomlValue::as_array)
            .into_iter()
            .flatten()
            .filter_map(TomlValue::as_str)
            .map(str::to_owned)
            .collect();
        granted.insert(crate_name.to_owned(), wrappers);
    }

    let mut errors = Vec::new();
    for boundary in BOUNDARY_CRATES {
        let Some(allowed) = granted.get(*boundary) else {
            errors.push(format!(
                "deny.toml is missing `[bans].deny` entry for `{boundary}`"
            ));
            continue;
        };
        let dependents: BTreeSet<String> = snap
            .shipped_edges
            .iter()
            .filter(|(_, edges)| edges.contains(*boundary))
            .map(|(name, _)| name.clone())
            .collect();
        for missing in dependents.difference(allowed) {
            errors.push(format!(
                "deny.toml does not let `{missing}` use `{boundary}`"
            ));
        }
        for unused in allowed.difference(&dependents) {
            errors.push(format!(
                "deny.toml grants `{unused}` an unused wrapper for `{boundary}`"
            ));
        }
    }

    // Keep every workspace-member wrapper listed in `deny.toml` free of stale grants.
    for (banned, allowed) in &granted {
        if BOUNDARY_CRATES.contains(&banned.as_str()) {
            continue;
        }
        let dependents: BTreeSet<String> = snap
            .shipped_edges
            .iter()
            .filter(|(_, edges)| edges.contains(banned))
            .map(|(name, _)| name.clone())
            .collect();
        for missing in dependents.difference(allowed) {
            errors.push(format!("deny.toml does not let `{missing}` use `{banned}`"));
        }
        for unused in allowed.difference(&dependents) {
            if snap.members.contains_key(unused) {
                errors.push(format!(
                    "deny.toml grants `{unused}` an unused wrapper for `{banned}`"
                ));
            }
        }
    }

    assert!(
        errors.is_empty(),
        "deny.toml wrapper drift:\n  - {}",
        errors.join("\n  - ")
    );
}

#[test]
fn served_crates_satisfy_safety_and_clippy_rules() {
    let snap = snapshot();
    let rules = rules_table(snap);
    let workspace_lints = require(
        snap.workspace_toml
            .get("workspace")
            .and_then(|v| v.get("lints"))
            .and_then(TomlValue::as_table),
        "[workspace.lints] table",
    );
    let mut errors = Vec::new();
    let classes = classify_members(snap, &mut errors);

    let expected_methods = require(
        rules
            .get("disallowed-methods")
            .and_then(TomlValue::as_array),
        "disallowed-methods array",
    );
    let expected_types = require(
        rules.get("disallowed-types").and_then(TomlValue::as_array),
        "disallowed-types array",
    );
    let required_paths: BTreeSet<String> = expected_methods
        .iter()
        .chain(expected_types.iter())
        .map(entry_path)
        .collect();
    assert!(
        !required_paths.is_empty(),
        "[workspace.metadata.rules] must disallow at least one path"
    );

    // 1. Custom `[lints]` overrides must keep every mandatory safety lint denied.
    for (crate_name, manifest_path) in &snap.members {
        let manifest = read_toml(manifest_path);
        let Some(lints) = manifest.get("lints").and_then(TomlValue::as_table) else {
            errors.push(format!("`{crate_name}` is missing `[lints]`"));
            continue;
        };
        if lints.get("workspace").and_then(TomlValue::as_bool) == Some(true) {
            continue;
        }
        for (table, lint) in MANDATORY_DENY_LINTS {
            let level = lint_level(lints, table, lint);
            if !matches!(level.as_deref(), Some("deny" | "forbid")) {
                errors.push(format!(
                    "`{crate_name}` overrides [lints] without `{table}.{lint} = \"deny\"`"
                ));
            }
        }
    }

    // 2. No served crate carries a shadowing `.clippy.toml`, and every plugin crate's
    //    `clippy.toml` states the workspace's exact structured rules (independent of comments).
    for (crate_name, manifest_path) in &snap.members {
        let Some(kind) = classes.get(crate_name) else {
            continue;
        };
        if !SERVED_CLASSES.contains(&kind.as_str()) {
            continue;
        }
        let dir = require(manifest_path.parent(), "manifest parent dir");
        let stray = dir.join(".clippy.toml");
        if stray.is_file() {
            let rel = stray.strip_prefix(&snap.root).unwrap_or(&stray);
            errors.push(format!(
                "`{crate_name}` has {}, which Clippy reads before clippy.toml",
                rel.display()
            ));
        }
        if kind == "plugin" {
            let clippy_path = dir.join("clippy.toml");
            if !clippy_path.is_file() {
                continue;
            }
            let parsed = read_toml(&clippy_path);
            let rel = clippy_path
                .strip_prefix(&snap.root)
                .unwrap_or(&clippy_path)
                .display();
            if parsed
                .get("disallowed-methods")
                .and_then(TomlValue::as_array)
                != Some(expected_methods)
            {
                errors.push(format!(
                    "{rel} `disallowed-methods` differs from `[workspace.metadata.rules]`"
                ));
            }
            if parsed.get("disallowed-types").and_then(TomlValue::as_array) != Some(expected_types)
            {
                errors.push(format!(
                    "{rel} `disallowed-types` differs from `[workspace.metadata.rules]`"
                ));
            }
            if parsed
                .get("allow-unwrap-in-tests")
                .and_then(TomlValue::as_bool)
                != Some(true)
                || parsed
                    .get("allow-expect-in-tests")
                    .and_then(TomlValue::as_bool)
                    != Some(true)
            {
                errors.push(format!(
                    "{rel} must set `allow-unwrap-in-tests = true` and `allow-expect-in-tests = true`"
                ));
            }
        }
    }

    // 3. Every served non-backend crate must satisfy `unsafe`, `wrappers`, and `disallowed`
    //    unless explicitly tracked in `[workspace.metadata.rules.pending.<rule>]`.
    let mut broken: BTreeMap<&str, BTreeSet<String>> = RULE_NAMES
        .iter()
        .map(|rule| (*rule, BTreeSet::new()))
        .collect();
    for (crate_name, manifest_path) in &snap.members {
        let Some(kind) = classes.get(crate_name) else {
            continue;
        };
        if !SERVED_CLASSES.contains(&kind.as_str()) || kind == "backend" {
            continue;
        }
        let manifest = read_toml(manifest_path);
        if !forbids_unsafe(&manifest, workspace_lints) {
            require(broken.get_mut("unsafe"), "unsafe bucket").insert(crate_name.clone());
        }
        if snap.shipped_edges.get(crate_name).is_some_and(|edges| {
            BOUNDARY_CRATES
                .iter()
                .any(|boundary| edges.contains(*boundary))
        }) {
            require(broken.get_mut("wrappers"), "wrappers bucket").insert(crate_name.clone());
        }
        let dir = require(manifest_path.parent(), "manifest parent dir");
        let clippy_path = dir.join("clippy.toml");
        if !clippy_path.is_file() || !required_paths.is_subset(&disallowed_paths(&clippy_path)) {
            require(broken.get_mut("disallowed"), "disallowed bucket").insert(crate_name.clone());
        }
    }

    let pending_table = require(
        rules.get("pending").and_then(TomlValue::as_table),
        "[workspace.metadata.rules.pending] table",
    );
    for key in pending_table.keys() {
        if !RULE_NAMES.contains(&key.as_str()) {
            errors.push(format!("pending crates listed for unknown rule `{key}`"));
        }
    }
    for rule in RULE_NAMES {
        let mut listed = BTreeSet::new();
        if let Some(groups) = pending_table.get(*rule).and_then(TomlValue::as_array) {
            for group in groups {
                let crates = require(
                    group.get("crates").and_then(TomlValue::as_array),
                    "pending group `crates` array",
                );
                for item in crates {
                    let crate_name = require(item.as_str(), "pending crate string").to_owned();
                    if !listed.insert(crate_name.clone()) {
                        errors.push(format!("`{crate_name}` is listed twice for `{rule}`"));
                    }
                }
            }
        }
        let actual = &broken[rule];
        let joined: Vec<&str> = actual.difference(&listed).map(String::as_str).collect();
        let left: Vec<&str> = listed.difference(actual).map(String::as_str).collect();
        if !joined.is_empty() {
            errors.push(format!(
                "rule `{rule}` broken by unlisted crate(s): {}",
                joined.join(", ")
            ));
        }
        if !left.is_empty() {
            errors.push(format!(
                "rule `{rule}` now holds for still-listed crate(s): {}",
                left.join(", ")
            ));
        }
    }

    assert!(
        errors.is_empty(),
        "workspace safety/clippy rule violations:\n  - {}",
        errors.join("\n  - ")
    );
}

#[test]
fn subworkspace_lockfiles_match_root_cargo_lock() {
    let snap = snapshot();
    let root_lock = read_toml(&snap.root.join("Cargo.lock"));
    let root_pkgs: BTreeSet<(String, String)> = root_lock
        .get("package")
        .and_then(TomlValue::as_array)
        .into_iter()
        .flatten()
        .filter_map(|pkg| {
            let name = pkg.get("name")?.as_str()?.to_owned();
            let version = pkg.get("version")?.as_str()?.to_owned();
            Some((name, version))
        })
        .collect();

    let sub_lock_rel = Path::new("tests/deployments/Cargo.lock");
    let sub_lock_path = snap.root.join(sub_lock_rel);
    assert!(
        sub_lock_path.is_file(),
        "expected sub-workspace lockfile at {}",
        sub_lock_rel.display()
    );
    let sub_lock = read_toml(&sub_lock_path);
    let mut drift = Vec::new();
    for pkg in sub_lock
        .get("package")
        .and_then(TomlValue::as_array)
        .into_iter()
        .flatten()
    {
        if pkg.get("source").is_none() {
            continue;
        }
        let name = require(pkg["name"].as_str(), "pkg name").to_owned();
        let version = require(pkg["version"].as_str(), "pkg version").to_owned();
        if !root_pkgs.contains(&(name.clone(), version.clone())) {
            drift.push(format!("{name} {version}"));
        }
    }

    assert!(
        drift.is_empty(),
        "`{}` drifts from root `Cargo.lock`: {}",
        sub_lock_rel.display(),
        drift.join(", ")
    );
}
