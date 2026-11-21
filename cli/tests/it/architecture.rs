//! Workspace layer boundary enforcement via `cargo metadata`.
//!
//! Guards the three-layer architecture invariants continuously in CI:
//! - Layer 1 (`core` / `evoserve-core`): depends only on Verus runtime crates (`vstd`,
//!   `verus_builtin`, `verus_builtin_macros`), zero workspace crates, zero default `serde`.
//! - Cross-layer SDK (`sdk/*`): never depends on `backends/*`, `cli`, or `packages/*`
//!   (prevents `daemon -> proto -> processing` transitive pollution).
//! - `backends/daemon`: never links `wasmtime`, `engine`, `processing`, or `packages/*`.
//! - `backends/engine`: never directly depends on `wasmtime` or concrete `packages/*`.
//! - Layer 3 (`packages/*`): never depends on native runtime/execution/device backends or `cli`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::Deserialize;

#[derive(Deserialize)]
struct Metadata {
    workspace_root: PathBuf,
    workspace_members: Vec<String>,
    packages: Vec<Package>,
    resolve: Resolve,
}

#[derive(Deserialize)]
struct Package {
    id: String,
    name: String,
    manifest_path: PathBuf,
    dependencies: Vec<Dependency>,
    #[serde(default)]
    features: BTreeMap<String, Vec<String>>,
}

#[derive(Deserialize)]
struct Dependency {
    name: String,
    kind: Option<String>,
    #[serde(default)]
    optional: bool,
}

#[derive(Deserialize)]
struct Resolve {
    nodes: Vec<Node>,
}

#[derive(Deserialize)]
struct Node {
    id: String,
    dependencies: Vec<String>,
}

fn load_metadata() -> Metadata {
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let output = Command::new(cargo)
        .args(["metadata", "--format-version", "1", "--offline"])
        .output()
        .expect("run cargo metadata --offline");
    assert!(
        output.status.success(),
        "cargo metadata failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("parse cargo metadata JSON")
}

fn rel_dir(root: &Path, manifest: &Path) -> String {
    manifest
        .parent()
        .and_then(|dir| dir.strip_prefix(root).ok())
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_default()
}

fn normal_deps(pkg: &Package) -> BTreeSet<&str> {
    pkg.dependencies
        .iter()
        .filter(|dep| dep.kind.is_none())
        .map(|dep| dep.name.as_str())
        .collect()
}

fn transitive_deps<'a>(
    start_id: &str,
    nodes: &'a BTreeMap<&'a str, &'a Node>,
    pkg_by_id: &'a BTreeMap<&'a str, &'a Package>,
) -> BTreeSet<&'a str> {
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    if let Some(root) = nodes.get(start_id) {
        for dep in &root.dependencies {
            queue.push_back(dep.as_str());
        }
    }
    while let Some(id) = queue.pop_front() {
        if !visited.insert(id) {
            continue;
        }
        if let Some(node) = nodes.get(id) {
            for dep in &node.dependencies {
                queue.push_back(dep.as_str());
            }
        }
    }
    visited
        .into_iter()
        .filter_map(|id| pkg_by_id.get(id).map(|p| p.name.as_str()))
        .collect()
}

#[test]
fn three_layer_architecture_dependency_boundaries_hold() {
    let meta = load_metadata();
    let ws_members: BTreeSet<&str> = meta.workspace_members.iter().map(String::as_str).collect();
    let pkg_by_id: BTreeMap<&str, &Package> =
        meta.packages.iter().map(|p| (p.id.as_str(), p)).collect();
    let nodes: BTreeMap<&str, &Node> = meta
        .resolve
        .nodes
        .iter()
        .map(|n| (n.id.as_str(), n))
        .collect();

    let mut ws_packages: BTreeMap<&str, (&Package, String)> = BTreeMap::new();
    for pkg in &meta.packages {
        if ws_members.contains(pkg.id.as_str()) {
            let rel = rel_dir(&meta.workspace_root, &pkg.manifest_path);
            ws_packages.insert(pkg.name.as_str(), (pkg, rel));
        }
    }

    let backend_names: BTreeSet<&str> = ws_packages
        .iter()
        .filter(|(_, (_, rel))| rel.starts_with("backends/"))
        .map(|(name, _)| *name)
        .collect();
    let package_names: BTreeSet<&str> = ws_packages
        .iter()
        .filter(|(_, (_, rel))| rel.starts_with("packages/"))
        .map(|(name, _)| *name)
        .collect();

    // 1. Layer 1 (`core` / `evoserve-core`): only Verus runtime crates as unconditional normal
    //    deps, plus default-off optional `serde` for host wire adapters.
    let (core_pkg, core_rel) = ws_packages
        .get("evoserve-core")
        .expect("evoserve-core must be in workspace");
    assert_eq!(core_rel, "core", "evoserve-core must live in core/");
    let allowed_core: BTreeSet<&str> =
        ["vstd", "verus_builtin", "verus_builtin_macros"].into_iter().collect();
    for dep in core_pkg.dependencies.iter().filter(|dep| dep.kind.is_none()) {
        if dep.optional {
            assert_eq!(
                dep.name, "serde",
                "evoserve-core optional dependency `{}` violates Layer 1 purity",
                dep.name
            );
        } else {
            assert!(
                allowed_core.contains(dep.name.as_str()),
                "evoserve-core normal dependency `{}` violates Layer 1 purity",
                dep.name
            );
        }
    }
    if let Some(default_features) = core_pkg.features.get("default") {
        assert!(
            !default_features.iter().any(|f| f == "serde" || f == "dep:serde"),
            "evoserve-core default features must never enable serde"
        );
    }

    // 1b. `cli/` (`evoserve-cli`): decoupled from FFmpeg (`media`) and Hub downloads (`download`).
    let (cli_pkg, cli_rel) = ws_packages
        .get("evoserve-cli")
        .expect("evoserve-cli must be in workspace");
    assert_eq!(cli_rel, "cli", "evoserve-cli must live in cli/");
    let cli_normal = normal_deps(cli_pkg);
    for forbidden in ["media", "download", "hf-hub", "reqwest"] {
        assert!(
            !cli_normal.contains(forbidden),
            "evoserve-cli normal dependency `{forbidden}` violates CLI isolation"
        );
    }

    // 2. Cross-layer SDK (`sdk/*`): never depends on backends/*, cli, or packages/*.
    for (name, (pkg, rel)) in &ws_packages {
        if !rel.starts_with("sdk/") {
            continue;
        }
        for dep in normal_deps(pkg) {
            assert!(
                !backend_names.contains(dep) && !package_names.contains(dep) && dep != "evoserve-cli",
                "SDK crate `{name}` ({rel}) must not depend on `{dep}`"
            );
        }
    }

    // 3. `backends/daemon`: no wasmtime, no engine, no processing, no packages/*.
    let (daemon_pkg, daemon_rel) = ws_packages
        .get("daemon")
        .expect("daemon must be in workspace");
    assert_eq!(daemon_rel, "backends/daemon");
    let daemon_normal = normal_deps(daemon_pkg);
    for forbidden in ["wasmtime", "engine", "processing"] {
        assert!(
            !daemon_normal.contains(forbidden),
            "daemon directly depends on forbidden crate `{forbidden}`"
        );
    }
    let daemon_trans = transitive_deps(&daemon_pkg.id, &nodes, &pkg_by_id);
    // Note: Cargo resolve includes dev-deps in unified metadata; check normal closure directly
    // via a normal-only BFS so testkit dev-dep doesn't mask daemon's own production graph.
    let mut normal_queue = VecDeque::new();
    let mut daemon_prod = BTreeSet::new();
    let pkg_by_name: BTreeMap<&str, &Package> =
        meta.packages.iter().map(|p| (p.name.as_str(), p)).collect();
    for dep in &daemon_normal {
        normal_queue.push_back(*dep);
    }
    while let Some(dep_name) = normal_queue.pop_front() {
        if !daemon_prod.insert(dep_name) {
            continue;
        }
        if let Some(p) = pkg_by_name.get(dep_name) {
            for next in normal_deps(p) {
                normal_queue.push_back(next);
            }
        }
    }
    for forbidden in ["wasmtime", "engine", "processing"] {
        assert!(
            !daemon_prod.contains(forbidden),
            "daemon production dependency graph transitively includes `{forbidden}`"
        );
    }
    for pkg_name in &package_names {
        assert!(
            !daemon_prod.contains(pkg_name),
            "daemon production graph must not link package `{pkg_name}`"
        );
    }
    let _ = daemon_trans;

    // 4. `backends/engine`: no direct wasmtime, no concrete packages/*.
    let (engine_pkg, engine_rel) = ws_packages
        .get("engine")
        .expect("engine must be in workspace");
    assert_eq!(engine_rel, "backends/engine");
    let engine_normal = normal_deps(engine_pkg);
    assert!(
        !engine_normal.contains("wasmtime"),
        "engine must isolate wasmtime behind backends/registry"
    );
    for pkg_name in &package_names {
        assert!(
            !engine_normal.contains(pkg_name),
            "engine must not directly link package `{pkg_name}`"
        );
    }

    // 5. Layer 3 (`packages/*`): never depends on native runtime/device backends or cli.
    let forbidden_for_packages: BTreeSet<&str> = [
        "evoserve-cli",
        "daemon",
        "engine",
        "registry",
        "storage-server",
        "platform",
        "tensor",
        "ops",
        "kernels",
        "nn",
        "compile",
        "media",
        "download",
    ]
    .into_iter()
    .collect();
    for (name, (pkg, rel)) in &ws_packages {
        if !rel.starts_with("packages/") {
            continue;
        }
        for dep in normal_deps(pkg) {
            assert!(
                !forbidden_for_packages.contains(dep),
                "WebAssembly package `{name}` ({rel}) must not depend on native crate `{dep}`"
            );
        }
    }
}
