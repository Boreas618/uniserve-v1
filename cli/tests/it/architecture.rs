//! Workspace layer boundary enforcement via `cargo metadata`.
//!
//! Guards the three-layer architecture invariants continuously in CI:
//! - Layer 1 (`core` / `evoserve-core`): depends only on Verus runtime crates (`vstd`,
//!   `verus_builtin`, `verus_builtin_macros`), zero workspace crates, zero default `serde`.
//! - Cross-layer SDK (`sdk/*`): never depends on `backends/*`, `cli`, or `packages/*`
//!   (prevents `daemon -> proto -> processing` transitive pollution).
//! - `backends/daemon`: never links `wasmtime`, `engine`, or `packages/*`.
//! - `backends/engine`: never directly depends on `wasmtime` or concrete `packages/*`.
//! - Layer 3 (`packages/*`): never depends on native runtime/execution/device backends or `cli`.
//!
//! A crate is identified by its package id, never by its name alone: a member of the workspace
//! and a crate of a registry may share a name (the `slab` allocator plugin and crates.io's
//! `slab`, which the daemon links through its async runtime), and a registry may provide several
//! versions of one crate. The dependency edges are cargo's resolved graph, whose every edge names
//! the package id it resolved to and the kinds (normal, build, dev) it is declared as.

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
    /// The dependencies the manifest declares, optional ones included.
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

/// A package of the resolved graph and the packages it depends on.
#[derive(Deserialize)]
struct Node {
    id: String,
    deps: Vec<Edge>,
}

/// A resolved dependency: the package id it resolved to and every kind it is declared as.
#[derive(Deserialize)]
struct Edge {
    pkg: String,
    dep_kinds: Vec<EdgeKind>,
}

/// One declaration of a resolved dependency: `None` for a normal dependency, `"build"` or `"dev"`
/// otherwise.
#[derive(Deserialize)]
struct EdgeKind {
    kind: Option<String>,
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

/// A member of the workspace and its directory relative to the workspace root.
struct Member<'a> {
    package: &'a Package,
    dir: String,
}

/// The workspace's resolved dependency graph, every package by its id.
struct Graph<'a> {
    packages: BTreeMap<&'a str, &'a Package>,
    nodes: BTreeMap<&'a str, &'a Node>,
    /// The workspace's members by id.
    members: BTreeMap<&'a str, Member<'a>>,
    /// The ids of the workspace's members by name, which cargo keeps unique within a workspace.
    member_ids: BTreeMap<&'a str, &'a str>,
}

impl<'a> Graph<'a> {
    fn new(meta: &'a Metadata) -> Self {
        let workspace: BTreeSet<&str> = meta.workspace_members.iter().map(String::as_str).collect();
        let packages: BTreeMap<&str, &Package> =
            meta.packages.iter().map(|p| (p.id.as_str(), p)).collect();
        let nodes = meta
            .resolve
            .nodes
            .iter()
            .map(|n| (n.id.as_str(), n))
            .collect();

        let members: BTreeMap<&str, Member<'_>> = meta
            .packages
            .iter()
            .filter(|p| workspace.contains(p.id.as_str()))
            .map(|package| {
                let dir = rel_dir(&meta.workspace_root, &package.manifest_path);
                (package.id.as_str(), Member { package, dir })
            })
            .collect();
        let member_ids = members
            .values()
            .map(|m| (m.package.name.as_str(), m.package.id.as_str()))
            .collect();

        Self {
            packages,
            nodes,
            members,
            member_ids,
        }
    }

    /// The workspace member named `name`, which must exist: a rule about a crate the workspace
    /// no longer holds would hold vacuously.
    fn member(&self, name: &str) -> &Member<'a> {
        let id = self
            .member_ids
            .get(name)
            .unwrap_or_else(|| panic!("`{name}` must be a member of the workspace"));
        &self.members[id]
    }

    /// The members whose directory lies under `prefix` (such as `"packages/"`).
    fn members_under(&self, prefix: &str) -> impl Iterator<Item = &Member<'a>> {
        self.members
            .values()
            .filter(move |m| m.dir.starts_with(prefix))
    }

    /// The package `id` names.
    fn package(&self, id: &str) -> &'a Package {
        self.packages[id]
    }

    /// The directories of the members `ids` names, for a refusal's message.
    fn dirs<'i>(&self, ids: impl Iterator<Item = &'i &'a str>) -> Vec<&str>
    where
        'a: 'i,
    {
        ids.map(|id| self.members[*id].dir.as_str()).collect()
    }

    /// Whether `id` names a crate from outside the workspace (a registry or git source) named
    /// `name`, never a workspace member that shares its name.
    fn is_external(&self, id: &str, name: &str) -> bool {
        !self.members.contains_key(id) && self.package(id).name == name
    }

    /// The ids of the packages `id` depends on as a normal dependency (not only as a build or dev
    /// dependency), as cargo resolved them.
    fn normal_deps(&self, id: &str) -> BTreeSet<&'a str> {
        self.nodes
            .get(id)
            .map(|node| {
                node.deps
                    .iter()
                    .filter(|edge| edge.dep_kinds.iter().any(|kind| kind.kind.is_none()))
                    .map(|edge| edge.pkg.as_str())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The ids of every package `id` links through normal dependencies alone: its production
    /// graph, which no test-only or build-script dependency of any crate on the way widens.
    fn normal_closure(&self, id: &str) -> BTreeSet<&'a str> {
        let mut closure = BTreeSet::new();
        let mut queue: VecDeque<&str> = self.normal_deps(id).into_iter().collect();
        while let Some(next) = queue.pop_front() {
            if closure.insert(next) {
                queue.extend(self.normal_deps(next));
            }
        }
        closure
    }
}

#[test]
fn three_layer_architecture_dependency_boundaries_hold() {
    let meta = load_metadata();
    let graph = Graph::new(&meta);
    let package_ids: BTreeSet<&str> = graph
        .members_under("packages/")
        .map(|m| m.package.id.as_str())
        .collect();

    // 1. Layer 1 (`core` / `evoserve-core`): only Verus runtime crates as unconditional normal
    //    deps, plus default-off optional `serde` for host wire adapters. The rule reads the
    //    manifest's declarations, which state whether a dependency is optional.
    let core = graph.member("evoserve-core");
    assert_eq!(core.dir, "core", "evoserve-core must live in core/");
    let allowed_core: BTreeSet<&str> = ["vstd", "verus_builtin", "verus_builtin_macros"]
        .into_iter()
        .collect();
    for dep in core
        .package
        .dependencies
        .iter()
        .filter(|dep| dep.kind.is_none())
    {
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
    for dep in graph.normal_deps(&core.package.id) {
        assert!(
            !graph.members.contains_key(dep),
            "evoserve-core must depend on no workspace crate, but depends on `{}`",
            graph.package(dep).name
        );
    }
    if let Some(default_features) = core.package.features.get("default") {
        assert!(
            !default_features
                .iter()
                .any(|f| f == "serde" || f == "dep:serde"),
            "evoserve-core default features must never enable serde"
        );
    }

    // 1b. `cli/` (`evoserve-cli`): decoupled from FFmpeg (`media`) and Hub downloads (`download`).
    let cli = graph.member("evoserve-cli");
    assert_eq!(cli.dir, "cli", "evoserve-cli must live in cli/");
    let cli_normal = graph.normal_deps(&cli.package.id);
    for forbidden in ["media", "download"] {
        assert!(
            !cli_normal.contains(graph.member(forbidden).package.id.as_str()),
            "evoserve-cli normal dependency `{forbidden}` violates CLI isolation"
        );
    }
    for forbidden in ["hf-hub", "reqwest"] {
        assert!(
            !cli_normal
                .iter()
                .any(|dep| graph.is_external(dep, forbidden)),
            "evoserve-cli normal dependency `{forbidden}` violates CLI isolation"
        );
    }

    // 2. Cross-layer SDK (`sdk/*`): never depends on backends/*, cli, or packages/*.
    for sdk in graph.members_under("sdk/") {
        for dep in graph.normal_deps(&sdk.package.id) {
            let Some(member) = graph.members.get(dep) else {
                continue;
            };
            assert!(
                !member.dir.starts_with("backends/")
                    && !member.dir.starts_with("packages/")
                    && member.dir != "cli",
                "SDK crate `{}` ({}) must not depend on `{}` ({})",
                sdk.package.name,
                sdk.dir,
                member.package.name,
                member.dir
            );
        }
    }

    // 3. `backends/daemon`: no wasmtime, no engine, no packages/*, neither directly nor in its
    //    production graph (the closure of normal dependencies, which the testkit dev-dependency
    //    does not widen).
    let daemon = graph.member("daemon");
    assert_eq!(daemon.dir, "backends/daemon");
    let engine = graph.member("engine");
    let daemon_normal = graph.normal_deps(&daemon.package.id);
    let daemon_prod = graph.normal_closure(&daemon.package.id);
    for (graph_name, linked) in [("direct", &daemon_normal), ("production", &daemon_prod)] {
        assert!(
            !linked.iter().any(|dep| graph.is_external(dep, "wasmtime")),
            "daemon {graph_name} dependency graph includes `wasmtime`"
        );
        assert!(
            !linked.contains(engine.package.id.as_str()),
            "daemon {graph_name} dependency graph includes `engine`"
        );
        let packages = graph.dirs(linked.intersection(&package_ids));
        assert!(
            packages.is_empty(),
            "daemon {graph_name} dependency graph must not link packages {packages:?}"
        );
    }

    // 4. `backends/engine`: no direct wasmtime, no concrete packages/*.
    assert_eq!(engine.dir, "backends/engine");
    let engine_normal = graph.normal_deps(&engine.package.id);
    assert!(
        !engine_normal
            .iter()
            .any(|dep| graph.is_external(dep, "wasmtime")),
        "engine must isolate wasmtime behind backends/registry"
    );
    let packages = graph.dirs(engine_normal.intersection(&package_ids));
    assert!(
        packages.is_empty(),
        "engine must not directly link packages {packages:?}"
    );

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
        "nn",
        "compile",
        "media",
        "download",
    ]
    .into_iter()
    .map(|name| graph.member(name).package.id.as_str())
    .collect();
    for package in graph.members_under("packages/") {
        for dep in graph.normal_deps(&package.package.id) {
            assert!(
                !forbidden_for_packages.contains(dep),
                "WebAssembly package `{}` ({}) must not depend on native crate `{}`",
                package.package.name,
                package.dir,
                graph.package(dep).name
            );
        }
    }
}
