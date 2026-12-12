//! Where the files of a package's source lie in its staging root, whatever directories the
//! leader read them from.
//!
//! Cargo names a path package by its manifest's directory: the package's identity, the hash its
//! artifacts are named by and every fingerprint of a crate that depends on it follow from that
//! path. A source read from a fresh checkout (another worktree, another sysroot of the
//! executable) names the same crates at other directories, so staging its files at the paths
//! the leader read them from makes every path package a new one to Cargo, which builds them all
//! again from nothing. The files are staged instead by what they are:
//!
//! - a source root (the outermost directory of a workspace the copy holds the manifest of, or
//!   the directory of a package of no such workspace) lies in a directory named by the names its
//!   own manifest states ([`Placement::of`]): its package's, and its workspace's dependencies'.
//!   No path and no member list enters the name, so every checkout of the same workspace shares
//!   it, and so does every copy that holds another subset of its packages (a copy lists as
//!   members only the packages it holds): a deployment that gains or drops a package of a
//!   workspace keeps the staged paths of the others, and Cargo their units;
//! - a toolchain or cargo configuration file of a parent of the root package, which cargo and
//!   rustup read from the directory a build runs in and its parents, lies in a level of its own
//!   above the roots, outermost first, so each is still a parent's;
//! - a manifest that names a path package by an absolute path, or by a relative one into another
//!   root, names it at its staged directory ([`Placement::manifest`]).
//!
//! Two copies of the same crates then stage each file at the same path, and a file of the same
//! bytes keeps its modification time (`super::sync_staging`), so Cargo rebuilds only the crates
//! whose files changed and the crates that depend on them.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};

use sha2::Digest as _;

/// The directory name of each level of a staging root: the levels of the root package's
/// parents that hold configuration, outermost first, each inside the one before, and inside the
/// last the source roots.
const LEVEL: &str = "source";

/// The places of a copy's files in its staging root, as relative paths beneath it.
pub(super) struct Placement {
    /// Each source root, by its directory on the leader, and its staged directory.
    roots: BTreeMap<PathBuf, PathBuf>,
    /// Each parent directory of the root package whose configuration the copy holds, and its
    /// staged directory.
    levels: BTreeMap<PathBuf, PathBuf>,
}

impl Placement {
    /// The placement of the copy of the files `files` (absolute paths on the leader), of which
    /// `manifests` are the `Cargo.toml` files with their bytes.
    pub(super) fn of(files: &[PathBuf], manifests: &BTreeMap<PathBuf, Vec<u8>>) -> Self {
        let workspaces: BTreeSet<&Path> = manifests
            .iter()
            .filter(|(_, bytes)| declares_workspace(bytes))
            .filter_map(|(manifest, _)| manifest.parent())
            .collect();
        let packages: BTreeSet<&Path> = manifests
            .keys()
            .filter_map(|manifest| manifest.parent())
            .collect();

        // A file's root: its outermost ancestor that is a workspace's root, or else its nearest
        // ancestor that is a package's directory.
        let root_of = |file: &Path| -> Option<PathBuf> {
            let parents = file.ancestors().skip(1);
            parents
                .clone()
                .filter(|parent| workspaces.contains(parent))
                .last()
                .or_else(|| parents.clone().find(|parent| packages.contains(parent)))
                .map(Path::to_path_buf)
        };
        let mut roots: BTreeSet<PathBuf> = BTreeSet::new();
        let mut loose: BTreeSet<PathBuf> = BTreeSet::new();
        for file in files {
            match root_of(file) {
                Some(root) => {
                    roots.insert(root);
                }
                None => {
                    loose.insert(owner(file));
                }
            }
        }

        // The levels, outermost first (fewest components), each inside the one before.
        let mut owners: Vec<PathBuf> = loose.into_iter().collect();
        owners.sort_by_key(|owner| (owner.components().count(), owner.clone()));
        let mut level = PathBuf::from(LEVEL);
        let mut levels = BTreeMap::new();
        for owner in owners {
            levels.insert(owner, level.clone());
            level.push(LEVEL);
        }

        // Each root named by what its own manifest states it is (`root_identity`), not by the
        // packages the copy holds of it, which differ from one deployment to another. Roots of
        // one identity in one copy (two checkouts of one tree) are told apart by their order.
        let mut named: BTreeMap<String, usize> = BTreeMap::new();
        let roots = roots
            .into_iter()
            .map(|root| {
                let identity = manifests
                    .get(&root.join("Cargo.toml"))
                    .map(|bytes| root_identity(bytes))
                    .unwrap_or_default();
                let mut digest = sha2::Sha256::new();
                for text in &identity {
                    digest.update((text.len() as u64).to_le_bytes());
                    digest.update(text.as_bytes());
                }
                let digest: [u8; 32] = digest.finalize().into();
                let name: String = digest[..8]
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect();
                let seen = named.entry(name.clone()).or_default();
                let name = match *seen {
                    0 => name,
                    count => format!("{name}-{count}"),
                };
                *seen += 1;
                (root, level.join(name))
            })
            .collect();
        Self { roots, levels }
    }

    /// The staged place of `path` (an absolute path on the leader, a file or a directory) and
    /// the root that holds it, when one does.
    fn rooted(&self, path: &Path) -> Option<(PathBuf, &Path)> {
        self.roots
            .iter()
            .filter(|(root, _)| path.starts_with(root))
            .max_by_key(|(root, _)| root.components().count())
            .map(|(root, staged)| {
                let inside = path.strip_prefix(root).unwrap_or(Path::new(""));
                (staged.join(inside), root.as_path())
            })
    }

    /// The staged place of the directory `directory` (an absolute path on the leader) when a
    /// root holds it, relative to the staging root: what names a source root by what it holds,
    /// which every checkout of the same crates shares.
    pub(super) fn directory(&self, directory: &Path) -> Option<PathBuf> {
        self.rooted(directory).map(|(staged, _)| staged)
    }

    /// The staged place of the file `file` (an absolute path on the leader), relative to the
    /// staging root; `None` for a file of no root and no level.
    pub(super) fn file(&self, file: &Path) -> Option<PathBuf> {
        if let Some((staged, _)) = self.rooted(file) {
            return Some(staged);
        }
        let owner = owner(file);
        let level = self.levels.get(&owner)?;
        Some(level.join(file.strip_prefix(&owner).ok()?))
    }

    /// The bytes of the manifest `manifest` (an absolute path on the leader) as staged under
    /// `stage_root`: each dependency or `[package].workspace` path that names a package by an
    /// absolute path, or by a relative one into another root, names it at its staged directory;
    /// `None` when no path changes.
    pub(super) fn manifest(
        &self,
        manifest: &Path,
        bytes: &[u8],
        stage_root: &Path,
    ) -> Option<Vec<u8>> {
        let text = std::str::from_utf8(bytes).ok()?;
        let mut table = text.parse::<toml::Table>().ok()?;
        let directory = manifest.parent()?;
        let (_, own_root) = self.rooted(manifest)?;

        let rewrite = |value: &mut toml::Value| -> bool {
            let Some(stated) = value.as_str() else {
                return false;
            };
            let named = Path::new(stated);
            let target = normalize(&directory.join(named));
            let Some((staged, root)) = self.rooted(&target) else {
                return false;
            };
            if !named.is_absolute() && root == own_root {
                return false;
            }
            let updated = stage_root.join(staged).to_string_lossy().into_owned();
            if updated == stated {
                return false;
            }
            *value = toml::Value::String(updated);
            true
        };

        let mut changed = false;
        if let Some(pkg) = table.get_mut("package").and_then(toml::Value::as_table_mut)
            && let Some(workspace) = pkg.get_mut("workspace")
        {
            changed |= rewrite(workspace);
        }
        changed |= rewrite_dependency_tables(&mut table, &rewrite);
        if let Some(workspace) = table
            .get_mut("workspace")
            .and_then(toml::Value::as_table_mut)
            && let Some(deps) = workspace
                .get_mut("dependencies")
                .and_then(toml::Value::as_table_mut)
        {
            changed |= rewrite_dep_entries(deps, &rewrite);
        }
        if let Some(targets) = table.get_mut("target").and_then(toml::Value::as_table_mut) {
            for (_, target) in targets.iter_mut() {
                if let Some(target) = target.as_table_mut() {
                    changed |= rewrite_dependency_tables(target, &rewrite);
                }
            }
        }
        if let Some(patches) = table.get_mut("patch").and_then(toml::Value::as_table_mut) {
            for (_, patch) in patches.iter_mut() {
                if let Some(patch) = patch.as_table_mut() {
                    changed |= rewrite_dep_entries(patch, &rewrite);
                }
            }
        }

        if !changed {
            return None;
        }
        toml::to_string(&table).ok().map(String::into_bytes)
    }
}

/// The directory a file belongs to as configuration: the parent of a `.cargo` directory for a
/// cargo configuration file, the file's own directory otherwise.
fn owner(file: &Path) -> PathBuf {
    let parent = file.parent().unwrap_or(Path::new("/"));
    if parent.file_name().is_some_and(|name| name == ".cargo") {
        parent.parent().unwrap_or(parent).to_path_buf()
    } else {
        parent.to_path_buf()
    }
}

/// The name of the package the manifest of `bytes` states; empty for a manifest of a workspace
/// alone.
fn package_name(bytes: &[u8]) -> String {
    std::str::from_utf8(bytes)
        .ok()
        .and_then(|text| text.parse::<toml::Table>().ok())
        .and_then(|table| Some(table.get("package")?.get("name")?.as_str()?.to_owned()))
        .unwrap_or_default()
}

/// What the manifest of a source root, of `bytes`, states the root is, by names alone: the
/// package it states, whether it declares a workspace, and the names of the dependencies the
/// workspace states for its members. Nothing in it is a path or a member list: a checkout at
/// another directory states other paths, and a copy states as members only the packages it holds,
/// so both differ between copies of the same workspace, while these names do not.
fn root_identity(bytes: &[u8]) -> Vec<String> {
    let Some(table) = std::str::from_utf8(bytes)
        .ok()
        .and_then(|text| text.parse::<toml::Table>().ok())
    else {
        return Vec::new();
    };
    let mut identity = Vec::new();
    let name = package_name(bytes);
    if !name.is_empty() {
        identity.push(format!("package {name}"));
    }
    if let Some(workspace) = table.get("workspace") {
        identity.push("workspace".to_owned());
        let mut dependencies: Vec<&String> = workspace
            .get("dependencies")
            .and_then(toml::Value::as_table)
            .map(|dependencies| dependencies.keys().collect())
            .unwrap_or_default();
        dependencies.sort();
        identity.extend(
            dependencies
                .into_iter()
                .map(|name| format!("dependency {name}")),
        );
    }
    identity
}

/// Whether the manifest of `bytes` declares a workspace.
fn declares_workspace(bytes: &[u8]) -> bool {
    std::str::from_utf8(bytes)
        .ok()
        .and_then(|text| text.parse::<toml::Table>().ok())
        .is_some_and(|table| table.contains_key("workspace"))
}

/// Rewrites `path` keys in `[dependencies]`, `[dev-dependencies]`, and `[build-dependencies]`
/// tables of `table`.
fn rewrite_dependency_tables(
    table: &mut toml::Table,
    rewrite: &impl Fn(&mut toml::Value) -> bool,
) -> bool {
    const KINDS: [&str; 3] = ["dependencies", "dev-dependencies", "build-dependencies"];
    let mut changed = false;
    for kind in KINDS {
        if let Some(deps) = table.get_mut(kind).and_then(toml::Value::as_table_mut) {
            changed |= rewrite_dep_entries(deps, rewrite);
        }
    }
    changed
}

/// Rewrites each dependency entry's `path` key inside a dependency or patch table.
fn rewrite_dep_entries(
    deps: &mut toml::Table,
    rewrite: &impl Fn(&mut toml::Value) -> bool,
) -> bool {
    let mut changed = false;
    for (_, dep) in deps.iter_mut() {
        if let Some(dep) = dep.as_table_mut()
            && let Some(path) = dep.get_mut("path")
        {
            changed |= rewrite(path);
        }
    }
    changed
}

/// `path` with its `.` and `..` components resolved lexically.
pub(super) fn normalize(path: &Path) -> PathBuf {
    let mut normal = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                normal.pop();
            }
            other => normal.push(other),
        }
    }
    normal
}
