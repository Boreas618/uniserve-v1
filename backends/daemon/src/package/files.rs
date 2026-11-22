//! The files of a package's source: what cargo packages of it (`cargo package --list`), which is
//! what a module is built from.
//!
//! A package's directory holds more than its source: build products, a package of its own nested
//! in it, and what its repository ignores, such as a Python environment beside a package's
//! sources. A module's source and its digest hold none of them, so a file nothing builds from
//! neither enlarges the copy every node builds in nor changes the module.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::Context as _;
use ignore::Match;
use ignore::gitignore::{Gitignore, GitignoreBuilder};

use super::{LOCKFILE, MANIFEST};

/// The file of a directory that states which of the files beneath it its repository ignores.
const IGNORE_FILE: &str = ".gitignore";

/// The directory, or the file of a worktree, that makes a directory a repository's root.
const REPOSITORY: &str = ".git";

/// What decides which files of one package are its source.
struct Rules {
    /// The package's directory, which every path is matched beneath.
    root: PathBuf,
    /// `package.include`: when stated, the files it names are the source and no other.
    include: Option<Gitignore>,
    /// `package.exclude`, for a package that states no `include`: files it names are no source.
    exclude: Option<Gitignore>,
    /// Whether ignore files are read: for a package that states no `include`.
    ignore_files: bool,
    /// Whether hidden files (whose names begin with a dot) are left out: for a package outside a
    /// repository that states no `include`.
    hidden: bool,
}

/// The files of the package whose manifest lies in `root`, by their paths relative to it, with
/// their contents ([`package_paths`]).
///
/// # Errors
///
/// As [`package_paths`], or a file that cannot be read.
pub(super) fn package_files(root: &Path) -> anyhow::Result<BTreeMap<PathBuf, Vec<u8>>> {
    package_paths(root)?
        .into_iter()
        .map(|path| {
            let file = root.join(&path);
            let contents =
                std::fs::read(&file).with_context(|| format!("reading {}", file.display()))?;
            Ok((path, contents))
        })
        .collect()
}

/// The files of the package whose manifest lies in `root`, by their paths relative to it: the
/// files cargo packages of it (`cargo package --list`).
///
/// - The package's `Cargo.toml` and `Cargo.lock` are always its source.
/// - A directory beneath it that holds a manifest of its own is another package's, and a
///   directory [`evoserve::compute::UNSOURCED`] names (cargo's `target`, Python's
///   `__pycache__`, a repository's `.git`) holds no source.
/// - A package that states `package.include` is the files its patterns name.
/// - Every other package is each file but those `package.exclude` names and those its
///   repository ignores: the `.gitignore` of each of its directories, and, when it lies in a
///   repository (a directory above it holds `.git`) that does not ignore it, of each directory
///   from the repository's root down to it. A package outside a repository, or in a directory
///   its repository ignores, leaves out hidden files instead, as cargo does.
///
/// The ignore files decide alone: the base reads no repository's database, so a file a
/// repository tracks though its ignore files match it is no source either, and the rules a host
/// keeps for itself (`.git/info/exclude`, a user's global excludes) are not read, so a package's
/// source is the same on every host. A symbolic link is no file of the source.
///
/// # Errors
///
/// Fails when a directory, the manifest or an ignore file cannot be read, or a pattern is not a
/// valid glob.
pub(super) fn package_paths(root: &Path) -> anyhow::Result<BTreeSet<PathBuf>> {
    let manifest = root.join(MANIFEST);
    let text = std::fs::read_to_string(&manifest)
        .with_context(|| format!("reading {}", manifest.display()))?;
    let table: toml::Table =
        toml::from_str(&text).with_context(|| format!("parsing {}", manifest.display()))?;
    let package = table.get("package").and_then(toml::Value::as_table);
    let include = patterns(root, package, "include")?;
    let exclude = patterns(root, package, "exclude")?;

    // The repository's ignore files above the package, shallowest first: a package that states
    // `include` reads none, as cargo reads none for it.
    let above = match include {
        Some(_) => None,
        None => repository_rules(root)?,
    };
    let rules = Rules {
        root: root.to_path_buf(),
        ignore_files: include.is_none(),
        hidden: include.is_none() && above.is_none(),
        include,
        exclude,
    };
    let mut stack = above.unwrap_or_default();
    let mut files = BTreeSet::new();
    walk(&rules, root, &mut stack, &mut files)?;
    Ok(files)
}

/// Every file beneath `directory`, by its path relative to it, with its contents: a copy the base
/// wrote of a package's files (`package::write`), which holds the files read of the package and
/// nothing else, so each is read back whatever its name.
///
/// # Errors
///
/// Fails when a directory or a file cannot be read.
pub(super) fn copied_files(directory: &Path) -> anyhow::Result<BTreeMap<PathBuf, Vec<u8>>> {
    fn read(
        root: &Path,
        directory: &Path,
        files: &mut BTreeMap<PathBuf, Vec<u8>>,
    ) -> anyhow::Result<()> {
        let entries = std::fs::read_dir(directory)
            .with_context(|| format!("reading {}", directory.display()))?;
        for entry in entries {
            let entry = entry.with_context(|| format!("reading {}", directory.display()))?;
            let path = entry.path();
            let kind = entry
                .file_type()
                .with_context(|| format!("reading {}", path.display()))?;
            if kind.is_dir() {
                read(root, &path, files)?;
            } else if kind.is_file() {
                let contents =
                    std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
                let relative = path
                    .strip_prefix(root)
                    .with_context(|| format!("{} lies outside the copy", path.display()))?;
                files.insert(relative.to_owned(), contents);
            }
        }
        Ok(())
    }

    let mut files = BTreeMap::new();
    read(directory, directory, &mut files)?;
    Ok(files)
}

/// The patterns the package's manifest states in `field` (`include` or `exclude`), as gitignore
/// patterns relative to the package's directory, which is how cargo reads them; `None` when it
/// states none.
fn patterns(
    root: &Path,
    package: Option<&toml::Table>,
    field: &str,
) -> anyhow::Result<Option<Gitignore>> {
    let Some(stated) = package.and_then(|package| package.get(field)) else {
        return Ok(None);
    };
    let stated = stated
        .as_array()
        .with_context(|| format!("`package.{field}` is no array of patterns"))?;
    if stated.is_empty() {
        return Ok(None);
    }
    let mut builder = GitignoreBuilder::new(root);
    for pattern in stated {
        let pattern = pattern
            .as_str()
            .with_context(|| format!("a pattern of `package.{field}` is no string"))?;
        builder
            .add_line(None, pattern)
            .with_context(|| format!("`package.{field}` states `{pattern}`"))?;
    }
    let built = builder
        .build()
        .with_context(|| format!("reading `package.{field}`"))?;
    Ok(Some(built))
}

/// The ignore files of the repository `root` lies in, of each directory from the repository's
/// root down to `root`'s parent, shallowest first; `None` when `root` lies in no repository or in
/// a directory the repository ignores, which cargo packages as it packages a directory outside
/// any repository.
fn repository_rules(root: &Path) -> anyhow::Result<Option<Vec<Gitignore>>> {
    let Some(repository) = root
        .ancestors()
        .find(|directory| directory.join(REPOSITORY).exists())
    else {
        return Ok(None);
    };

    // The directories from the repository's root down to the package's, each matched against
    // the rules of the directories above it before its own rules are read.
    let mut rules = Vec::new();
    let mut directories: Vec<&Path> = root
        .ancestors()
        .take_while(|directory| *directory != repository)
        .collect();
    directories.reverse();
    if let Some(own) = ignore_file(repository)? {
        rules.push(own);
    }
    for directory in directories {
        if ignored(&rules, directory, true) {
            return Ok(None);
        }
        if directory != root
            && let Some(own) = ignore_file(directory)?
        {
            rules.push(own);
        }
    }
    Ok(Some(rules))
}

/// The rules of `directory`'s ignore file, `None` when it has none.
fn ignore_file(directory: &Path) -> anyhow::Result<Option<Gitignore>> {
    let file = directory.join(IGNORE_FILE);
    if !file.is_file() {
        return Ok(None);
    }
    let mut builder = GitignoreBuilder::new(directory);
    if let Some(error) = builder.add(&file) {
        return Err(error).with_context(|| format!("reading {}", file.display()));
    }
    let built = builder
        .build()
        .with_context(|| format!("reading {}", file.display()))?;
    Ok(Some(built))
}

/// Whether the deepest of `rules` that matches `path` ignores it, as git decides: a deeper ignore
/// file's pattern overrides a shallower one's, and a negated pattern (`!`) keeps what a shallower
/// one ignores.
fn ignored(rules: &[Gitignore], path: &Path, is_dir: bool) -> bool {
    for rule in rules.iter().rev() {
        match rule.matched(path, is_dir) {
            Match::None => continue,
            Match::Ignore(_) => return true,
            Match::Whitelist(_) => return false,
        }
    }
    false
}

/// Adds the paths of the source files beneath `directory` to `files`, with `stack` the ignore files of the
/// directories above it, shallowest first.
fn walk(
    rules: &Rules,
    directory: &Path,
    stack: &mut Vec<Gitignore>,
    files: &mut BTreeSet<PathBuf>,
) -> anyhow::Result<()> {
    let own = match rules.ignore_files {
        true => ignore_file(directory)?,
        false => None,
    };
    let pushed = own.is_some();
    stack.extend(own);

    let walked = walk_entries(rules, directory, stack, files);
    if pushed {
        stack.pop();
    }
    walked
}

/// The body of [`walk`]: each entry of `directory`, a file named or a directory walked.
fn walk_entries(
    rules: &Rules,
    directory: &Path,
    stack: &mut Vec<Gitignore>,
    files: &mut BTreeSet<PathBuf>,
) -> anyhow::Result<()> {
    let entries = std::fs::read_dir(directory)
        .with_context(|| format!("reading the package's {}", directory.display()))?;
    for entry in entries {
        let entry = entry.with_context(|| format!("reading {}", directory.display()))?;
        let path = entry.path();
        let kind = entry
            .file_type()
            .with_context(|| format!("reading {}", path.display()))?;
        let is_dir = kind.is_dir();
        if !is_dir && !kind.is_file() {
            continue;
        }
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let relative = path
            .strip_prefix(&rules.root)
            .with_context(|| format!("{} lies outside the package", path.display()))?;

        let manifest_or_lock =
            !is_dir && directory == rules.root && [MANIFEST, LOCKFILE].contains(&name.as_ref());
        if !manifest_or_lock && !source(rules, stack, &path, &name, is_dir) {
            continue;
        }
        if is_dir {
            walk(rules, &path, stack, files)?;
            continue;
        }
        files.insert(relative.to_owned());
    }
    Ok(())
}

/// Whether the entry `path` (named `name`) of a directory of the package may hold source, under
/// `stack`, the ignore files of the directories above it: a directory is walked, a file read.
fn source(rules: &Rules, stack: &[Gitignore], path: &Path, name: &str, is_dir: bool) -> bool {
    if rules.hidden && name.starts_with('.') {
        return false;
    }
    if is_dir && (evoserve::compute::UNSOURCED.contains(&name) || path.join(MANIFEST).exists()) {
        return false;
    }
    if ignored(stack, path, is_dir) {
        return false;
    }
    // `include` and `exclude` are exclusive, `include` winning. `include` names files: every
    // directory is walked, and only the files it names are read.
    match (&rules.include, &rules.exclude) {
        (Some(_), _) if is_dir => true,
        (Some(include), _) => include.matched_path_or_any_parents(path, false).is_ignore(),
        (None, Some(exclude)) => !exclude
            .matched_path_or_any_parents(path, is_dir)
            .is_ignore(),
        (None, None) => true,
    }
}
