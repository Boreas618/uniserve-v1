//! Each node's copy of the source a deployment's module is built from (`specs/design.md` §3.1,
//! §8.1).
//!
//! A deployment of several nodes serves one package, which the command names on the leader's
//! host. The leader keeps a copy of what the package's module is built from (the root package,
//! the path packages it depends on, their workspaces' manifests, the lockfile, and the toolchain
//! and cargo configuration of its directory: [`super::Package::read`]'s source) under its digest
//! ([`service::source_copy`]), and sends it to every other node before an engine there builds the
//! module: before each engine's launch on a node and before each generation's preparation
//! (`proto::process::CopySource`). Every process of a node builds the module of a digest from
//! that node's copy ([`service::module_source`]), so a node builds what the leader read whatever
//! its own copy of the package holds, an update that changes the module's code reaches every
//! node, and a rollback or a relaunch builds the source its launch names however the leader's
//! directory changed since.
//!
//! A copy is written whole or not at all: its files go to a directory of the writing process's
//! own beside it, renamed to the digest's name once complete. A copy is never changed once
//! written, as its digest names its content.

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

use anyhow::{Context as _, ensure};
use registry::Module;

use super::Package;

/// The module of `package`, as this node builds it: from this node's copy of its source when it
/// holds one, else from the package's directory ([`service::module_source`]), with cargo's
/// target directory in the user's cache, which keeps every crate's build.
///
/// # Errors
///
/// The cache directory is not stated, the crate does not build, or its module does not
/// compile.
pub(crate) fn module(package: &proto::config::Package) -> Result<Module, String> {
    let cache = service::cache_directory()
        .map_err(|error| format!("finding the user's cache directory: {error}"))?;
    let directory = service::module_source(&package.digest, Path::new(&package.directory))
        .map_err(|error| format!("finding the user's cache directory: {error}"))?;
    Module::build(&directory, &cache.join("packages")).map_err(|error| error.to_string())
}

/// Keeps the leader's copy of the source `package`'s module is built from, when the package
/// has a module and its deployment several nodes, which the leader sends the other nodes: the
/// source read again from its directory, which must still be of the package's digest.
///
/// # Errors
///
/// The package's directory changed since it was read, or the copy cannot be written.
pub fn keep(package: &Package) -> anyhow::Result<()> {
    let Some(module) = &package.config.package else {
        return Ok(());
    };
    if package.config.hosts.len() < 2 || held(&module.digest)? {
        return Ok(());
    }
    let (digest, files) = super::source(&package.source.directory).with_context(|| {
        format!(
            "reading the package in {}",
            package.source.directory.display()
        )
    })?;
    ensure!(
        digest == module.digest,
        "the package in {} changed since it was read: its source is of digest {digest}, and the \
         package read is of {}",
        package.source.directory.display(),
        module.digest
    );
    let files = files
        .into_iter()
        .map(|(path, contents)| (path.to_string_lossy().into_owned(), contents))
        .collect();
    write(&digest, &files)
}

/// Whether this node holds the copy of the source of digest `digest`.
///
/// # Errors
///
/// The cache directory is not stated.
pub(crate) fn held(digest: &str) -> anyhow::Result<bool> {
    Ok(service::source_copy(digest)
        .context("finding the user's cache directory")?
        .is_dir())
}

/// Writes this node's copy of the source of digest `digest`, whose `files` are named by their
/// absolute paths on the leader, unless the node holds it already.
///
/// # Errors
///
/// A digest that is not hexadecimal, a path that is not absolute or that leads outside the
/// copy, or a file that cannot be written.
pub(crate) fn write(digest: &str, files: &BTreeMap<String, Vec<u8>>) -> anyhow::Result<()> {
    ensure!(
        !digest.is_empty() && digest.bytes().all(|byte| byte.is_ascii_hexdigit()),
        "{digest:?} names no source: a source is named by its hexadecimal digest"
    );
    let copy = service::source_copy(digest).context("finding the user's cache directory")?;
    write_at(&copy, files)
}

/// Writes the copy `copy` of `files`, unless it exists.
fn write_at(copy: &Path, files: &BTreeMap<String, Vec<u8>>) -> anyhow::Result<()> {
    if copy.is_dir() {
        return Ok(());
    }
    let parent = copy.parent().context("the copy has no directory")?;
    std::fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    // The files go to a directory of this process's own, which becomes the copy once complete.
    let name = copy.file_name().context("the copy has no name")?;
    let writing = parent.join(format!(
        ".{}.{}",
        name.to_string_lossy(),
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&writing);
    let written = files.iter().try_for_each(|(path, contents)| {
        let file = writing.join(relative(path)?);
        if let Some(directory) = file.parent() {
            std::fs::create_dir_all(directory)
                .with_context(|| format!("creating {}", directory.display()))?;
        }
        std::fs::write(&file, contents).with_context(|| format!("writing {}", file.display()))
    });
    if let Err(error) = written {
        let _ = std::fs::remove_dir_all(&writing);
        return Err(error);
    }
    if let Err(error) = std::fs::rename(&writing, copy) {
        let _ = std::fs::remove_dir_all(&writing);
        // Another process of the node wrote the same copy first.
        ensure!(copy.is_dir(), "writing {}: {error}", copy.display());
    }
    Ok(())
}

/// The files of this node's copy of the source of digest `digest`, by their absolute paths on
/// the leader: what the leader sends another node.
///
/// # Errors
///
/// The node holds no such copy, or a file of it cannot be read.
pub(crate) fn read(digest: &str) -> anyhow::Result<BTreeMap<String, Vec<u8>>> {
    let copy = service::source_copy(digest).context("finding the user's cache directory")?;
    ensure!(
        copy.is_dir(),
        "this node holds no copy of the source of digest {digest}"
    );
    read_at(&copy)
}

/// The files of the copy `copy`, by their absolute paths on the leader: every file it holds,
/// whatever its directories are named (a leader's path may pass through a directory named
/// `target`, as a package's build products are, which the source leaves out of a package).
fn read_at(copy: &Path) -> anyhow::Result<BTreeMap<String, Vec<u8>>> {
    let mut files = BTreeMap::new();
    let mut directories = vec![copy.to_path_buf()];
    while let Some(directory) = directories.pop() {
        let entries = std::fs::read_dir(&directory)
            .with_context(|| format!("reading {}", directory.display()))?;
        for entry in entries {
            let entry = entry.with_context(|| format!("reading {}", directory.display()))?;
            let path = entry.path();
            let kind = entry
                .file_type()
                .with_context(|| format!("reading {}", path.display()))?;
            if kind.is_dir() {
                directories.push(path);
            } else if kind.is_file() {
                let contents =
                    std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
                let relative = path.strip_prefix(copy).unwrap_or(&path);
                let leader = Path::new("/").join(relative);
                files.insert(leader.to_string_lossy().into_owned(), contents);
            }
        }
    }
    Ok(files)
}

/// `path`, an absolute path, as a path inside a copy.
fn relative(path: &str) -> anyhow::Result<PathBuf> {
    let path = Path::new(path);
    ensure!(
        path.is_absolute(),
        "{} is no absolute path of the leader",
        path.display()
    );
    let mut relative = PathBuf::new();
    for component in path.components() {
        match component {
            Component::RootDir => {}
            Component::Normal(name) => relative.push(name),
            _ => anyhow::bail!("{} leads outside the copy", path.display()),
        }
    }
    Ok(relative)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A copy holds the leader's files at their places under it and gives them back by the same
    /// paths; a copy that exists is not written again, and a path that leads outside the copy
    /// is refused with nothing written.
    #[test]
    fn a_copy_holds_the_leaders_files_at_their_paths() {
        let cache = tempfile::tempdir().unwrap();
        let copy = cache.path().join("sources/0123abcd");
        let files = BTreeMap::from([
            (
                "/repo/deployment/Cargo.toml".to_owned(),
                b"[package]".to_vec(),
            ),
            // A leader's path may pass through a directory named `target`.
            (
                "/repo/target/packages/p/src/lib.rs".to_owned(),
                b"pub fn f() {}".to_vec(),
            ),
        ]);

        write_at(&copy, &files).unwrap();
        assert_eq!(
            std::fs::read(copy.join("repo/target/packages/p/src/lib.rs")).unwrap(),
            b"pub fn f() {}"
        );
        assert_eq!(read_at(&copy).unwrap(), files);
        let other = BTreeMap::from([("/repo/x".to_owned(), Vec::new())]);
        write_at(&copy, &other).unwrap();
        assert_eq!(read_at(&copy).unwrap(), files);

        let outside = cache.path().join("sources/4567");
        let refused = BTreeMap::from([("/repo/../x".to_owned(), Vec::new())]);
        assert!(write_at(&outside, &refused).is_err());
        assert!(!outside.exists());
    }
}
