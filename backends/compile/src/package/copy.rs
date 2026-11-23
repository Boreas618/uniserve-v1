//! This host's copy of the source a module is built from, kept under the source's digest
//! (`service::source_copy`).
//!
//! The process that reads a package ([`super::source`]) keeps a copy of what its module is built
//! from (the root package, the path packages it depends on, their workspaces' manifests, the
//! lockfile, and the toolchain and cargo configuration of its directory), every file at its
//! absolute path on the host that read it, so the root package and the path packages it names by
//! relative paths keep their places to one another. Every process of the host that builds the
//! module of that digest builds it from the copy (`service::module_source`), so it builds what was
//! read whatever the package's directory holds since; the daemon of a deployment of several nodes
//! sends its copy to every other node.
//!
//! A copy is written whole or not at all: its files go to a directory of the writing process's
//! own beside it, renamed to the digest's name once complete. Two packages with the same module
//! source at different directories share one digest ([`super::source`]), so writing a second copy
//! of the same digest adds any missing paths without overwriting existing files.
//!
//! A copy is sealed by the process that writes it ([`crate::seal`]): every file's digest, bound to
//! the copy's digest and tagged under the user's sealing key, and the copy made read-only. A
//! reader (an engine that builds from the copy, the daemon sending it to another node) takes it
//! only once the seal verifies, holding it shared while a writer holds it exclusively, so a copy
//! no base process wrote, or one changed since, is never built from. A copy that does not verify
//! when it is written again is replaced whole.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};

use anyhow::{Context as _, ensure};

use crate::seal::{self, Trust};

/// Prefix of staging files written beside their destination when adding missing paths to an
/// existing copy; skipped by [`read_at`].
const STAGING_PREFIX: &str = ".evoserve-tmp-";

/// The copies this process verified, each by its digest and the directory placed in it: a copy
/// is never removed, and once sealed never changes but by a writer that seals it again, so a
/// copy verified once is not read again to decide whether to write it. Every engine verifies a
/// copy again before it builds from it.
static VERIFIED: std::sync::OnceLock<std::sync::Mutex<HashSet<(String, PathBuf)>>> =
    std::sync::OnceLock::new();

/// Whether this host holds the copy of the source of digest `digest` placed at `directory`.
///
/// # Errors
///
/// The cache directory is not stated, or `directory` is not an absolute path.
pub fn held(digest: &str, directory: &Path) -> anyhow::Result<bool> {
    let key = (digest.to_owned(), directory.to_owned());
    let verified = VERIFIED.get_or_init(Default::default);
    if service::lock(verified).contains(&key) {
        return Ok(true);
    }
    let copy = service::source_copy(digest).context("finding the user's cache directory")?;
    let placed = copy.join(relative(&directory.to_string_lossy())?);
    let _held =
        seal::hold_tree(&copy, false).with_context(|| format!("holding {}", copy.display()))?;
    let holds = placed.join(super::MANIFEST).is_file()
        && seal::verify_tree(&copy, &seal::source_copy(digest), Trust::Host).is_ok();
    if holds {
        service::lock(verified).insert(key);
    }
    Ok(holds)
}

/// Writes this node's copy of the source of digest `digest`, whose `files` are named by their
/// absolute paths on the leader, adding any missing paths when the digest's copy already exists.
///
/// # Errors
///
/// A digest that is not hexadecimal, a path that is not absolute or that leads outside the
/// copy, or a file that cannot be written.
pub fn write(digest: &str, files: &BTreeMap<String, Vec<u8>>) -> anyhow::Result<()> {
    ensure!(
        !digest.is_empty() && digest.bytes().all(|byte| byte.is_ascii_hexdigit()),
        "{digest:?} names no source: a source is named by its hexadecimal digest"
    );
    let copy = service::source_copy(digest).context("finding the user's cache directory")?;
    write_at(&copy, &seal::source_copy(digest), files)
}

/// A name of this write among every write of the host's processes: the process's identifier and
/// the write's number in the process, so two threads writing one copy at once stage apart.
fn writer() -> String {
    static WRITES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let write = WRITES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!("{}.{write}", std::process::id())
}

/// Writes the copy `copy` of `files`, sealed as `context`: created atomically if absent, and
/// with any missing files added without overwriting existing ones if `copy` already exists and
/// verifies; a copy that does not verify is replaced by one of `files` alone.
fn write_at(copy: &Path, context: &str, files: &BTreeMap<String, Vec<u8>>) -> anyhow::Result<()> {
    let entries: Vec<(PathBuf, &[u8])> = files
        .iter()
        .map(|(path, contents)| Ok((relative(path)?, contents.as_slice())))
        .collect::<anyhow::Result<_>>()?;
    ensure!(
        entries
            .iter()
            .all(|(rel, _)| rel.as_os_str() != seal::MANIFEST),
        "a source names the file {}, which is its copy's seal",
        seal::MANIFEST
    );

    let _held =
        seal::hold_tree(copy, true).with_context(|| format!("holding {}", copy.display()))?;
    if copy.is_dir() && seal::verify_tree(copy, context, Trust::Host).is_err() {
        seal::remove_tree(copy).with_context(|| format!("removing {}", copy.display()))?;
    }

    if !copy.is_dir() {
        let parent = copy.parent().context("the copy has no directory")?;
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating {}", parent.display()))?;
        // The files go to a directory of this process's own, which becomes the copy once complete.
        let name = copy.file_name().context("the copy has no name")?;
        let writing = parent.join(format!(".{}.{}", name.to_string_lossy(), writer()));
        let _ = std::fs::remove_dir_all(&writing);
        // Every directory first, then the files on a few threads: each write is a round trip on
        // a network file system, which the threads overlap.
        let directories: BTreeSet<PathBuf> = entries
            .iter()
            .filter_map(|(rel, _)| writing.join(rel).parent().map(Path::to_path_buf))
            .collect();
        let written = directories
            .iter()
            .try_for_each(|directory| {
                std::fs::create_dir_all(directory)
                    .with_context(|| format!("creating {}", directory.display()))
            })
            .and_then(|()| {
                service::fork_join(&entries, |(rel, contents)| {
                    let file = writing.join(rel);
                    std::fs::write(&file, contents)
                        .with_context(|| format!("writing {}", file.display()))
                })
                .into_iter()
                .collect::<anyhow::Result<()>>()
            });
        let sealed = written.and_then(|()| {
            seal::seal_tree(&writing, context)
                .with_context(|| format!("sealing {}", writing.display()))
        });
        if let Err(error) = sealed {
            let _ = seal::remove_tree(&writing);
            return Err(error);
        }
        return std::fs::rename(&writing, copy).map_err(|error| {
            let _ = seal::remove_tree(&writing);
            anyhow::anyhow!("writing {}: {error}", copy.display())
        });
    }

    // Add missing files without overwriting existing content under this digest, then seal the
    // copy again.
    let missing: Vec<&(PathBuf, &[u8])> = entries
        .iter()
        .filter(|(rel, _)| !copy.join(rel).is_file())
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    seal::unseal(copy).with_context(|| format!("unsealing {}", copy.display()))?;
    let writer = writer();
    for (index, (rel, contents)) in missing.into_iter().enumerate() {
        let file = copy.join(rel);
        let parent = file.parent().context("the copied file has no directory")?;
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating {}", parent.display()))?;
        let staged = parent.join(format!("{STAGING_PREFIX}{writer}-{index}"));
        std::fs::write(&staged, contents)
            .with_context(|| format!("writing {}", staged.display()))?;
        let linked = std::fs::hard_link(&staged, &file);
        let _ = std::fs::remove_file(&staged);
        match linked {
            Ok(()) => {}
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error).with_context(|| format!("writing {}", file.display())),
        }
    }
    seal::seal_tree(copy, context).with_context(|| format!("sealing {}", copy.display()))
}

/// The files of this node's copy of the source of digest `digest`, by their absolute paths on
/// the leader: what the leader sends another node.
///
/// # Errors
///
/// The node holds no such copy, or a file of it cannot be read.
pub fn read(digest: &str) -> anyhow::Result<BTreeMap<String, Vec<u8>>> {
    let copy = service::source_copy(digest).context("finding the user's cache directory")?;
    ensure!(
        copy.is_dir(),
        "this node holds no copy of the source of digest {digest}"
    );
    let _held =
        seal::hold_tree(&copy, false).with_context(|| format!("holding {}", copy.display()))?;
    seal::verify_tree(&copy, &seal::source_copy(digest), Trust::Host)
        .with_context(|| format!("this node's copy of the source of digest {digest}"))?;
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
                if entry
                    .file_name()
                    .to_str()
                    .is_some_and(|name| name.starts_with(STAGING_PREFIX))
                    || path == copy.join(seal::MANIFEST)
                {
                    continue;
                }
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
    /// paths; existing files are not overwritten, a second directory with the same digest adds its
    /// missing files to the copy, and a path that leads outside the copy is refused with nothing
    /// written.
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

        write_at(&copy, "a source", &files).unwrap();
        assert_eq!(
            std::fs::read(copy.join("repo/target/packages/p/src/lib.rs")).unwrap(),
            b"pub fn f() {}"
        );
        assert_eq!(read_at(&copy).unwrap(), files);

        // Existing paths are kept intact while a second deployment directory sharing the digest
        // has its missing files added.
        let second = BTreeMap::from([
            (
                "/repo/deployment/Cargo.toml".to_owned(),
                b"overwritten".to_vec(),
            ),
            (
                "/other/deployment/Cargo.toml".to_owned(),
                b"[package]".to_vec(),
            ),
        ]);
        write_at(&copy, "a source", &second).unwrap();
        let mut expected = files;
        expected.insert(
            "/other/deployment/Cargo.toml".to_owned(),
            b"[package]".to_vec(),
        );
        assert_eq!(read_at(&copy).unwrap(), expected);

        let outside = cache.path().join("sources/4567");
        let refused = BTreeMap::from([("/repo/../x".to_owned(), Vec::new())]);
        assert!(write_at(&outside, "a source", &refused).is_err());
        assert!(!outside.exists());
    }

    /// A copy is sealed as the source it is of: it verifies as that source only, and a copy
    /// changed after it was written is replaced whole when the daemon writes it again.
    #[test]
    fn a_copy_is_sealed_and_a_changed_one_replaced() {
        let cache = tempfile::tempdir().unwrap();
        let copy = cache.path().join("sources/89ef");
        let files = BTreeMap::from([(
            "/repo/deployment/Cargo.toml".to_owned(),
            b"[package]".to_vec(),
        )]);
        write_at(&copy, "a source", &files).unwrap();
        seal::verify_tree(&copy, "a source", Trust::Host).unwrap();
        assert!(seal::verify_tree(&copy, "another source", Trust::Host).is_err());

        // A file placed in the copy by anything but the daemon's write.
        let planted = copy.join("repo/deployment/build.rs");
        std::fs::set_permissions(
            copy.join("repo/deployment"),
            std::os::unix::fs::PermissionsExt::from_mode(0o755),
        )
        .unwrap();
        std::fs::write(&planted, b"fn main() {}").unwrap();
        assert!(seal::verify_tree(&copy, "a source", Trust::Host).is_err());

        write_at(&copy, "a source", &files).unwrap();
        assert!(!planted.exists());
        assert_eq!(read_at(&copy).unwrap(), files);
        seal::verify_tree(&copy, "a source", Trust::Host).unwrap();
    }
}
