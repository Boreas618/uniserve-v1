//! Each node's copy of the source a deployment's module is built from (the architecture documentation,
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
//! own beside it, renamed to the digest's name once complete. Two deployments with the same module
//! source at different directories share one digest (`super::source`), so writing a second copy of
//! the same digest adds any missing paths without overwriting existing files.
//!
//! A copy is sealed by the daemon that writes it ([`compile::seal`]): every file's digest, bound
//! to the copy's digest and tagged under the user's sealing key, and the copy made read-only.
//! A reader (an engine that builds from the copy, the leader sending it to another node) takes
//! it only once the seal verifies, holding it shared while a writer holds it exclusively, so a
//! copy no daemon wrote, or one changed since, is never built from. A copy that does not verify
//! when a daemon writes it again is replaced whole.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};

use anyhow::{Context as _, ensure};
use sha2::Digest as _;

use compile::seal::{self, Trust};

use super::Package;

/// Prefix of staging files written beside their destination when adding missing paths to an
/// existing copy; skipped by [`read_at`].
const STAGING_PREFIX: &str = ".evoserve-tmp-";

/// Keeps the leader's copy of the source `package`'s module is built from, using `files` already
/// collected by [`super::Package::read_and_keep`] so the package tree and `cargo metadata` are
/// never resolved twice for one submission.
///
/// # Errors
///
/// Fails when the copy cannot be written.
pub(super) fn keep_source(
    package: &Package,
    files: BTreeMap<PathBuf, super::Content>,
) -> anyhow::Result<()> {
    let Some(module) = &package.config.package else {
        return Ok(());
    };
    if held(&module.digest, &package.source.directory)? {
        return Ok(());
    }
    write(&module.digest, &super::contents(files)?)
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
    if held(&module.digest, &package.source.directory)? {
        return Ok(());
    }
    let super::Read { digest, files, .. } =
        super::source(&package.source.directory).with_context(|| {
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
    keep_source(package, files)
}

/// The request that has node `host` hold the copy of the source `package`'s module is built
/// from (none for a deployment of no module) and every kernel source of `package` and
/// `builtins`, the packages an epoch's engines build their modules from: the copy by `package`'s
/// digest, each kernel source by its own, both with no bytes, which the leader fills from its
/// own ([`fill`]).
pub(crate) fn request(
    host: &str,
    package: Option<&proto::config::Package>,
    builtins: &proto::config::Package,
) -> proto::process::CopySource {
    let kernels = package
        .into_iter()
        .chain([builtins])
        .flat_map(|package| package.kernels.values())
        .flat_map(|files| files.values())
        .map(|digest| (digest.clone(), Vec::new()))
        .collect();
    proto::process::CopySource {
        host: host.to_owned(),
        digest: package
            .map(|package| package.digest.clone())
            .unwrap_or_default(),
        files: std::collections::HashMap::new(),
        kernels,
    }
}

/// `copy`, a request the leader carries to another node, with the bytes the leader keeps: the
/// files of its copy of the source, and each kernel source the request names.
///
/// # Errors
///
/// The leader holds no copy of the source, or no kernel source of a digest the request names.
pub(crate) fn fill(copy: &mut proto::process::CopySource) -> anyhow::Result<()> {
    if !copy.digest.is_empty() {
        copy.files = read(&copy.digest)?.into_iter().collect();
    }
    for (digest, bytes) in &mut copy.kernels {
        let kept = service::kernel_source(digest).context("naming a kernel source")?;
        *bytes = std::fs::read(&kept).with_context(|| format!("reading {}", kept.display()))?;
    }
    Ok(())
}

/// Keeps what `copy`, a request the leader filled ([`fill`]), carries to this node: the copy of
/// the source, and every kernel source by its digest.
///
/// # Errors
///
/// A copy or a kernel source that cannot be written, or bytes of another digest than they are
/// named by.
pub(crate) fn keep_copy(copy: &proto::process::CopySource) -> anyhow::Result<()> {
    if !copy.files.is_empty() {
        let files = copy.files.clone().into_iter().collect();
        write(&copy.digest, &files)?;
    }
    for (digest, bytes) in &copy.kernels {
        // The leader's own node, which the request reaches with no bytes, holds every kernel
        // source it read.
        let kept = service::kernel_source(digest).context("naming a kernel source")?;
        if kept.is_file() {
            continue;
        }
        let read = super::hex(&sha2::Sha256::digest(bytes));
        ensure!(
            read == *digest,
            "a kernel source named {digest} holds bytes of digest {read}"
        );
        super::keep_kernel(digest, bytes)?;
    }
    Ok(())
}

/// The copies this process verified, each by its digest and the directory placed in it: a copy
/// is never removed, and once sealed never changes but by a writer that seals it again, so a
/// copy verified once is not read again to decide whether to write it. Every engine verifies a
/// copy again before it builds from it.
static VERIFIED: std::sync::OnceLock<std::sync::Mutex<HashSet<(String, PathBuf)>>> =
    std::sync::OnceLock::new();

/// Whether this node holds the copy of the source of digest `digest` placed at `directory`.
///
/// # Errors
///
/// The cache directory is not stated, or `directory` is not an absolute path.
pub(crate) fn held(digest: &str, directory: &Path) -> anyhow::Result<bool> {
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
pub(crate) fn write(digest: &str, files: &BTreeMap<String, Vec<u8>>) -> anyhow::Result<()> {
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
pub(crate) fn read(digest: &str) -> anyhow::Result<BTreeMap<String, Vec<u8>>> {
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
