//! This host's copy of the source a module is built from, kept under the source's digest
//! (`service::source_copies`).
//!
//! The process that reads a package ([`super::source`]) keeps a copy of what its module is built
//! from (the root package, the path packages it depends on, their workspaces' manifests, the
//! lockfile, and the toolchain and cargo configuration of its directory), every file named by its
//! absolute path on the host that read it, so the root package and the path packages it names by
//! relative paths keep their places to one another. Every process of the host that builds the
//! module of that digest builds it from the copy, so it builds what was read whatever the
//! package's directory holds since; the daemon of a deployment of several nodes sends its copy to
//! every other node.
//!
//! The copy is kept as Git keeps a commit's files: an object store and a tree. Every file's bytes
//! are an object named by their SHA-256 (`sources/objects/<digest>`), written once, read-only,
//! and never changed; a copy is its tree, the map from each file's path to its object's digest
//! (`sources/<digest of the source>`). Two sources that share a file share its object, so an edit
//! of one file of a package writes that file's object and a tree, and nothing else; and a reader
//! that holds the files of an earlier tree (an engine's staging of its build,
//! `engine::modules`) reads the objects of the paths whose digests changed alone.
//!
//! A tree is sealed by the process that writes it ([`crate::seal::write_file`]): its bytes, bound
//! to the source's digest and tagged under the user's sealing key, so a tree no base process
//! wrote, or one changed since, is never read. An object is checked against its name whenever it
//! is read ([`object`]), so an object changed since it was written is refused: a tree's seal
//! covers each file's digest, and the digest covers its bytes. A reader holds a tree shared while
//! a writer holds it exclusively ([`seal::hold_tree`]). Two packages with the same module source
//! at different directories share one digest ([`super::source`]), so writing a tree of a digest
//! the host holds adds the paths it lacks without changing the ones it has.

use std::collections::{BTreeMap, HashSet};
use std::io::{ErrorKind, Write as _};
use std::os::unix::fs::OpenOptionsExt as _;
use std::path::{Component, Path, PathBuf};

use anyhow::{Context as _, ensure};
use sha2::Digest as _;

use crate::key::hex;
use crate::seal;

/// The directory of the sources' directory that holds every object.
const OBJECTS: &str = "objects";

/// The trees this process verified, each by its digest and the directory placed in it: a tree is
/// never removed, and once sealed changes only by a writer that adds paths to it, so a tree
/// verified once is not read again to decide whether to write it. Every engine reads a tree
/// again, verified, before it builds from it.
static VERIFIED: std::sync::OnceLock<std::sync::Mutex<HashSet<(String, PathBuf)>>> =
    std::sync::OnceLock::new();

/// A copy of a source: each file's absolute path on the host that read it, to the SHA-256 of its
/// bytes, the name of its object.
pub type Tree = BTreeMap<String, [u8; 32]>;

/// Where this host keeps its copies: the sealed tree of each digest, and the objects.
struct Store {
    /// The sources' directory, which holds each tree under its digest and the objects' directory.
    sources: PathBuf,
}

impl Store {
    /// This host's store, in the user's cache directory.
    fn host() -> anyhow::Result<Self> {
        let sources = service::source_copies().context("finding the user's cache directory")?;
        Ok(Self { sources })
    }

    fn tree_path(&self, digest: &str) -> PathBuf {
        self.sources.join(digest)
    }

    fn object_path(&self, digest: &[u8; 32]) -> PathBuf {
        self.sources.join(OBJECTS).join(hex(digest))
    }

    /// The tree of the source of digest `digest`, verified; `None` when the host holds none, or
    /// one that does not verify. The caller holds the tree ([`seal::hold_tree`]).
    fn tree(&self, digest: &str) -> anyhow::Result<Option<Tree>> {
        let path = self.tree_path(digest);
        // A copy of an earlier form of the store, a sealed directory, is no tree: a writer
        // replaces it.
        if path.is_dir() {
            return Ok(None);
        }
        let bytes = match seal::read_file(&path, &seal::source_copy(digest)) {
            Ok(bytes) => bytes,
            Err(seal::Refused::Io { source, .. }) if source.kind() != ErrorKind::NotFound => {
                return Err(source).with_context(|| format!("reading {}", path.display()));
            }
            Err(_) => return Ok(None),
        };
        let named: BTreeMap<String, String> = serde_json::from_slice(&bytes)
            .with_context(|| format!("{} is no tree", path.display()))?;
        named
            .into_iter()
            .map(|(file, digest)| Ok((file, parse(&digest)?)))
            .collect::<anyhow::Result<Tree>>()
            .map(Some)
    }

    /// The bytes of the object of digest `digest`, checked against its name.
    fn object(&self, digest: &[u8; 32]) -> anyhow::Result<Vec<u8>> {
        let path = self.object_path(digest);
        let bytes = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
        ensure!(
            sha256(&bytes) == *digest,
            "{} does not hold the bytes it is named by",
            path.display()
        );
        Ok(bytes)
    }

    /// Keeps `bytes` as the object of digest `digest` unless the store holds it: written whole
    /// and read-only into a file of this write's own beside its place, then renamed into place,
    /// so a reader never finds part of an object.
    fn keep_object(&self, digest: &[u8; 32], bytes: &[u8]) -> anyhow::Result<()> {
        let path = self.object_path(digest);
        if path.is_file() {
            return Ok(());
        }
        let directory = self.sources.join(OBJECTS);
        std::fs::create_dir_all(&directory)
            .with_context(|| format!("creating {}", directory.display()))?;
        let staged = directory.join(format!(".{}.{}", hex(digest), writer()));
        let written = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o444)
            .open(&staged)
            .and_then(|mut file| file.write_all(bytes))
            .and_then(|()| std::fs::rename(&staged, &path));
        if let Err(error) = written {
            let _ = std::fs::remove_file(&staged);
            return Err(error).with_context(|| format!("writing {}", path.display()));
        }
        Ok(())
    }

    /// Whether the store holds the tree of digest `digest` with the root package `directory`
    /// placed in it, and every object it names.
    fn held(&self, digest: &str, directory: &Path) -> anyhow::Result<bool> {
        let manifest = format!(
            "{}/{}",
            directory.to_string_lossy().trim_end_matches('/'),
            super::MANIFEST
        );
        relative(&manifest)?;
        let _held = seal::hold_tree(&self.tree_path(digest), false)
            .with_context(|| format!("holding the tree of {digest}"))?;
        let Some(tree) = self.tree(digest)? else {
            return Ok(false);
        };
        let objects: Vec<&[u8; 32]> = tree.values().collect();
        Ok(tree.contains_key(&manifest)
            && service::fork_join(&objects, |digest| self.object_path(digest).is_file())
                .into_iter()
                .all(|present| present))
    }

    /// Writes the tree of digest `digest` of `files`, another host's copy of the source of the
    /// root package `directory`, named by their absolute paths on that host, keeping the object
    /// of each ([`Self::put`]), once the files are of that digest ([`super::digest_of`]): a copy
    /// with a byte changed on its way, or one of another source, is refused with nothing
    /// written. The one pass over the bytes that checks them names their objects too, and the
    /// tree's seal is what every later reader trusts.
    fn write(
        &self,
        digest: &str,
        directory: &Path,
        files: &BTreeMap<String, Vec<u8>>,
    ) -> anyhow::Result<()> {
        for path in files.keys() {
            relative(path)?;
        }
        let (read, objects) = super::digest_of(directory, files)?;
        ensure!(
            read == digest,
            "the copy of the source of digest {digest} holds the files of a source of digest \
             {read}: it is refused"
        );
        // Every object first, on several threads, each a round trip of a network file system:
        // a tree names only objects the store holds.
        let entries: Vec<(String, [u8; 32])> = objects.into_iter().collect();
        service::fork_join(&entries, |(path, object)| {
            self.keep_object(object, &files[path])
        })
        .into_iter()
        .collect::<anyhow::Result<()>>()?;
        self.put(digest, entries)
    }

    /// Writes the tree of digest `digest` of `files`, a source read on this host
    /// ([`super::source`]), named by their absolute paths: each file's object is the one its
    /// read named by its digest, and a file is read (and checked against that digest) only when
    /// the store lacks its object, so a source of which one file changed reads and writes that
    /// file alone. A workspace's manifest, whose copy states its workspace otherwise
    /// ([`super::Content::Workspace`]), is read and kept as the copy states it.
    fn keep(&self, digest: &str, files: BTreeMap<PathBuf, super::Content>) -> anyhow::Result<()> {
        let entries: Vec<(String, std::sync::Mutex<Option<super::Content>>)> = files
            .into_iter()
            .map(|(path, content)| {
                (
                    path.to_string_lossy().into_owned(),
                    std::sync::Mutex::new(Some(content)),
                )
            })
            .collect();
        let objects = service::fork_join(&entries, |(path, content)| {
            relative(path)?;
            let content = service::lock(content)
                .take()
                .context("a file of the source is kept once")?;
            let object = match &content {
                super::Content::File { digest, .. } => *digest,
                super::Content::Workspace { .. } => {
                    let bytes = content.bytes()?;
                    let object = sha256(&bytes);
                    self.keep_object(&object, &bytes)?;
                    return Ok((path.clone(), object));
                }
            };
            if !self.object_path(&object).is_file() {
                self.keep_object(&object, &content.bytes()?)?;
            }
            Ok((path.clone(), object))
        })
        .into_iter()
        .collect::<anyhow::Result<Vec<(String, [u8; 32])>>>()?;
        self.put(digest, objects)
    }

    /// Writes the tree of digest `digest` naming `objects`, each file's object by the file's
    /// absolute path: a tree of the digest the store holds keeps its paths and gains the ones
    /// `objects` adds; one that does not verify is replaced. Every object is in the store.
    fn put(&self, digest: &str, objects: Vec<(String, [u8; 32])>) -> anyhow::Result<()> {
        ensure!(
            !digest.is_empty() && digest.bytes().all(|byte| byte.is_ascii_hexdigit()),
            "{digest:?} names no source: a source is named by its hexadecimal digest"
        );
        let path = self.tree_path(digest);
        let _held = seal::hold_tree(&path, true)
            .with_context(|| format!("holding the tree of {digest}"))?;
        // A copy of an earlier form of the store, a sealed directory, gives way to the tree.
        if path.is_dir() {
            seal::remove_tree(&path).with_context(|| format!("removing {}", path.display()))?;
        }
        let held = self.tree(digest)?;
        let mut tree = held.clone().unwrap_or_default();
        for (file, object) in objects {
            tree.entry(file).or_insert(object);
        }
        if held.as_ref() == Some(&tree) {
            return Ok(());
        }
        let named: BTreeMap<&String, String> = tree
            .iter()
            .map(|(file, digest)| (file, hex(digest)))
            .collect();
        let bytes = serde_json::to_vec(&named).context("writing the tree")?;
        seal::write_file(&path, &bytes, &seal::source_copy(digest))
            .with_context(|| format!("writing {}", path.display()))
    }

    /// The files of the copy of the source of digest `digest` placed at the root package
    /// `directory` ([`placement`]), by their absolute paths on the host that read them, each
    /// object checked against its name, and the whole checked to be of `digest`
    /// ([`super::digest_of`]), as the node it is sent to checks it.
    fn read(&self, digest: &str, directory: &Path) -> anyhow::Result<BTreeMap<String, Vec<u8>>> {
        let tree = {
            let _held = seal::hold_tree(&self.tree_path(digest), false)
                .with_context(|| format!("holding the tree of {digest}"))?;
            self.tree(digest)?.with_context(|| {
                format!("this node holds no copy of the source of digest {digest}")
            })?
        };
        let placed = placement(&tree, directory).with_context(|| {
            format!(
                "this node holds no copy of the source of digest {digest} placed at {}",
                directory.display()
            )
        })?;

        let files: Vec<(&String, &[u8; 32])> = placed.into_iter().collect();
        let files = service::fork_join(&files, |(file, digest)| {
            Ok(((*file).clone(), self.object(digest)?))
        })
        .into_iter()
        .collect::<anyhow::Result<BTreeMap<String, Vec<u8>>>>()?;
        let (read, _) = super::digest_of(directory, &files)?;
        ensure!(
            read == digest,
            "the copy of the source of digest {digest} placed at {} holds the files of a source \
             of digest {read}",
            directory.display()
        );
        Ok(files)
    }
}

/// The files of `tree` that make up its source placed at the root package `directory`.
///
/// A tree holds every placement of its source this host kept ([`Store::put`]): each placement's
/// covered root ([`super::cover_root`], either the root package's workspace root or `directory`
/// itself) under its own directory, and any external files outside it, which every placement of
/// one digest shares. Another placement's covered root is a directory non-overlapping with `root`
/// that holds every relative file `root` holds, each of the same bytes but manifests (whose
/// options the digest does not cover): its files are left out, and every other file is the
/// placement's. `None` when `directory` holds no manifest in the tree, which then holds no
/// placement there.
fn placement<'tree>(
    tree: &'tree Tree,
    directory: &Path,
) -> Option<BTreeMap<&'tree String, &'tree [u8; 32]>> {
    let manifest = format!(
        "{}/{}",
        directory.to_string_lossy().trim_end_matches('/'),
        super::MANIFEST
    );
    if !tree.contains_key(&manifest) {
        return None;
    }
    let root = super::cover_root(directory, |path| {
        tree.contains_key(path.to_string_lossy().as_ref())
    });
    let own: BTreeMap<&Path, &[u8; 32]> = tree
        .iter()
        .filter_map(|(file, object)| Some((Path::new(file).strip_prefix(root).ok()?, object)))
        .collect();

    // Each other placement's covered root lies in the directory of a manifest of the tree.
    let others: Vec<&Path> = tree
        .keys()
        .map(Path::new)
        .filter(|file| file.file_name() == Some(super::MANIFEST.as_ref()))
        .filter_map(Path::parent)
        .filter(|other| !other.starts_with(root) && !root.starts_with(other))
        .filter(|other| {
            own.iter().all(|(name, object)| {
                let file = other.join(name);
                let held = file.to_str().and_then(|file| tree.get(file));
                let is_manifest = name.file_name() == Some(super::MANIFEST.as_ref());
                held.is_some_and(|held| is_manifest || held == *object)
            })
        })
        .collect();

    Some(
        tree.iter()
            .filter(|(file, _)| {
                let file = Path::new(file.as_str());
                file.starts_with(root) || !others.iter().any(|other| file.starts_with(other))
            })
            .collect(),
    )
}

/// Whether this host holds the copy of the source of digest `digest` placed at `directory`, with
/// every object it names.
///
/// # Errors
///
/// The cache directory is not stated, `directory` is not an absolute path, or the tree cannot be
/// read.
pub fn held(digest: &str, directory: &Path) -> anyhow::Result<bool> {
    let key = (digest.to_owned(), directory.to_owned());
    let verified = VERIFIED.get_or_init(Default::default);
    if service::lock(verified).contains(&key) {
        return Ok(true);
    }
    let holds = Store::host()?.held(digest, directory)?;
    if holds {
        service::lock(verified).insert(key);
    }
    Ok(holds)
}

/// Writes this host's copy of the source of digest `digest` of the root package `directory`,
/// whose `files` another host read, named by their absolute paths there, once they are of that
/// digest; adds any missing paths when the host holds a copy of the digest already
/// ([`Store::write`]).
///
/// # Errors
///
/// Files of another digest, a digest that is not hexadecimal, a path that is not absolute or
/// that leads outside the copy, or a file that cannot be written.
pub fn write(
    digest: &str,
    directory: &Path,
    files: &BTreeMap<String, Vec<u8>>,
) -> anyhow::Result<()> {
    Store::host()?.write(digest, directory, files)
}

/// Keeps this host's copy of `files`, the source of digest `digest` this host read
/// ([`super::source`]), reading only the files whose objects the host lacks
/// ([`Store::keep`]).
///
/// # Errors
///
/// A digest that is not hexadecimal, a file that cannot be read or no longer holds the bytes its
/// digest names, or an object or the tree that cannot be written.
pub fn keep(digest: &str, files: BTreeMap<PathBuf, super::Content>) -> anyhow::Result<()> {
    Store::host()?.keep(digest, files)
}

/// The files of this host's copy of the source of digest `digest` placed at the root package
/// `directory`, by their absolute paths on the host that read them: what the leader sends another
/// node, which keeps it as the copy of that digest ([`write`]). The files of other placements of
/// the same source the host kept are left out, so the files are of `digest` placed at
/// `directory`.
///
/// # Errors
///
/// The host holds no such copy, a file of it cannot be read or is not the one written, or the
/// files are not of `digest`.
pub fn read(digest: &str, directory: &Path) -> anyhow::Result<BTreeMap<String, Vec<u8>>> {
    Store::host()?.read(digest, directory)
}

/// The tree of this host's copy of the source of digest `digest`, verified, held shared while it
/// is read; `None` when the host holds none.
///
/// # Errors
///
/// The cache directory is not stated, or the tree cannot be read.
pub fn tree(digest: &str) -> anyhow::Result<Option<Tree>> {
    let store = Store::host()?;
    let _held = seal::hold_tree(&store.tree_path(digest), false)
        .with_context(|| format!("holding the tree of {digest}"))?;
    store.tree(digest)
}

/// The bytes of this host's object of digest `digest`: a file of a copy, checked against its
/// name.
///
/// # Errors
///
/// The object cannot be read, or holds other bytes than its name states.
pub fn object(digest: &[u8; 32]) -> anyhow::Result<Vec<u8>> {
    Store::host()?.object(digest)
}

/// The SHA-256 of `bytes`.
fn sha256(bytes: &[u8]) -> [u8; 32] {
    sha2::Sha256::digest(bytes).into()
}

/// The digest 64 lowercase hexadecimal digits state.
fn parse(text: &str) -> anyhow::Result<[u8; 32]> {
    ensure!(text.len() == 64, "{text:?} is no digest");
    let mut digest = [0_u8; 32];
    for (byte, pair) in digest.iter_mut().zip(text.as_bytes().chunks(2)) {
        let pair = std::str::from_utf8(pair).context("a digest is hexadecimal")?;
        *byte = u8::from_str_radix(pair, 16).context("a digest is hexadecimal")?;
    }
    Ok(digest)
}

/// A name of this write among every write of the host's processes: the process's identifier and
/// the write's number in the process, so two threads writing one object at once stage apart.
fn writer() -> String {
    static WRITES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let write = WRITES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!("{}.{write}", std::process::id())
}

/// `path`, an absolute path, as a path relative to the root: where a copy places the file.
///
/// # Errors
///
/// The path is not absolute, or leads outside the copy.
pub fn relative(path: &str) -> anyhow::Result<PathBuf> {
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

    /// `files` of the root package `directory`, by their paths there.
    fn placed(directory: &str, files: &[(&str, &[u8])]) -> BTreeMap<String, Vec<u8>> {
        files
            .iter()
            .map(|(path, bytes)| (format!("{directory}/{path}"), bytes.to_vec()))
            .collect()
    }

    /// The digest of `files`, a copy of the root package `directory` ([`super::super::digest_of`]).
    fn digest(directory: &str, files: &BTreeMap<String, Vec<u8>>) -> String {
        super::super::digest_of(Path::new(directory), files)
            .unwrap()
            .0
    }

    const SOURCE: &[(&str, &[u8])] = &[
        ("Cargo.toml", b"[package]\nname = \"d\"\n"),
        ("src/lib.rs", b"pub fn f() {}"),
    ];

    /// A copy holds the leader's files by their paths and gives them back by the same paths; the
    /// same source at a second directory, of the same digest, adds its files to the copy and
    /// keeps the ones it has, and each placement is given back with its own files alone, which
    /// another node keeps as the copy of that digest. A path that leads outside the copy is
    /// refused with nothing written.
    #[test]
    fn a_copy_holds_the_leaders_files_at_their_paths() {
        let cache = tempfile::tempdir().unwrap();
        let store = Store {
            sources: cache.path().join("sources"),
        };
        // A leader's path may pass through a directory named `target`.
        let files = placed("/repo/target/deployment", SOURCE);
        let named = digest("/repo/target/deployment", &files);

        store
            .write(&named, Path::new("/repo/target/deployment"), &files)
            .unwrap();
        assert_eq!(
            store
                .read(&named, Path::new("/repo/target/deployment"))
                .unwrap(),
            files
        );
        assert!(
            store
                .held(&named, Path::new("/repo/target/deployment"))
                .unwrap()
        );
        assert!(!store.held(&named, Path::new("/repo/other")).unwrap());

        let second = placed("/other/deployment", SOURCE);
        assert_eq!(digest("/other/deployment", &second), named);
        store
            .write(&named, Path::new("/other/deployment"), &second)
            .unwrap();
        assert!(
            store
                .held(&named, Path::new("/repo/target/deployment"))
                .unwrap()
        );
        assert!(store.held(&named, Path::new("/other/deployment")).unwrap());
        assert_eq!(
            store.read(&named, Path::new("/other/deployment")).unwrap(),
            second
        );
        assert_eq!(
            store
                .read(&named, Path::new("/repo/target/deployment"))
                .unwrap(),
            files
        );
        assert!(store.read(&named, Path::new("/repo/other")).is_err());

        // Another node keeps the second placement's copy as the copy of the digest.
        let node = tempfile::tempdir().unwrap();
        let node = Store {
            sources: node.path().join("sources"),
        };
        node.write(&named, Path::new("/other/deployment"), &second)
            .unwrap();

        let refused = BTreeMap::from([("/repo/../x".to_owned(), Vec::new())]);
        let outside = digest("/repo", &refused);
        assert!(store.write(&outside, Path::new("/repo"), &refused).is_err());
        assert!(store.tree(&outside).unwrap().is_none());
    }

    /// A node keeps another's copy only when its files are of the digest the copy is named by: a
    /// byte changed on the way, or a file added, is refused with nothing written; a manifest's
    /// options are no part of the digest.
    #[test]
    fn a_copy_of_other_bytes_than_its_digest_is_refused() {
        let cache = tempfile::tempdir().unwrap();
        let store = Store {
            sources: cache.path().join("sources"),
        };
        let files = placed("/repo/d", SOURCE);
        let named = digest("/repo/d", &files);

        let mut tampered = files.clone();
        tampered.insert("/repo/d/src/lib.rs".to_owned(), b"pub fn g() {}".to_vec());
        assert!(
            store
                .write(&named, Path::new("/repo/d"), &tampered)
                .is_err()
        );
        let mut added = files.clone();
        added.insert("/repo/d/build.rs".to_owned(), b"fn main() {}".to_vec());
        assert!(store.write(&named, Path::new("/repo/d"), &added).is_err());
        assert!(store.tree(&named).unwrap().is_none());

        let mut optioned = files.clone();
        optioned.insert(
            "/repo/d/Cargo.toml".to_owned(),
            b"[package]\nname = \"d\"\n[package.metadata.evoserve]\nmodel = \"m\"\n".to_vec(),
        );
        assert_eq!(digest("/repo/d", &optioned), named);
        store.write(&named, Path::new("/repo/d"), &files).unwrap();
        assert_eq!(store.read(&named, Path::new("/repo/d")).unwrap(), files);
    }

    /// Keeping a read source reads only the files whose objects the store lacks: a file whose
    /// object is held is named by its digest without being read (here it no longer exists), and
    /// a file whose bytes differ from its digest is refused.
    #[test]
    fn keeping_a_source_reads_only_the_files_the_store_lacks() {
        let cache = tempfile::tempdir().unwrap();
        let store = Store {
            sources: cache.path().join("sources"),
        };
        let held = placed("/repo/d", SOURCE);
        store
            .write(&digest("/repo/d", &held), Path::new("/repo/d"), &held)
            .unwrap();

        let edited = cache.path().join("main.rs");
        std::fs::write(&edited, b"fn main() {}").unwrap();
        let gone = |name: &str, bytes: &[u8]| super::super::Content::File {
            path: cache.path().join(name),
            digest: sha256(bytes),
        };
        let files = BTreeMap::from([
            (
                PathBuf::from("/repo/d/Cargo.toml"),
                gone("gone.toml", SOURCE[0].1),
            ),
            (
                PathBuf::from("/repo/d/src/lib.rs"),
                gone("gone.rs", SOURCE[1].1),
            ),
            (
                PathBuf::from("/repo/d/src/main.rs"),
                super::super::Content::File {
                    path: edited.clone(),
                    digest: sha256(b"fn main() {}"),
                },
            ),
        ]);
        let expected = placed(
            "/repo/d",
            &[SOURCE[0], SOURCE[1], ("src/main.rs", b"fn main() {}")],
        );
        let kept = digest("/repo/d", &expected);
        store.keep(&kept, files).unwrap();
        assert_eq!(store.read(&kept, Path::new("/repo/d")).unwrap(), expected);

        let changed = BTreeMap::from([(
            PathBuf::from("/repo/d/src/new.rs"),
            super::super::Content::File {
                path: edited,
                digest: sha256(b"fn other() {}"),
            },
        )]);
        assert!(store.keep("cc", changed).is_err());
    }

    /// Copies share the objects of the files they share: a second source that changes one file
    /// adds one object. A tree is sealed as the source it is of, and an object changed after it
    /// was written is refused when it is read.
    #[test]
    fn copies_share_objects_and_a_changed_object_is_refused() {
        use std::os::unix::fs::PermissionsExt as _;

        let cache = tempfile::tempdir().unwrap();
        let store = Store {
            sources: cache.path().join("sources"),
        };
        let objects = || {
            std::fs::read_dir(cache.path().join("sources/objects"))
                .unwrap()
                .count()
        };
        let first = placed("/repo/d", SOURCE);
        let first_digest = digest("/repo/d", &first);
        store
            .write(&first_digest, Path::new("/repo/d"), &first)
            .unwrap();
        assert_eq!(objects(), 2);
        let second = placed(
            "/repo/d",
            &[
                ("Cargo.toml", SOURCE[0].1),
                ("src/lib.rs", b"pub fn f() { () }"),
            ],
        );
        let second_digest = digest("/repo/d", &second);
        store
            .write(&second_digest, Path::new("/repo/d"), &second)
            .unwrap();
        assert_eq!(objects(), 3);
        assert!(
            seal::read_file(
                &store.tree_path(&first_digest),
                &seal::source_copy(&second_digest)
            )
            .is_err(),
            "a tree verifies as the source it is of alone"
        );

        let object = store.object_path(&sha256(b"pub fn f() {}"));
        std::fs::set_permissions(&object, std::fs::Permissions::from_mode(0o644)).unwrap();
        std::fs::write(&object, b"pub fn f() { planted() }").unwrap();
        assert!(store.read(&first_digest, Path::new("/repo/d")).is_err());
        assert_eq!(
            store.read(&second_digest, Path::new("/repo/d")).unwrap(),
            second
        );
    }

    /// Identical multi-crate workspaces placed at two different sysroot paths share one digest
    /// (`cover_root` strips the workspace root), coexist in one sealed tree, and each placement
    /// reads back only its own files.
    #[test]
    fn identical_workspaces_at_different_sysroots_share_one_digest() {
        let cache = tempfile::tempdir().unwrap();
        let store = Store {
            sources: cache.path().join("sources"),
        };
        let workspace_files = |root: &str| {
            BTreeMap::from([
                (
                    format!("{root}/Cargo.toml"),
                    b"[workspace]\nmembers = [\"packages/builtins\", \"packages/dep\"]\n".to_vec(),
                ),
                (format!("{root}/Cargo.lock"), b"version = 4\n".to_vec()),
                (
                    format!("{root}/packages/builtins/Cargo.toml"),
                    b"[package]\nname = \"b\"\nversion = \"0.1.0\"\n".to_vec(),
                ),
                (
                    format!("{root}/packages/builtins/src/main.rs"),
                    b"fn main() {}\n".to_vec(),
                ),
                (
                    format!("{root}/packages/dep/Cargo.toml"),
                    b"[package]\nname = \"dep\"\nversion = \"0.1.0\"\n".to_vec(),
                ),
                (
                    format!("{root}/packages/dep/src/lib.rs"),
                    b"pub fn v() -> u32 { 1 }\n".to_vec(),
                ),
            ])
        };

        let files_a = workspace_files("/sysroot-a");
        let files_b = workspace_files("/sysroot-b/nested/checkout");
        let dir_a = Path::new("/sysroot-a/packages/builtins");
        let dir_b = Path::new("/sysroot-b/nested/checkout/packages/builtins");

        let digest_a = digest(dir_a.to_str().unwrap(), &files_a);
        let digest_b = digest(dir_b.to_str().unwrap(), &files_b);
        assert_eq!(digest_a, digest_b);

        store.write(&digest_a, dir_a, &files_a).unwrap();
        store.write(&digest_b, dir_b, &files_b).unwrap();
        assert_eq!(store.read(&digest_a, dir_a).unwrap(), files_a);
        assert_eq!(store.read(&digest_b, dir_b).unwrap(), files_b);
    }
}
