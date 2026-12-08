//! The index of the files packages' sources were read from: each file's SHA-256 by what `stat`
//! states of it, so reading a package again reads only the files that changed since.
//!
//! This is Git's index (`gitformat-index(5)`): an entry records a file's device, inode, size,
//! modification and change times beside the digest of its content, and a file whose `stat`
//! still states the recorded values is taken to hold the recorded content without being read.
//! The change time is no writer's to choose, so a file rewritten in place, whatever times it is
//! given, is read again.
//!
//! **Racily clean entries** (Git's `racy-git.txt`). A file changed within the time stamp
//! granularity of the moment it was digested may change again without any field `stat` states
//! changing. An entry is therefore trusted only when the file's last change (the later of its
//! modification and change times) lies at least [`SETTLED`] whole seconds before the second its
//! digest began in: any later write stamps the file with a time at or after that second, which
//! the entry does not record. Whole seconds cover every file system the base serves from,
//! network file systems whose time stamps are seconds among them, and the second beyond them a
//! writer's clock that runs up to a second ahead of this host's. A file digested while it was
//! racily clean is digested again the next time it is read, and is trusted from then on.
//!
//! **Manifests** are read by what they hold: the index keeps what the base reads of a manifest
//! ([`Manifest`]) by the SHA-256 of its bytes, which the file's entry names by `stat`, so a
//! manifest is parsed once per content and reading a package again parses none that did not
//! change. A content-addressed fact never goes stale; only the file's entry decides which
//! content a path holds, under the rules above.
//!
//! The index is one file of the user's cache directory, sealed ([`crate::seal`]) so an index
//! no base process wrote is never trusted: a process that finds none, or one that does not
//! verify, reads every file and writes the index again. A process keeps the index in memory
//! once read and saves it, on a thread of its own, when an entry changed ([`save`]).

use std::collections::HashMap;
use std::io::Read as _;
use std::os::unix::fs::MetadataExt as _;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use anyhow::Context as _;
use serde::{Deserialize, Serialize};
use sha2::Digest as _;

/// The index's file in HLSE's cache directory (`$XDG_CACHE_HOME/hlse/index`).
const FILE: &str = "index";

/// What the index's file is sealed as.
const CONTEXT: &str = "package index";

/// How many whole seconds a file's last change must precede the second its digest began in for
/// the entry to be trusted.
const SETTLED: i64 = 2;

/// The entries the index keeps at most: the files of every package read on this host's cache,
/// the least recently confirmed dropped first beyond it.
const ENTRIES: usize = 1 << 17;

/// The manifests' facts the index keeps at most, the least recently confirmed dropped first.
const MANIFESTS: usize = 1 << 12;

/// The resolved path graphs the index keeps at most, the least recently confirmed dropped first.
const GRAPHS: usize = 1 << 10;

/// What `stat` states of a file that an entry is keyed by.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Stat {
    device: u64,
    inode: u64,
    size: u64,
    /// Modification time, seconds and nanoseconds since the Unix epoch.
    modified: (i64, i64),
    /// Change time (of the inode), seconds and nanoseconds since the Unix epoch.
    changed: (i64, i64),
}

impl Stat {
    fn of(meta: &std::fs::Metadata) -> Self {
        Self {
            device: meta.dev(),
            inode: meta.ino(),
            size: meta.size(),
            modified: (meta.mtime(), meta.mtime_nsec()),
            changed: (meta.ctime(), meta.ctime_nsec()),
        }
    }

    /// The later of the file's modification and change times, in whole seconds.
    fn last_change(&self) -> i64 {
        self.modified.0.max(self.changed.0)
    }
}

/// One file's entry.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Entry {
    stat: Stat,
    /// The SHA-256 of the file's bytes.
    #[serde(with = "hex_digest")]
    digest: [u8; 32],
    /// The second, on this host's `CLOCK_REALTIME`, the digest began in.
    digested: i64,
    /// The index save that last confirmed the entry, by the save's number: what bounds the
    /// index's size.
    confirmed: u64,
}

/// The path graph `cargo metadata --offline` resolved for a root package's directory: its
/// workspace's root, the sorted directories of every path package it depends on transitively,
/// whether its normal dependencies reach the interface crate, and the SHA-256 of the lockfile and
/// of every one of their manifests (without the deployment's options) it was resolved from.
/// While the lockfile and every manifest hold what they held, which every edit of options or of
/// sources leaves, the graph is the one cargo would resolve, and no cargo runs to read the
/// package again, in this process or in the next.
#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Graph {
    pub(super) workspace_root: PathBuf,
    #[serde(with = "hex_digest")]
    pub(super) lockfile_hash: [u8; 32],
    #[serde(with = "hex_manifests")]
    pub(super) manifests: Vec<(PathBuf, [u8; 32])>,
    pub(super) directories: Vec<PathBuf>,
    /// Whether the root package reaches the interface crate (`super::INTERFACE`) through its
    /// normal dependencies, directly or through another package: whether it has a module.
    pub(super) interface: bool,
    /// The save that last confirmed this graph, as [`Entry::confirmed`]: bounds `Index::graphs`.
    #[serde(default)]
    pub(super) confirmed: u64,
}

/// What the base reads of a manifest (`Cargo.toml`), kept by the SHA-256 of its bytes: what
/// its digest covers of it and what the reading of a package asks of it, so a manifest whose
/// bytes the index knows is not parsed again.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct Manifest {
    /// The length and SHA-256 of the manifest without the deployment's options
    /// (`super::bare_manifest`), which a module's digest covers.
    pub(super) bare: u64,
    #[serde(with = "hex_digest")]
    pub(super) bare_digest: [u8; 32],
    /// Whether it states `[workspace]`.
    pub(super) workspace: bool,
    /// Whether it states `[package]`.
    pub(super) package: bool,
    /// The name its `[package]` states.
    pub(super) name: Option<String>,
    /// Whether it states a dependency its module is built with (`[dependencies]`, or a
    /// target's): a package that states none cannot reach the interface crate, has no module
    /// and needs no resolution.
    pub(super) dependencies: bool,
    /// `package.include` and `package.exclude`, each pattern as stated; `None` when unstated or
    /// empty.
    pub(super) include: Option<Vec<String>>,
    pub(super) exclude: Option<Vec<String>>,
    /// The save that last confirmed it, as [`Entry::confirmed`]: set by the index.
    pub(super) confirmed: u64,
}

/// The index as a process holds it.
#[derive(Default, Serialize, Deserialize)]
struct Index {
    entries: HashMap<PathBuf, Entry>,
    /// The path graph of each root package's directory resolved on this host.
    graphs: HashMap<PathBuf, Graph>,
    /// What the base read of each manifest, by the lowercase hexadecimal SHA-256 of its bytes.
    manifests: HashMap<String, Manifest>,
    /// The number of the last save.
    saves: u64,
    /// Whether an entry changed since the index was last saved.
    #[serde(skip)]
    dirty: bool,
    /// Whether a background thread is currently flushing the index (protected by the same mutex as
    /// `dirty` so checking `!dirty` and clearing `saving` happen atomically with no lost-dirty gap).
    #[serde(skip)]
    saving: bool,
}

/// The process's index, read from the user's cache directory at its first use.
static INDEX: OnceLock<Mutex<Index>> = OnceLock::new();

fn index() -> &'static Mutex<Index> {
    INDEX.get_or_init(|| Mutex::new(load().unwrap_or_default()))
}

/// The index's file, `None` when no cache directory is stated.
fn path() -> Option<PathBuf> {
    service::cache_directory()
        .ok()
        .map(|cache| cache.join(FILE))
}

/// The index the user's cache directory holds, when a base process sealed it.
fn load() -> Option<Index> {
    let path = path()?;
    let _held = crate::seal::hold_tree(&path, false).ok()?;
    let bytes = crate::seal::read_file(&path, CONTEXT).ok()?;
    serde_json::from_slice(&bytes).ok()
}

/// The length and the SHA-256 of the file at `path`: the index's when its entry is trusted,
/// else of its bytes, read now, which the index records once the file's `stat` states after the
/// read what it stated before it.
///
/// # Errors
///
/// The file cannot be read.
pub(super) fn digest(path: &Path) -> anyhow::Result<(u64, [u8; 32])> {
    let (length, digest, _) = digest_inner(path, false)?;
    Ok((length, digest))
}

/// Length, SHA-256 digest, and optional file bytes returned when a cold miss read the file.
type DigestRead = (u64, [u8; 32], Option<Vec<u8>>);

/// Like [`digest`], returning the file's bytes when a cache miss required reading them from disk
/// so callers (`manifest_at`, `keep_kernel_file`) can reuse those bytes without a second open and
/// read on cold network filesystems.
///
/// # Errors
///
/// The file cannot be read.
pub(super) fn digest_with_bytes(path: &Path) -> anyhow::Result<DigestRead> {
    digest_inner(path, true)
}

fn digest_inner(path: &Path, keep_bytes: bool) -> anyhow::Result<DigestRead> {
    // The file a symbolic link names is the one read, so its `stat` is the one an entry records:
    // retargeting the link changes the inode.
    let meta = std::fs::metadata(path).with_context(|| format!("reading {}", path.display()))?;
    digest_with_stat(path, Stat::of(&meta), keep_bytes)
}

fn digest_with_stat(path: &Path, stat: Stat, keep_bytes: bool) -> anyhow::Result<DigestRead> {
    {
        let mut index = service::lock(index());
        let saves = index.saves;
        if let Some(entry) = index.entries.get_mut(path)
            && entry.stat == stat
            && stat.last_change() + SETTLED <= entry.digested
        {
            entry.confirmed = saves + 1;
            return Ok((stat.size, entry.digest, None));
        }
    }

    let digested = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| {
            i64::try_from(since.as_secs()).unwrap_or(i64::MAX)
        });
    // Single open + fstat before/after reading avoids extra path-resolution RPCs on network
    // filesystems while still refusing to cache files modified mid-read.
    let mut file =
        std::fs::File::open(path).with_context(|| format!("reading {}", path.display()))?;
    let before = file
        .metadata()
        .with_context(|| format!("reading {}", path.display()))?;
    let mut bytes = Vec::with_capacity(usize::try_from(before.size()).unwrap_or(0));
    file.read_to_end(&mut bytes)
        .with_context(|| format!("reading {}", path.display()))?;
    let after = file
        .metadata()
        .with_context(|| format!("reading {}", path.display()))?;
    let digest: [u8; 32] = sha2::Sha256::digest(&bytes).into();
    let before_stat = Stat::of(&before);
    if before_stat == stat && Stat::of(&after) == stat {
        let mut index = service::lock(index());
        let confirmed = index.saves + 1;
        index.entries.insert(
            path.to_owned(),
            Entry {
                stat,
                digest,
                digested,
                confirmed,
            },
        );
        index.dirty = true;
    }
    let length = bytes.len() as u64;
    Ok((length, digest, keep_bytes.then_some(bytes)))
}

/// [`digest`] of the file at `path`, `None` when no file lies there.
///
/// # Errors
///
/// The path cannot be read for another reason than its absence.
pub(super) fn digest_if_present(path: &Path) -> anyhow::Result<Option<(u64, [u8; 32])>> {
    Ok(digest_if_present_with_bytes(path, false)?.map(|(length, digest, _)| (length, digest)))
}

/// Like [`digest_if_present`], avoiding a second `stat` syscall and optionally returning the
/// bytes read on a cold cache miss.
pub(super) fn digest_if_present_with_bytes(
    path: &Path,
    keep_bytes: bool,
) -> anyhow::Result<Option<DigestRead>> {
    match std::fs::metadata(path) {
        Ok(meta) if meta.is_file() => digest_with_stat(path, Stat::of(&meta), keep_bytes).map(Some),
        Ok(_) => Ok(None),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error).with_context(|| format!("reading {}", path.display())),
    }
}

/// What the base read of the manifest whose bytes have the SHA-256 `digest`, when it read it.
pub(super) fn manifest(digest: &[u8; 32]) -> Option<Manifest> {
    let mut index = service::lock(index());
    let confirmed = index.saves + 1;
    let manifest = index.manifests.get_mut(&crate::key::hex(digest))?;
    manifest.confirmed = confirmed;
    Some(manifest.clone())
}

/// Records `manifest`, read of the manifest whose bytes have the SHA-256 `digest`.
pub(super) fn keep_manifest(digest: &[u8; 32], mut manifest: Manifest) {
    let mut index = service::lock(index());
    manifest.confirmed = index.saves + 1;
    index.manifests.insert(crate::key::hex(digest), manifest);
    index.dirty = true;
}

/// The path graph last resolved for the root package in `base`, which its caller checks against
/// the lockfile and the manifests it records before it stands.
pub(super) fn graph(base: &Path) -> Option<Graph> {
    let mut index = service::lock(index());
    let confirmed = index.saves + 1;
    let graph = index.graphs.get_mut(base)?;
    graph.confirmed = confirmed;
    Some(graph.clone())
}

/// Records `graph`, resolved for the root package in `base`.
pub(super) fn keep_graph(base: &Path, mut graph: Graph) {
    let mut index = service::lock(index());
    graph.confirmed = index.saves + 1;
    index.graphs.insert(base.to_owned(), graph);
    index.dirty = true;
}

/// Saves the index when an entry changed since it was last saved, sealed, into the user's
/// cache directory, on a thread of its own: the index is a cache, which no read waits to be
/// durable, and its file is written outside the index's lock, so a read that digests files
/// meanwhile never waits for the write. One thread saves at a time, again while entries changed
/// since its last save. A save that fails, or one a process that ends first never completes, leaves the
/// index unsaved: a process that starts later digests those files again.
pub(super) fn save() {
    let Some(path) = path() else {
        return;
    };
    {
        let mut guard = service::lock(index());
        if !guard.dirty || guard.saving {
            return;
        }
        guard.saving = true;
    }
    let spawned = std::thread::Builder::new()
        .name("package-index".to_owned())
        .spawn(move || {
            while let Some(bytes) = snapshot_or_finish() {
                let written = crate::seal::hold_tree(&path, true)
                    .map_err(|error| anyhow::anyhow!(error))
                    .and_then(|_held| {
                        crate::seal::write_file(&path, &bytes, CONTEXT)
                            .map_err(|error| anyhow::anyhow!(error))
                    });
                if let Err(error) = written {
                    tracing::warn!("saving the package index failed: {error:#}");
                    let mut guard = service::lock(index());
                    guard.dirty = true;
                    guard.saving = false;
                    break;
                }
            }
        });
    if spawned.is_err() {
        service::lock(index()).saving = false;
    }
}

/// The index's bytes as its file holds them when an entry changed since the last snapshot, the
/// least recently confirmed entries beyond the bounds dropped; clears `saving` and returns `None`
/// atomically under the index mutex when nothing changed.
fn snapshot_or_finish() -> Option<Vec<u8>> {
    let mut index = service::lock(index());
    if !index.dirty {
        index.saving = false;
        return None;
    }
    index.saves += 1;
    if index.entries.len() > ENTRIES {
        let mut ages: Vec<u64> = index
            .entries
            .values()
            .map(|entry| entry.confirmed)
            .collect();
        ages.sort_unstable();
        let oldest = ages[ages.len() - ENTRIES];
        index.entries.retain(|_, entry| entry.confirmed >= oldest);
    }
    if index.manifests.len() > MANIFESTS {
        let mut ages: Vec<u64> = index
            .manifests
            .values()
            .map(|manifest| manifest.confirmed)
            .collect();
        ages.sort_unstable();
        let oldest = ages[ages.len() - MANIFESTS];
        index
            .manifests
            .retain(|_, manifest| manifest.confirmed >= oldest);
    }
    if index.graphs.len() > GRAPHS {
        let mut ages: Vec<u64> = index.graphs.values().map(|graph| graph.confirmed).collect();
        ages.sort_unstable();
        let oldest = ages[ages.len() - GRAPHS];
        index.graphs.retain(|_, graph| graph.confirmed >= oldest);
    }
    match serde_json::to_vec(&*index) {
        Ok(bytes) => {
            index.dirty = false;
            Some(bytes)
        }
        Err(error) => {
            tracing::warn!("printing the package index failed: {error:#}");
            index.saving = false;
            None
        }
    }
}

/// Manifests and their digests, each digest as lowercase hexadecimal in the index's file.
mod hex_manifests {
    use std::path::PathBuf;

    use serde::{Deserialize as _, Deserializer, Serialize as _, Serializer};

    pub(super) fn serialize<S: Serializer>(
        manifests: &[(PathBuf, [u8; 32])],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let written: Vec<(&PathBuf, String)> = manifests
            .iter()
            .map(|(path, digest)| (path, crate::key::hex(digest)))
            .collect();
        written.serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<(PathBuf, [u8; 32])>, D::Error> {
        Vec::<(PathBuf, String)>::deserialize(deserializer)?
            .into_iter()
            .map(|(path, text)| Ok((path, super::hex_digest::parse(&text)?)))
            .collect()
    }
}

/// A digest as lowercase hexadecimal in the index's file.
mod hex_digest {
    use serde::{Deserialize as _, Deserializer, Serializer};

    pub(super) fn serialize<S: Serializer>(
        digest: &[u8; 32],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&crate::key::hex(digest))
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<[u8; 32], D::Error> {
        parse(&String::deserialize(deserializer)?)
    }

    /// The digest 64 hexadecimal digits state.
    pub(super) fn parse<E: serde::de::Error>(text: &str) -> Result<[u8; 32], E> {
        let mut digest = [0_u8; 32];
        if text.len() != 64 {
            return Err(E::custom("a digest is 64 hexadecimal digits"));
        }
        for (byte, pair) in digest.iter_mut().zip(text.as_bytes().chunks(2)) {
            let pair = std::str::from_utf8(pair).map_err(E::custom)?;
            *byte = u8::from_str_radix(pair, 16).map_err(E::custom)?;
        }
        Ok(digest)
    }
}
