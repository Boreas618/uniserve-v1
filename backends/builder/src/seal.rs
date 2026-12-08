//! Sealed artifacts: what the base writes to disk for itself or another of its processes to
//! load later — a deployment's module bytes and their compiled machine code, a kernel's
//! compiled module, a copy of a deployment's source — and how a reader knows it is what a base
//! process wrote.
//!
//! The base seals an artifact when it writes it: it computes the SHA-256 of the artifact's
//! content itself and records it, bound to what the artifact is (its context: the name a reader
//! looks it up by, such as a module's key) and authenticated by an HMAC-SHA256 tag under a
//! sealing key ([`SealKey`]). A reader recomputes the digest of the bytes it is about to use and
//! checks the record and its tag before it uses them, so a file planted under an artifact's name,
//! one changed after it was sealed, or one renamed from another artifact's name is refused. A key
//! is a random 32 bytes in a directory of its own, readable by the user alone: the user's key in
//! the user's cache directory seals what a host's base writes for its own processes, and a
//! compile cache's writable root holds the key its modules are sealed under, shared by every host
//! that mounts the root ([`crate::Cache`]). No toolchain child reads any key directory of its
//! base ([`key_directories`], [`crate::child`]), so the package code those run can neither write
//! an artifact nor forge a seal.
//!
//! Two shapes are sealed: a single file ([`write_file`], [`open_file`], [`read_file`]), under the
//! user's key, whose record lies beside it (`<file>.seal`), and a directory tree ([`seal_tree`],
//! [`verify_tree`]), under the key its caller states, whose record lists every file and lies in
//! the directory ([`MANIFEST`]). A sealed tree holds regular files and directories only, each
//! file linked once, and is made read-only.
//!
//! A tree sealed under a key the reader does not hold (a compile cache root a release ships,
//! [`crate::Cache`]) is verified by its content alone ([`Trust::Content`]), trusting whoever
//! configured the root, as the base never writes such a root.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{self, Read as _, Write as _};
use std::os::unix::fs::{MetadataExt as _, OpenOptionsExt as _, PermissionsExt as _};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use crate::key::hex;

/// The record of a sealed tree, in the tree's directory.
pub const MANIFEST: &str = ".sealed";

/// The extension of a sealed file's record, beside the file.
const RECORD: &str = "seal";

/// The directory of the user's cache directory that holds the sealing key.
const KEYS: &str = "keys";

/// The sealing key's file in [`KEYS`].
const KEY: &str = "seal";

/// The first line of every record: the format's name and version.
const FORMAT: &str = "hlse-seal 1";

/// How a reader trusts a sealed tree.
#[derive(Clone, Copy, Debug)]
pub enum Trust<'a> {
    /// The tree was sealed by a base process that holds this key: its record's tag must verify
    /// under it.
    Key(&'a SealKey),
    /// The tree was sealed under a key the reader does not hold and is trusted by configuration:
    /// its content must match its record, whatever key tagged it.
    Content,
}

/// Why a sealed artifact was refused.
#[derive(Debug, thiserror::Error)]
pub enum Refused {
    /// The artifact, or its record, is not there.
    #[error("{} is not sealed", .0.display())]
    Unsealed(PathBuf),

    /// The artifact is not what its record states, or the record is not a base process's.
    #[error("{}: {reason}", path.display())]
    Altered { path: PathBuf, reason: String },

    /// A file of the artifact, its record or the key cannot be read or written.
    #[error("{}: {source}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
}

impl Refused {
    fn io(path: &Path, source: io::Error) -> Self {
        Self::Io {
            path: path.to_owned(),
            source,
        }
    }

    fn altered(path: &Path, reason: impl Into<String>) -> Self {
        Self::Altered {
            path: path.to_owned(),
            reason: reason.into(),
        }
    }
}

/// The directory of the user's cache directory that holds the user's sealing key, created
/// readable by the user alone: what no toolchain child reads ([`crate::child`]).
///
/// # Errors
///
/// When the user's cache directory is not stated, or the directory cannot be created.
pub fn key_directory() -> io::Result<PathBuf> {
    let directory = service::cache_directory()?.join(KEYS);
    private_directory(&directory)?;
    Ok(directory)
}

/// Every directory that holds a sealing key of this process: the user's ([`key_directory`]), when
/// the user's cache directory is stated, and each one a key was read from
/// ([`SealKey::in_directory`]). A toolchain child this process starts reads none of them
/// ([`crate::child`]).
pub fn key_directories() -> Vec<PathBuf> {
    let read = KEYS_READ
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut directories: Vec<PathBuf> = key_directory().into_iter().collect();
    for path in read.iter().flat_map(HashMap::keys) {
        if let Some(directory) = path.parent()
            && !directories.iter().any(|known| known == directory)
        {
            directories.push(directory.to_owned());
        }
    }
    directories
}

/// Creates `directory` and makes it readable, writable and searchable by its owner alone.
fn private_directory(directory: &Path) -> io::Result<()> {
    std::fs::create_dir_all(directory)?;
    std::fs::set_permissions(directory, std::fs::Permissions::from_mode(0o700))
}

/// The keys this process read, by the path of their file: each read once, and each one's
/// directory kept from the toolchain children the process starts ([`key_directories`]).
static KEYS_READ: Mutex<Option<HashMap<PathBuf, [u8; 32]>>> = Mutex::new(None);

/// A sealing key: 32 bytes of the operating system's randomness in the file `seal` of a directory
/// readable by the user alone. Its bytes never leave the process: [`std::fmt::Debug`] shows none.
#[derive(Clone)]
pub struct SealKey([u8; 32]);

impl std::fmt::Debug for SealKey {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("SealKey(..)")
    }
}

impl SealKey {
    /// This user's key, in the user's cache directory ([`key_directory`]): what seals the
    /// artifacts a host's base writes for its own processes.
    ///
    /// # Errors
    ///
    /// As [`Self::in_directory`], or when the user's cache directory is not stated.
    pub fn user() -> Result<Self, Refused> {
        let directory = key_directory().map_err(|error| Refused::io(Path::new(KEYS), error))?;
        Self::read(&directory)
    }

    /// The key in `directory`, which is created readable by the user alone: read from its file,
    /// or made once by the first process that needs it, of this host or of any host that mounts
    /// `directory` (a process that loses the race to make it reads the winner's). From the call
    /// on, no toolchain child this process starts reads `directory` ([`key_directories`]).
    ///
    /// # Errors
    ///
    /// [`Refused::Io`] when the directory or the key cannot be made or read;
    /// [`Refused::Altered`] for a key file that is not 32 bytes.
    pub fn in_directory(directory: &Path) -> Result<Self, Refused> {
        private_directory(directory).map_err(|error| Refused::io(directory, error))?;
        Self::read(directory)
    }

    /// The key of the file `seal` in `directory`, made there when there is none.
    fn read(directory: &Path) -> Result<Self, Refused> {
        let path = directory.join(KEY);
        {
            let read = KEYS_READ
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(key) = read.as_ref().and_then(|map| map.get(&path)) {
                return Ok(Self(*key));
            }
        }

        // Perform all disk I/O, randomness generation, and fsync outside `KEYS_READ` so
        // concurrent seal lookups/verifications never serialize on I/O.
        let key = match std::fs::read(&path) {
            Ok(bytes) => <[u8; 32]>::try_from(bytes.as_slice())
                .map_err(|_| Refused::altered(&path, "the sealing key is not 32 bytes"))?,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                let mut fresh = [0_u8; 32];
                getrandom::fill(&mut fresh)
                    .map_err(|error| Refused::io(&path, io::Error::other(error.to_string())))?;
                // Written whole and synced under a globally unique staged name, then hard-linked
                // into place: a link fails on a name that exists, so exactly one key is ever made,
                // and a reader on another host finds it whole.
                let staged = directory.join(format!(".{KEY}.{}", unique_tag()));
                let written = std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .mode(0o600)
                    .open(&staged)
                    .and_then(|mut file| file.write_all(&fresh).and_then(|()| file.sync_all()));
                let linked = written.and_then(|()| std::fs::hard_link(&staged, &path));
                let _ = std::fs::remove_file(&staged);
                match linked {
                    Ok(()) => {
                        let _ = sync_dir(directory);
                        fresh
                    }
                    Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                        let bytes =
                            std::fs::read(&path).map_err(|error| Refused::io(&path, error))?;
                        <[u8; 32]>::try_from(bytes.as_slice()).map_err(|_| {
                            Refused::altered(&path, "the sealing key is not 32 bytes")
                        })?
                    }
                    Err(error) => return Err(Refused::io(&path, error)),
                }
            }
            Err(error) => return Err(Refused::io(&path, error)),
        };

        let mut read = KEYS_READ
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let winner = *read
            .get_or_insert_with(HashMap::new)
            .entry(path)
            .or_insert(key);
        Ok(Self(winner))
    }

    /// The tag of a record's `body` under this key.
    fn tag(&self, body: &str) -> String {
        hex(&hmac(&self.0, body.as_bytes()))
    }
}

/// A per-process random nonce mixed with PID and an atomic counter so staged file and directory
/// names never collide across containers or hosts that share a PID namespace over NFS.
pub(crate) fn unique_tag() -> String {
    static NONCE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let nonce = *NONCE.get_or_init(|| {
        let mut bytes = [0_u8; 8];
        if getrandom::fill(&mut bytes).is_ok() {
            u64::from_le_bytes(bytes)
        } else {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |since| since.as_nanos() as u64)
        }
    });
    let seq = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!("{}-{nonce:016x}-{seq}", std::process::id())
}

/// Fsyncs `directory` so renames and links created in it are durable across crashes.
pub(crate) fn sync_dir(directory: &Path) -> io::Result<()> {
    File::open(directory).and_then(|dir| dir.sync_all())
}

/// HMAC-SHA256 of `message` under `key` (RFC 2104, supporting keys of any length).
fn hmac(key: &[u8], message: &[u8]) -> [u8; 32] {
    let mut block = [0_u8; 64];
    if key.len() > block.len() {
        let hashed = Sha256::digest(key);
        block[..hashed.len()].copy_from_slice(&hashed);
    } else {
        block[..key.len()].copy_from_slice(key);
    }
    let inner_pad = block.map(|byte| byte ^ 0x36);
    let outer_pad = block.map(|byte| byte ^ 0x5c);
    let inner = Sha256::new()
        .chain_update(inner_pad)
        .chain_update(message)
        .finalize();
    Sha256::new()
        .chain_update(outer_pad)
        .chain_update(inner)
        .finalize()
        .into()
}

/// Whether `left` and `right` are equal, in time independent of where they differ.
fn equal(left: &[u8], right: &[u8]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .fold(0_u8, |differ, (left, right)| differ | (left ^ right))
            == 0
}

/// The record of a sealed file `path`.
fn record_path(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".");
    name.push(RECORD);
    path.with_file_name(name)
}

/// The body of a sealed file's record: the format, the context and the content's digest.
fn file_body(context: &str, digest: &str) -> String {
    format!(
        "{FORMAT}\nfile {}\nsha256 {digest}\n",
        context.escape_default()
    )
}

/// Writes `bytes` to `path` sealed as `context`: whole under a name of its own beside it, then
/// renamed into place, read-only, with its record written the same way. A reader of `path`
/// finds the content and its record, or refuses what it finds ([`open_file`]).
///
/// # Errors
///
/// When the key, the file or its record cannot be written.
pub fn write_file(path: &Path, bytes: &[u8], context: &str) -> Result<(), Refused> {
    let digest = hex(&Sha256::digest(bytes));
    let body = file_body(context, &digest);
    let record = format!("{body}tag {}\n", SealKey::user()?.tag(&body));

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|error| Refused::io(parent, error))?;
    }
    write_whole(path, bytes)?;
    write_whole(&record_path(path), record.as_bytes())
}

/// Writes `bytes` to `path` whole, read-only, fsynced, and renamed into place over what was there.
fn write_whole(path: &Path, bytes: &[u8]) -> Result<(), Refused> {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".{}.part", unique_tag()));
    let staged = path.with_file_name(name);
    let written = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o444)
        .open(&staged)
        .and_then(|mut file| file.write_all(bytes).and_then(|()| file.sync_all()))
        .and_then(|()| std::fs::rename(&staged, path))
        .and_then(|()| match path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => sync_dir(parent),
            _ => Ok(()),
        });
    if let Err(error) = written {
        let _ = std::fs::remove_file(&staged);
        return Err(Refused::io(path, error));
    }
    Ok(())
}

/// Opens the sealed file `path` once its content, read through the returned file, matches its
/// record for `context` and the record's tag verifies: the caller maps or reads exactly the
/// bytes that were verified. The file is returned positioned at its start.
///
/// # Errors
///
/// [`Refused::Unsealed`] when the file or its record is not there; [`Refused::Altered`] when the
/// content, the context or the tag is not the record's.
pub fn open_file(path: &Path, context: &str) -> Result<File, Refused> {
    let mut file = match open_regular(path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return Err(Refused::Unsealed(path.to_owned()));
        }
        Err(error) => return Err(Refused::io(path, error)),
    };
    let record = match std::fs::read_to_string(record_path(path)) {
        Ok(record) => record,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return Err(Refused::Unsealed(path.to_owned()));
        }
        Err(error) => return Err(Refused::io(path, error)),
    };

    let digest = digest_reader(&mut file).map_err(|error| Refused::io(path, error))?;
    let body = file_body(context, &digest);
    let stated = record
        .strip_prefix(&body)
        .and_then(|rest| rest.strip_prefix("tag "))
        .map(str::trim_end)
        .ok_or_else(|| {
            Refused::altered(
                path,
                format!("its content or name is not the one sealed as {context}"),
            )
        })?;
    if !equal(stated.as_bytes(), SealKey::user()?.tag(&body).as_bytes()) {
        return Err(Refused::altered(
            path,
            "its record was not sealed by this user's base",
        ));
    }
    io::Seek::seek(&mut file, io::SeekFrom::Start(0)).map_err(|error| Refused::io(path, error))?;
    Ok(file)
}

/// The content of the sealed file `path`, verified as [`open_file`] verifies it.
///
/// # Errors
///
/// As [`open_file`].
pub fn read_file(path: &Path, context: &str) -> Result<Vec<u8>, Refused> {
    let mut file = open_file(path, context)?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)
        .map_err(|error| Refused::io(path, error))?;
    Ok(bytes)
}

/// The record of a sealed tree: what it is and each file's digest, by its path in the tree.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Manifest {
    format: String,
    context: String,
    files: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    tag: String,
}

impl Manifest {
    /// The text the tag is computed over: the manifest without its tag.
    fn body(&self) -> String {
        #[expect(
            clippy::expect_used,
            reason = "a manifest of strings always serializes"
        )]
        let body = serde_json::to_string(&Manifest {
            format: self.format.clone(),
            context: self.context.clone(),
            files: self.files.clone(),
            tag: String::new(),
        })
        .expect("a manifest serializes");
        body
    }
}

/// Seals the tree `directory` as `context` under `key`: refuses any entry other than a directory
/// or a regular file linked once, records every file's digest in [`MANIFEST`] with the record's
/// tag, and makes every file and directory read-only. Nothing may write the tree while it is
/// sealed: the caller seals a tree whose writers ended.
///
/// # Errors
///
/// [`Refused::Altered`] for a symbolic link, a named pipe, a socket, a device or a hard link;
/// [`Refused::Io`] when a file cannot be read or the manifest written.
pub fn seal_tree(directory: &Path, context: &str, key: &SealKey) -> Result<(), Refused> {
    let files = digests(directory)?;
    let mut manifest = Manifest {
        format: FORMAT.to_owned(),
        context: context.to_owned(),
        files,
        tag: String::new(),
    };
    manifest.tag = key.tag(&manifest.body());

    #[expect(
        clippy::expect_used,
        reason = "a manifest of strings always serializes"
    )]
    let text = serde_json::to_vec_pretty(&manifest).expect("a manifest serializes");
    let path = directory.join(MANIFEST);
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o444)
        .open(&path)
        .and_then(|mut file| file.write_all(&text).and_then(|()| file.sync_all()))
        .map_err(|error| Refused::io(&path, error))?;
    read_only(directory)
}

/// Verifies the sealed tree `directory` as `context` under `trust`: it holds exactly the files
/// its manifest lists, each of the digest it lists, nothing but directories and regular files
/// linked once, and, for [`Trust::Key`], a manifest whose tag verifies under that key.
///
/// # Errors
///
/// [`Refused::Unsealed`] for a tree without a manifest; [`Refused::Altered`] for a tree that is
/// not what its manifest states, or a manifest not tagged under the key it is trusted by.
pub fn verify_tree(directory: &Path, context: &str, trust: Trust<'_>) -> Result<(), Refused> {
    let path = directory.join(MANIFEST);
    let text = match std::fs::read(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return Err(Refused::Unsealed(directory.to_owned()));
        }
        Err(error) => return Err(Refused::io(&path, error)),
    };
    let manifest: Manifest = serde_json::from_slice(&text)
        .map_err(|error| Refused::altered(&path, format!("the manifest does not read: {error}")))?;
    if manifest.format != FORMAT || manifest.context != context {
        return Err(Refused::altered(
            directory,
            format!("it is sealed as `{}`, not as `{context}`", manifest.context),
        ));
    }
    if let Trust::Key(key) = trust
        && !equal(
            manifest.tag.as_bytes(),
            key.tag(&manifest.body()).as_bytes(),
        )
    {
        return Err(Refused::altered(
            directory,
            "its manifest was not sealed under the key it is trusted by",
        ));
    }
    let found = digests(directory)?;
    if found != manifest.files {
        let changed = found
            .keys()
            .chain(manifest.files.keys())
            .find(|file| found.get(*file) != manifest.files.get(*file))
            .cloned()
            .unwrap_or_default();
        return Err(Refused::altered(
            directory,
            format!("its file `{changed}` is not the one sealed"),
        ));
    }
    Ok(())
}

/// Holds the tree `directory` for this process until the returned file drops: exclusively for a
/// writer that changes and seals it again, shared for readers that verify it and read it, so a
/// reader never finds a tree its writer is changing. The lock is the file `<directory>.lock`
/// beside the tree.
///
/// # Errors
///
/// When the lock file cannot be created or locked.
pub fn hold_tree(directory: &Path, exclusive: bool) -> io::Result<File> {
    let mut name = directory.file_name().unwrap_or_default().to_os_string();
    name.push(".lock");
    let path = directory.with_file_name(name);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&path)?;
    match exclusive {
        true => file.lock()?,
        false => file.lock_shared()?,
    }
    Ok(file)
}

/// Makes every directory of the tree `directory` writable by its owner.
fn writable(directory: &Path) -> io::Result<()> {
    std::fs::set_permissions(directory, std::fs::Permissions::from_mode(0o700))?;
    for entry in std::fs::read_dir(directory)? {
        let path = entry?.path();
        if std::fs::symlink_metadata(&path)?.is_dir() {
            writable(&path)?;
        }
    }
    Ok(())
}

/// The context a node's copy of a deployment's source of digest `digest` is sealed as: what the
/// daemon writes (from its own package, or from the leader's) and every engine of the node
/// builds the deployment's module from.
pub fn source_copy(digest: &str) -> String {
    format!("deployment source {digest}")
}

/// Removes the tree `directory`, sealed or not: a sealed tree's directories are read-only, so
/// each is made writable by its owner before its entries are removed. A tree that is not there
/// is removed already.
///
/// # Errors
///
/// When a permission cannot be changed or an entry removed.
pub fn remove_tree(directory: &Path) -> io::Result<()> {
    match std::fs::symlink_metadata(directory) {
        Ok(meta) if meta.is_dir() => {
            writable(directory)?;
            std::fs::remove_dir_all(directory)
        }
        Ok(_) => std::fs::remove_file(directory),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

/// The digest of every file of the tree `directory` but its manifest, by its path relative to
/// the tree with `/` between components.
fn digests(directory: &Path) -> Result<BTreeMap<String, String>, Refused> {
    let mut found = Vec::new();
    let mut pending = vec![PathBuf::new()];
    while let Some(relative) = pending.pop() {
        let here = directory.join(&relative);
        let entries = std::fs::read_dir(&here).map_err(|error| Refused::io(&here, error))?;
        for entry in entries {
            let entry = entry.map_err(|error| Refused::io(&here, error))?;
            let name = relative.join(entry.file_name());
            if name.as_os_str() == MANIFEST {
                continue;
            }
            let path = directory.join(&name);
            let meta =
                std::fs::symlink_metadata(&path).map_err(|error| Refused::io(&path, error))?;
            let kind = meta.file_type();
            if kind.is_dir() {
                pending.push(name);
                continue;
            }
            if !kind.is_file() {
                return Err(Refused::altered(
                    &path,
                    "it is not a regular file or a directory: a sealed tree holds only those",
                ));
            }
            if meta.nlink() != 1 {
                return Err(Refused::altered(
                    &path,
                    "it is linked from elsewhere: a sealed tree's files are its own",
                ));
            }
            let key = name
                .to_str()
                .ok_or_else(|| Refused::altered(&path, "its name is not UTF-8"))?
                .to_owned();
            found.push((key, path));
        }
    }

    // Each file is read on a thread of its own among a few: on a network file system every read
    // is a round trip, which the threads overlap.
    let digested = service::fork_join(&found, |(_, path)| {
        let mut file = open_regular(path).map_err(|error| Refused::io(path, error))?;
        digest_reader(&mut file).map_err(|error| Refused::io(path, error))
    });
    found
        .into_iter()
        .zip(digested)
        .map(|((key, _), digest)| Ok((key, digest?)))
        .collect()
}

/// Opens `path` for reading only if it is a regular file, never following a symbolic link and
/// never waiting on a named pipe.
fn open_regular(path: &Path) -> io::Result<File> {
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(path)?;
    if !file.metadata()?.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not a regular file",
        ));
    }
    Ok(file)
}

/// The SHA-256 of everything `reader` yields, in hexadecimal.
fn digest_reader(reader: &mut impl io::Read) -> io::Result<String> {
    let mut hasher = Sha256::new();
    let mut buffer = vec![0_u8; 1 << 20];
    loop {
        let read = reader.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hex(&hasher.finalize()))
}

/// Makes every file and directory of the tree `directory` read-only, the directories last.
fn read_only(directory: &Path) -> Result<(), Refused> {
    let mut files = Vec::new();
    let mut directories = vec![directory.to_path_buf()];
    let mut pending = vec![directory.to_path_buf()];
    while let Some(here) = pending.pop() {
        let entries = std::fs::read_dir(&here).map_err(|error| Refused::io(&here, error))?;
        for entry in entries {
            let path = entry.map_err(|error| Refused::io(&here, error))?.path();
            let meta =
                std::fs::symlink_metadata(&path).map_err(|error| Refused::io(&path, error))?;
            if meta.is_dir() {
                directories.push(path.clone());
                pending.push(path);
            } else {
                files.push(path);
            }
        }
    }

    // The files on a few threads, each change a round trip on a network file system; then the
    // directories, the deepest first, so no directory is read-only before what lies in it is.
    service::fork_join(&files, |path| {
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o444))
            .map_err(|error| Refused::io(path, error))
    })
    .into_iter()
    .collect::<Result<(), Refused>>()?;
    for directory in directories.iter().rev() {
        std::fs::set_permissions(directory, std::fs::Permissions::from_mode(0o555))
            .map_err(|error| Refused::io(directory, error))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// RFC 4231, test case 2 (short key) and test case 6 (131-byte key > 64-byte block size).
    #[test]
    fn hmac_sha256_computes_the_rfc_4231_tag() {
        let tag = hmac(b"Jefe", b"what do ya want for nothing?");
        assert_eq!(
            hex(&tag),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
        let long_key = [0xaa_u8; 131];
        let long_tag = hmac(
            &long_key,
            b"Test Using Larger Than Block-Size Key - Hash Key First",
        );
        assert_eq!(
            hex(&long_tag),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
        );
    }

    /// A sealed file reads back as what was sealed under its own name; the same bytes under
    /// another name, other bytes under its record, and a record copied from another file are
    /// refused.
    #[test]
    fn a_sealed_file_reads_back_only_as_what_was_sealed_under_its_name() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("module");
        write_file(&path, b"code", "module a").unwrap();
        assert_eq!(read_file(&path, "module a").unwrap(), b"code");
        assert!(matches!(
            read_file(&path, "module b"),
            Err(Refused::Altered { .. })
        ));

        let other = directory.path().join("other");
        write_file(&other, b"other code", "module a").unwrap();
        std::fs::rename(&other, &path).unwrap();
        assert!(matches!(
            read_file(&path, "module a"),
            Err(Refused::Altered { .. })
        ));

        std::fs::remove_file(record_path(&path)).unwrap();
        assert!(matches!(
            read_file(&path, "module a"),
            Err(Refused::Unsealed(_))
        ));
    }

    /// A sealed tree verifies until one of its files changes; a manifest tagged under another
    /// key verifies by its content alone, and only when the reader trusts the tree by its
    /// content.
    #[test]
    fn a_sealed_tree_verifies_its_content_and_its_tag() {
        let directory = tempfile::tempdir().unwrap();
        let key = SealKey::in_directory(&directory.path().join("keys")).unwrap();
        let tree = directory.path().join("tree");
        std::fs::create_dir_all(tree.join("cubins")).unwrap();
        std::fs::write(tree.join("module.so"), b"library").unwrap();
        std::fs::write(tree.join("cubins/a.cubin"), b"cubin").unwrap();
        seal_tree(&tree, "module k", &key).unwrap();
        verify_tree(&tree, "module k", Trust::Key(&key)).unwrap();
        assert!(matches!(
            verify_tree(&tree, "module j", Trust::Key(&key)),
            Err(Refused::Altered { .. })
        ));
        let other = SealKey::in_directory(&directory.path().join("other keys")).unwrap();
        assert!(matches!(
            verify_tree(&tree, "module k", Trust::Key(&other)),
            Err(Refused::Altered { .. })
        ));

        // Another host's tag over the same content.
        let manifest = tree.join(MANIFEST);
        let mut stated: Manifest =
            serde_json::from_slice(&std::fs::read(&manifest).unwrap()).unwrap();
        stated.tag = "0".repeat(64);
        std::fs::set_permissions(&tree, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::remove_file(&manifest).unwrap();
        std::fs::write(&manifest, serde_json::to_vec(&stated).unwrap()).unwrap();
        verify_tree(&tree, "module k", Trust::Content).unwrap();
        assert!(matches!(
            verify_tree(&tree, "module k", Trust::Key(&key)),
            Err(Refused::Altered { .. })
        ));

        // A file changed after sealing.
        let cubin = tree.join("cubins/a.cubin");
        std::fs::set_permissions(tree.join("cubins"), std::fs::Permissions::from_mode(0o755))
            .unwrap();
        std::fs::remove_file(&cubin).unwrap();
        std::fs::write(&cubin, b"changed").unwrap();
        assert!(matches!(
            verify_tree(&tree, "module k", Trust::Content),
            Err(Refused::Altered { .. })
        ));
        remove_tree(&tree).unwrap();
        assert!(!tree.exists());
    }

    /// A tree that holds anything but regular files linked once and directories is never sealed.
    #[test]
    fn a_tree_with_a_pipe_a_link_or_a_hard_link_is_not_sealed() {
        let directory = tempfile::tempdir().unwrap();
        let key = SealKey::in_directory(&directory.path().join("keys")).unwrap();
        let file = directory.path().join("file");
        std::fs::write(&file, b"bytes").unwrap();
        for (name, make) in [
            (
                "pipe",
                &(|path: &Path| {
                    let name = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).unwrap();
                    // SAFETY: creates a named pipe at a NUL-terminated path.
                    assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
                }) as &dyn Fn(&Path),
            ),
            ("link", &|path: &Path| {
                std::os::unix::fs::symlink("/etc/hostname", path).unwrap()
            }),
            ("hard", &|path: &Path| {
                std::fs::hard_link(&file, path).unwrap()
            }),
        ] {
            let tree = directory.path().join(name);
            std::fs::create_dir_all(&tree).unwrap();
            make(&tree.join("entry"));
            assert!(
                matches!(
                    seal_tree(&tree, "module", &key),
                    Err(Refused::Altered { .. })
                ),
                "{name}"
            );
        }
    }
}
