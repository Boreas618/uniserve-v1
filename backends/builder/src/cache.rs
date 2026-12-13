//! The roots a compiled module is stored in, and its atomic publication.
//!
//! A module lives in a directory named by its key ([`crate::Key`]) under one of the cache's
//! roots. The roots are searched in order: the read-only roots first, which other hosts mount or
//! a release ships prebuilt, then the local writable root, the one compile jobs publish into. A
//! host that holds no toolchain finds every module a read-only root holds, and a release whose
//! root holds every module its packages reach compiles nothing at a first start.
//!
//! Publication: a compile job writes into a temporary directory beside the module's place in the
//! writable root; once every process of the job ended, the cache writes the record [`COMMITTED`]
//! there, seals the directory ([`crate::seal`]: the digest of every file, computed by the base,
//! tagged under the root's key, and every file and directory made read-only), fsyncs every file
//! and renames the directory into place in one step. Only a sealed directory with the record is a
//! module, and the record arrives with every file, so a reader never finds a partial module, and
//! a job interrupted before the rename leaves nothing a reader can find.
//!
//! A reader takes a module by its content, never by its name: a directory of the writable root
//! is a module only if its seal verifies under the root's key, and one of a read-only root only
//! if its files are the ones its seal lists ([`ArtifactVerification::Content`]: such a root is sealed by the
//! host that compiled it and trusted by the configuration that names it). A directory that does
//! not verify is no module; the next job of its key replaces it.
//!
//! The writable root holds the key its modules are sealed under ([`KEYS`], readable by the user
//! alone and by no toolchain child), not the key of a host's cache directory: the ranks of one
//! tensor group across hosts state one writable root that every host mounts, and each host's
//! processes have a cache directory of their own. Under one key per root, a module one host
//! published is a module for every host, so a host finds it instead of compiling it again, and a
//! publication never takes another host's module for no module and replaces it under a reader
//! that found it. Every module the root holds stays at its place: a publication of a key that
//! finds its module keeps it ([`Cache::publish`]).

use std::fs::{File, OpenOptions};
use std::io::Write as _;
use std::os::fd::{AsRawFd as _, FromRawFd as _, OwnedFd};
use std::os::unix::fs::MetadataExt as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use crate::child::Cancellation;
use crate::key::{Key, Toolchains};
use crate::seal::{self, ArtifactVerification, MacKey};
use crate::{Error, Result};

/// The record that makes a module directory a committed module.
pub const COMMITTED: &str = ".committed";

/// The file a root records the toolchain identity its modules were compiled with in, which a
/// host without a toolchain computes its keys against ([`Cache::toolchain`]).
pub const TOOLCHAIN: &str = "toolchain";

/// The directory of the writable root that holds immutable per-identity toolchain records so
/// multiple hosts sharing a writable root with distinct toolchains never overwrite one another.
const TOOLCHAINS: &str = "toolchains";

/// The prefix of a temporary directory's name in the writable root.
const TEMPORARY: &str = ".staged-";

/// The directory of the writable root that holds the locks of the keys being compiled.
const LOCKS: &str = ".locks";

/// The directory of the writable root that holds the key its modules are sealed under
/// ([`seal::MacKey::in_directory`]). A root shipped to other hosts as a read-only root is
/// verified by its content and is shipped without it.
const KEYS: &str = ".keys";

/// The directory of the writable root that holds each compile job's log.
const LOGS: &str = ".logs";

/// The directory of a root that holds its modules' kernel selections ([`Cache::selection_roots`]);
/// no key is spelled so, so it is never taken for a module.
const SELECTIONS: &str = "selections";

/// Exclusive cross-process, cross-host lock guard for compiling one module key ([`Cache::hold`]).
///
/// Dropping the guard unlinks the lock file while still holding the `flock` (using the inode
/// re-verification protocol on acquisition so concurrent waiters never lock an unlinked inode)
/// and unlocks it explicitly so `.locks/` never grows unboundedly and native blocking `flock`
/// waiters (including remote hosts over Lustre/NFS) wake immediately.
#[derive(Debug)]
pub struct KeyLock {
    path: PathBuf,
    lock_file: File,
}

impl Drop for KeyLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
        let _ = self.lock_file.unlock();
    }
}

/// What a committed module's record states: what built it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BuildRecord {
    /// The source's kind and name.
    pub source: String,
    /// The constants it was compiled with, as the compile request stated them.
    pub constants: serde_json::Value,
    /// The target and the device model it was compiled for.
    pub target: String,
    pub device: String,
    /// The toolchain identity it was compiled with.
    pub toolchain: String,
}

/// The cache's roots.
#[derive(Clone, Debug)]
pub struct Cache {
    /// The roots searched before the writable one, never written.
    read_only: Vec<PathBuf>,
    /// The root compile jobs publish into.
    writable: PathBuf,
    /// The key the writable root's modules are sealed under, which the root holds ([`KEYS`]).
    key: MacKey,
}

impl Cache {
    /// A cache over `writable`, searched after `read_only` in their order. The writable root's
    /// key is read, or made by the first process of any host that opens the root, here: before
    /// any compile job of the cache starts, so no toolchain child reads it.
    ///
    /// # Errors
    ///
    /// [`Error::Io`] when the writable root or its key cannot be created or read;
    /// [`Error::Altered`] when the key file is malformed.
    pub fn new(read_only: Vec<PathBuf>, writable: PathBuf) -> Result<Self> {
        for directory in [&writable, &writable.join(LOCKS), &writable.join(LOGS)] {
            std::fs::create_dir_all(directory).map_err(|error| Error::io(directory, error))?;
        }
        let key = MacKey::in_directory(&writable.join(KEYS))?;
        sweep_orphaned_staged(&writable);
        Ok(Self {
            read_only,
            writable,
            key,
        })
    }

    /// The writable root.
    pub fn writable(&self) -> &Path {
        &self.writable
    }

    /// Where the kernel selections of this cache's modules are kept (`ops::selection`): the
    /// directory `selections` of each read-only root, in their order, then the writable root's.
    /// A selection belongs to the module whose key names its directory there, so a root that
    /// ships a release's modules ships the choices measured for them as well.
    pub fn selection_roots(&self) -> (Vec<PathBuf>, PathBuf) {
        let read_only = self
            .read_only
            .iter()
            .map(|root| root.join(SELECTIONS))
            .collect();
        (read_only, self.writable.join(SELECTIONS))
    }

    /// The directory of the committed module of `key`, in the first root that holds one whose
    /// seal verifies: by its content in a read-only root, and by its tag under the root's key in
    /// the writable root.
    pub fn find(&self, key: &Key) -> Option<PathBuf> {
        self.read_only
            .iter()
            .map(|root| (root, ArtifactVerification::Content))
            .chain(std::iter::once((
                &self.writable,
                ArtifactVerification::Key(&self.key),
            )))
            .map(|(root, trust)| (root.join(key.as_str()), trust))
            .find(|(directory, trust)| {
                directory.join(COMMITTED).is_file()
                    && seal::verify_tree(directory, &context(key), *trust).is_ok()
            })
            .map(|(directory, _)| directory)
    }

    /// Verifies the module in `directory`, one a cache found ([`Self::find`]), right before a
    /// reader loads it: its files are still the ones its seal lists for the key the directory is
    /// named by. The seal's tag was verified when the module was found.
    ///
    /// # Errors
    ///
    /// [`Error::Constants`] for a directory not named by a key; [`Error::Unsealed`] or
    /// [`Error::Altered`] for a module whose files are not its seal's.
    pub fn verify(directory: &Path) -> Result<()> {
        let name = directory
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or_default();
        let key = Key::parse(name)?;
        seal::verify_tree(directory, &context(&key), ArtifactVerification::Content)?;
        Ok(())
    }

    /// Whether `directory` contains a regular file named `name` (single path component).
    pub fn has_file(directory: &Path, name: &str) -> bool {
        is_single_component(name) && directory.join(name).is_file()
    }

    /// Reads the regular file `name` (single path component) inside a verified module `directory`,
    /// returning `Ok(None)` when the file does not exist.
    ///
    /// # Errors
    ///
    /// [`Error::WorkspacePath`] when `name` is not a single path component; [`Error::Io`] on any
    /// I/O error other than `NotFound`.
    pub fn read_file(directory: &Path, name: &str) -> Result<Option<Vec<u8>>> {
        validate_component(name)?;
        let path = directory.join(name);
        match std::fs::read(&path) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(Error::io(&path, error)),
        }
    }

    /// Ensures a writable selection root directory exists (`ops::selection::set_roots`).
    ///
    /// # Errors
    ///
    /// [`Error::Io`] when `writable` cannot be created.
    pub fn prepare_selection_root(writable: &Path) -> Result<()> {
        std::fs::create_dir_all(writable).map_err(|error| Error::io(writable, error))?;
        sweep_orphaned_selections(writable);
        Ok(())
    }

    /// Reads the first recorded kernel selection `(module, name)` from `read_only` roots in order
    /// followed by `writable`, returning `Ok(None)` when absent in all roots.
    ///
    /// # Errors
    ///
    /// [`Error::WorkspacePath`] when `module` or `name` is not a single path component;
    /// [`Error::Io`] when an existing selection file cannot be read.
    pub fn read_selection(
        read_only: &[PathBuf],
        writable: &Path,
        module: &str,
        name: &str,
    ) -> Result<Option<Vec<u8>>> {
        validate_component(module)?;
        validate_component(name)?;
        for root in read_only
            .iter()
            .map(PathBuf::as_path)
            .chain(std::iter::once(writable))
        {
            let path = root.join(module).join(name);
            match std::fs::read(&path) {
                Ok(choice) => return Ok(Some(choice)),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(Error::io(&path, error)),
            }
        }
        Ok(None)
    }

    /// Atomically publishes `proposal` as the kernel selection `(module, name)` under `writable`
    /// via fsynced temp file + `hard_link`, returning the first-published winner's bytes.
    ///
    /// # Errors
    ///
    /// [`Error::WorkspacePath`] when `module` or `name` is not a single path component;
    /// [`Error::Io`] when the selection cannot be created, linked, or read back.
    pub fn publish_selection(
        writable: &Path,
        module: &str,
        name: &str,
        proposal: &[u8],
    ) -> Result<Vec<u8>> {
        validate_component(module)?;
        validate_component(name)?;
        let directory = writable.join(module);
        std::fs::create_dir_all(&directory).map_err(|error| Error::io(&directory, error))?;
        let path = directory.join(name);
        let tag = seal::unique_tag().map_err(|error| Error::io(&path, error))?;
        let staged = directory.join(format!("{TEMPORARY}{tag}"));

        let staged_file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&staged)
            .map_err(|error| Error::io(&staged, error))?;
        // Hold an exclusive `flock` on the staged file for its entire lifetime so crash cleanup
        // can prove via non-blocking `try_lock` that no writer is active before removing orphans.
        if let Err(error) = staged_file.lock() {
            let _ = std::fs::remove_file(&staged);
            return Err(Error::io(&staged, error));
        }
        let mut staged_file = staged_file;
        let written = staged_file
            .write_all(proposal)
            .and_then(|()| staged_file.sync_all());
        let linked = written.and_then(|()| std::fs::hard_link(&staged, &path));
        let _ = std::fs::remove_file(&staged);
        let _ = staged_file.unlock();
        drop(staged_file);
        match linked {
            Ok(()) => {
                seal::sync_dir(&directory).map_err(|error| Error::io(&directory, error))?;
                Ok(proposal.to_vec())
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                std::fs::read(&path).map_err(|error| Error::io(&path, error))
            }
            Err(error) => Err(Error::io(&path, error)),
        }
    }

    /// The toolchain identities the first read-only root that records them was compiled with: what
    /// a host without a toolchain computes its keys against, so it finds the modules a release
    /// shipped.
    ///
    /// # Errors
    ///
    /// [`Error::Io`] when an existing `toolchain` record cannot be read; [`Error::Altered`] when
    /// it does not parse as JSON [`Toolchains`].
    pub fn toolchain(&self) -> Result<Option<Toolchains>> {
        for root in &self.read_only {
            let path = root.join(TOOLCHAIN);
            let text = match std::fs::read_to_string(&path) {
                Ok(text) => text,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                Err(error) => return Err(Error::io(&path, error)),
            };
            let parsed = serde_json::from_str::<Toolchains>(text.trim()).map_err(|error| {
                Error::altered(&path, format!("invalid toolchain record JSON: {error}"))
            })?;
            return Ok(Some(parsed));
        }
        Ok(None)
    }

    /// Records `toolchains` under an immutable per-identity file (`toolchains/<all>.json`) so
    /// multiple hosts sharing a writable root never overwrite one another, and publishes the
    /// root-level `toolchain` file via first-writer-wins hard link when absent for read-only
    /// release consumers.
    ///
    /// # Errors
    ///
    /// [`Error::Io`] when the record cannot be written.
    pub fn record_toolchain(&self, toolchains: &Toolchains) -> Result<()> {
        #[expect(
            clippy::expect_used,
            reason = "Toolchains contains only strings and always serializes"
        )]
        let bytes = serde_json::to_vec_pretty(toolchains).expect("toolchains serialize");
        let per_id_dir = self.writable.join(TOOLCHAINS);
        std::fs::create_dir_all(&per_id_dir).map_err(|error| Error::io(&per_id_dir, error))?;
        let per_id_name = if crate::cargo::is_safe_name(&toolchains.all) {
            format!("{}.json", toolchains.all)
        } else {
            format!("{}.json", crate::key::digest(toolchains.all.as_bytes()))
        };
        let per_id_path = per_id_dir.join(per_id_name);
        write_once_hard_link(&per_id_path, &bytes)?;

        // Populate root-level `toolchain` via first-writer-wins hard link so single-toolchain
        // release roots expose it to read-only consumers without multi-host clobbering.
        let root_path = self.writable.join(TOOLCHAIN);
        write_once_hard_link(&root_path, &bytes)
    }

    /// Holds the compilation of `key` for this process until the returned [`KeyLock`] drops,
    /// waiting for another process that holds it, so a key is compiled once whichever process asks
    /// first.
    ///
    /// # Errors
    ///
    /// [`Error::Io`] when the lock file cannot be created or locked.
    pub fn hold(&self, key: &Key) -> Result<KeyLock> {
        self.hold_cancellable(key, None)
    }

    /// As [`Self::hold`], stopping promptly with [`Error::Cancelled`] if `cancel` fires while
    /// waiting for another process (on this host or a remote host mounting a shared filesystem such
    /// as Lustre or NFS) to release `key`.
    ///
    /// Uses native blocking `flock(2)` rather than local-only `inotify` so cross-host lock
    /// releases wake immediately without polling.
    ///
    /// # Errors
    ///
    /// [`Error::Cancelled`] when `cancel` fires; [`Error::Io`] when the lock file cannot be
    /// created or locked.
    pub fn hold_cancellable(&self, key: &Key, cancel: Option<&Cancellation>) -> Result<KeyLock> {
        let locks_dir = self.writable.join(LOCKS);
        let path = locks_dir.join(key.as_str());

        loop {
            if cancel.is_some_and(Cancellation::is_cancelled) {
                return Err(Error::Cancelled);
            }

            let file = match open_lock_readonly(&path) {
                Ok(file) => file,
                // Another host/process unlinked the lock file between `create_new` and `open`.
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                Err(error) => return Err(Error::io(&path, error)),
            };
            let file = match cancel {
                None => {
                    file.lock().map_err(|error| Error::io(&path, error))?;
                    file
                }
                Some(cancel_token) => match lock_cancellable(file, cancel_token)
                    .map_err(|error| Error::io(&path, error))?
                {
                    Some(file) => file,
                    None => return Err(Error::Cancelled),
                },
            };

            // Re-verify that the locked fd still refers to the current directory entry so
            // unlinking on release never lets two holders run on different inodes.
            let fd_meta = file.metadata().map_err(|error| Error::io(&path, error))?;
            let same_inode = match std::fs::symlink_metadata(&path) {
                Ok(path_meta) => {
                    fd_meta.dev() == path_meta.dev() && fd_meta.ino() == path_meta.ino()
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
                Err(error) => {
                    let _ = file.unlock();
                    return Err(Error::io(&path, error));
                }
            };
            if !same_inode {
                let _ = file.unlock();
                continue;
            }
            sweep_key_staged(&self.writable, key.as_str());
            return Ok(KeyLock {
                path,
                lock_file: file,
            });
        }
    }

    /// A new temporary directory for a module of `key`, in the writable root.
    ///
    /// # Errors
    ///
    /// [`Error::Io`] when it cannot be created.
    pub fn stage(&self, key: &Key) -> Result<PathBuf> {
        let tag = seal::unique_tag().map_err(|error| Error::io(&self.writable, error))?;
        let staged = self
            .writable
            .join(format!("{TEMPORARY}{}-{tag}", key.as_str()));
        seal::remove_tree(&staged).map_err(|error| Error::io(&staged, error))?;
        std::fs::create_dir_all(&staged).map_err(|error| Error::io(&staged, error))?;
        Ok(staged)
    }

    /// The log a compile job of `key` writes.
    pub fn log(&self, key: &Key) -> PathBuf {
        self.writable
            .join(LOGS)
            .join(format!("{}.log", key.as_str()))
    }

    /// Publishes the module a job wrote into `staged` as the module of `key`, with `record`:
    /// the record is written, the directory sealed under the root's key and every file synced,
    /// and the directory renamed into place in one step. A module another process published
    /// first, of this host or of any host that mounts the root, is kept, and `staged` removed; a
    /// directory at the module's place that is no module (one that does not verify under the
    /// root's key, or that holds no record) is removed first. The caller holds the key
    /// ([`Self::hold`]) and every writer of `staged` ended.
    ///
    /// # Errors
    ///
    /// [`Error::Altered`] when `staged` holds anything but regular files and directories (a named
    /// pipe, a socket, a device, a symbolic link, a hard link); [`Error::Io`] when a file cannot
    /// be written, synced or renamed.
    pub fn publish(&self, key: &Key, staged: &Path, record: &BuildRecord) -> Result<PathBuf> {
        let place = self.writable.join(key.as_str());

        #[expect(
            clippy::expect_used,
            reason = "a record of strings and a JSON value always serializes"
        )]
        let text = serde_json::to_vec_pretty(record).expect("a record serializes");
        let committed = staged.join(COMMITTED);
        std::fs::write(&committed, text).map_err(|error| Error::io(&committed, error))?;
        seal::seal_tree(staged, &context(key), &self.key)?;
        sync_tree(staged)?;

        if place.join(COMMITTED).is_file()
            && seal::verify_tree(&place, &context(key), ArtifactVerification::Key(&self.key))
                .is_ok()
        {
            seal::remove_tree(staged).map_err(|error| Error::io(staged, error))?;
            return Ok(place);
        }
        if std::fs::symlink_metadata(&place).is_ok() {
            // No module, and in the way of one: moved aside in one step under a globally unique
            // name so another host sharing NFS never collides, then removed.
            let tag = seal::unique_tag().map_err(|error| Error::io(&place, error))?;
            let aside = self
                .writable
                .join(format!("{TEMPORARY}{}-{tag}-replaced", key.as_str()));
            seal::remove_tree(&aside).map_err(|error| Error::io(&aside, error))?;
            match std::fs::rename(&place, &aside) {
                Ok(()) => {
                    seal::remove_tree(&aside).map_err(|error| Error::io(&aside, error))?;
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(Error::io(&place, error)),
            }
        }
        if let Err(error) = std::fs::rename(staged, &place) {
            // Another host on shared NFS without cross-host flock may have published a valid
            // module for the same key first: verify and keep the winner idempotently.
            if place.join(COMMITTED).is_file()
                && seal::verify_tree(&place, &context(key), ArtifactVerification::Key(&self.key))
                    .is_ok()
            {
                let _ = seal::remove_tree(staged);
                return Ok(place);
            }
            return Err(Error::io(&place, error));
        }
        seal::sync_dir(&self.writable).map_err(|error| Error::io(&self.writable, error))?;
        Ok(place)
    }
}

/// Whether `name` is a single safe path component (no separators, traversal, or NUL).
fn is_single_component(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains('\0')
}

fn validate_component(name: &str) -> Result<()> {
    if !is_single_component(name) {
        return Err(Error::WorkspacePath {
            path: name.to_owned(),
            reason: "must be a single path component".to_owned(),
        });
    }
    Ok(())
}

/// What a module's seal is bound to: its key, so a module renamed to another key's place is no
/// module of that key.
fn context(key: &Key) -> String {
    format!("compiled module {}", key.as_str())
}

/// Writes `bytes` to `path` via an fsynced staged file and first-writer-wins `hard_link`.
fn write_once_hard_link(path: &Path, bytes: &[u8]) -> Result<()> {
    if path.is_file() {
        return Ok(());
    }
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("record");
    let tag = seal::unique_tag().map_err(|error| Error::io(path, error))?;
    let staged = parent.join(format!(".{file_name}.{tag}"));
    let written = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&staged)
        .and_then(|mut file| file.write_all(bytes).and_then(|()| file.sync_all()));
    let linked = written.and_then(|()| std::fs::hard_link(&staged, path));
    let _ = std::fs::remove_file(&staged);
    match linked {
        Ok(()) => seal::sync_dir(parent).map_err(|error| Error::io(parent, error)),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
        Err(error) => Err(Error::io(path, error)),
    }
}

/// Opens `path` read-only for non-intrusive `flock` probing, creating it once via `create_new`
/// only when missing so failed probes close an `O_RDONLY` fd and do not emit `IN_CLOSE_WRITE`.
fn open_lock_readonly(path: &Path) -> std::io::Result<File> {
    match File::open(path) {
        Ok(file) => Ok(file),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            match OpenOptions::new().write(true).create_new(true).open(path) {
                Ok(_) => {}
                Err(create_err) if create_err.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(create_err) => return Err(create_err),
            }
            File::open(path)
        }
        Err(error) => Err(error),
    }
}

/// Shared handoff between a caller polling `cancel` and the worker thread executing blocking
/// `flock(2)`.
enum LockWait {
    Pending,
    Acquired(std::io::Result<File>),
    Cancelled,
}

/// Acquires an exclusive `flock(2)` on `file` while remaining promptly cancellable via `cancel`.
///
/// The uncontended fast path uses `try_lock()` without spawning a thread. When contended, a
/// helper thread executes native blocking `flock(2)` — which works natively across hosts on
/// distributed filesystems (Lustre, NFS) as well as local filesystems without polling or
/// local-only `inotify` — and wakes the caller via an `eventfd` polled alongside
/// `cancel.poll_fd()`. If `cancel` fires first, the caller returns `Ok(None)` immediately and
/// marks the handoff cancelled so the helper unlocks and drops `file` as soon as `flock` returns.
fn lock_cancellable(file: File, cancel: &Cancellation) -> std::io::Result<Option<File>> {
    if cancel.is_cancelled() {
        return Ok(None);
    }
    match file.try_lock() {
        Ok(()) => return Ok(Some(file)),
        Err(std::fs::TryLockError::WouldBlock) => {}
        Err(std::fs::TryLockError::Error(error)) => return Err(error),
    }

    // SAFETY: `eventfd` creates a fresh non-blocking close-on-exec notification descriptor.
    let raw = unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) };
    if raw < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `raw` is exclusively owned here.
    let done = Arc::new(unsafe { OwnedFd::from_raw_fd(raw) });
    let state = Arc::new(Mutex::new(LockWait::Pending));

    let waiter_done = Arc::clone(&done);
    let waiter_state = Arc::clone(&state);
    std::thread::Builder::new()
        .name("builder-lock-wait".to_owned())
        .spawn(move || {
            let result = file.lock().map(|()| file);
            let mut guard = service::lock(&waiter_state);
            match *guard {
                LockWait::Cancelled => {
                    if let Ok(locked) = result {
                        let _ = locked.unlock();
                    }
                    return;
                }
                LockWait::Pending | LockWait::Acquired(_) => {
                    *guard = LockWait::Acquired(result);
                }
            }
            drop(guard);
            let one = 1_u64.to_ne_bytes();
            // SAFETY: `waiter_done` is a live eventfd and `one` is an 8-byte buffer.
            let _ = unsafe { libc::write(waiter_done.as_raw_fd(), one.as_ptr().cast(), one.len()) };
        })?;

    let mut fds = [
        libc::pollfd {
            fd: done.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        },
        cancel.poll_fd(),
    ];
    loop {
        if cancel.is_cancelled() {
            let mut guard = service::lock(&state);
            if let LockWait::Acquired(Ok(locked)) =
                std::mem::replace(&mut *guard, LockWait::Cancelled)
            {
                let _ = locked.unlock();
            }
            return Ok(None);
        }
        // SAFETY: `fds` holds two valid open descriptors for the duration of `poll`.
        let rc = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, -1) };
        if rc < 0 {
            let error = std::io::Error::last_os_error();
            if error.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            let mut guard = service::lock(&state);
            if let LockWait::Acquired(Ok(locked)) =
                std::mem::replace(&mut *guard, LockWait::Cancelled)
            {
                let _ = locked.unlock();
            }
            return Err(error);
        }
        let mut guard = service::lock(&state);
        if cancel.is_cancelled() {
            if let LockWait::Acquired(Ok(locked)) =
                std::mem::replace(&mut *guard, LockWait::Cancelled)
            {
                let _ = locked.unlock();
            }
            return Ok(None);
        }
        if let LockWait::Acquired(result) = std::mem::replace(&mut *guard, LockWait::Pending) {
            return result.map(Some);
        }
    }
}

/// Removes orphaned `.staged-<key>-*` entries for `key_hex` while the caller exclusively holds
/// `.locks/<key_hex>`.
fn sweep_key_staged(writable: &Path, key_hex: &str) {
    let prefix = format!("{TEMPORARY}{key_hex}-");
    let Ok(entries) = std::fs::read_dir(writable) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        if name.to_str().is_some_and(|text| text.starts_with(&prefix)) {
            let _ = seal::remove_tree(&entry.path());
        }
    }
}

/// Removes orphaned `.staged-*` directories and selection temp files whose owning `flock` is no
/// longer held by any live process (no mtime heuristic, so long-running builds are never touched).
fn sweep_orphaned_staged(writable: &Path) {
    let locks_dir = writable.join(LOCKS);
    if let Ok(entries) = std::fs::read_dir(&locks_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(key_hex) = name.to_str() else {
                continue;
            };
            if Key::parse(key_hex).is_err() {
                continue;
            }
            let lock_path = entry.path();
            let Ok(lock_file) = File::open(&lock_path) else {
                continue;
            };
            if lock_file.try_lock().is_err() {
                continue;
            }
            let same_inode = lock_file
                .metadata()
                .ok()
                .zip(std::fs::symlink_metadata(&lock_path).ok())
                .is_some_and(|(a, b)| a.dev() == b.dev() && a.ino() == b.ino());
            if same_inode {
                sweep_key_staged(writable, key_hex);
                let _ = std::fs::remove_file(&lock_path);
            }
            let _ = lock_file.unlock();
        }
    }
    sweep_orphaned_selections(&writable.join(SELECTIONS));
}

/// Removes orphaned `selections/<module>/.staged-*` files whose `flock` is no longer held.
fn sweep_orphaned_selections(selections_root: &Path) {
    let Ok(modules) = std::fs::read_dir(selections_root) else {
        return;
    };
    for module in modules.flatten() {
        let Ok(entries) = std::fs::read_dir(module.path()) else {
            continue;
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            if !name
                .to_str()
                .is_some_and(|text| text.starts_with(TEMPORARY))
            {
                continue;
            }
            let path = entry.path();
            let Ok(file) = File::open(&path) else {
                continue;
            };
            if file.try_lock().is_ok() {
                let _ = std::fs::remove_file(&path);
                let _ = file.unlock();
            }
        }
    }
}

/// Syncs every file under `directory` and the directory itself: a sealed directory, which holds
/// only regular files and directories.
fn sync_tree(directory: &Path) -> Result<()> {
    for entry in std::fs::read_dir(directory).map_err(|error| Error::io(directory, error))? {
        let path = entry.map_err(|error| Error::io(directory, error))?.path();
        if path.is_dir() {
            sync_tree(&path)?;
        } else {
            File::open(&path)
                .and_then(|file| file.sync_all())
                .map_err(|error| Error::io(&path, error))?;
        }
    }
    File::open(directory)
        .and_then(|file| file.sync_all())
        .map_err(|error| Error::io(directory, error))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record() -> BuildRecord {
        BuildRecord {
            source: "triton norm.kernel".to_owned(),
            constants: serde_json::json!({"BLOCK": 128}),
            target: "sm_100a".to_owned(),
            device: "NVIDIA GB200".to_owned(),
            toolchain: "t".to_owned(),
        }
    }

    fn key(digit: char) -> Key {
        Key::parse(&digit.to_string().repeat(64)).unwrap()
    }

    #[test]
    fn a_published_module_is_found_and_a_staged_one_is_not() {
        let root = tempfile::tempdir().unwrap();
        let cache = Cache::new(Vec::new(), root.path().to_owned()).unwrap();

        let staged = cache.stage(&key('a')).unwrap();
        std::fs::write(staged.join("module.cubin"), b"cubin").unwrap();
        assert_eq!(cache.find(&key('a')), None);

        let place = cache.publish(&key('a'), &staged, &record()).unwrap();
        assert_eq!(cache.find(&key('a')), Some(place.clone()));
        assert_eq!(std::fs::read(place.join("module.cubin")).unwrap(), b"cubin");
        assert!(!staged.exists());
    }

    #[test]
    fn a_read_only_root_is_searched_first_and_its_toolchain_read() {
        let shipped = tempfile::tempdir().unwrap();
        let local = tempfile::tempdir().unwrap();

        let release = Cache::new(Vec::new(), shipped.path().to_owned()).unwrap();
        let staged = release.stage(&key('b')).unwrap();
        let shipped_place = release.publish(&key('b'), &staged, &record()).unwrap();
        let recorded = Toolchains {
            all: "t".to_owned(),
            triton: Some("t-triton".to_owned()),
            cute_dsl: Some("t-cute".to_owned()),
            cuda: Some("t-cuda".to_owned()),
        };
        release.record_toolchain(&recorded).unwrap();

        let cache = Cache::new(vec![shipped.path().to_owned()], local.path().to_owned()).unwrap();
        assert_eq!(cache.find(&key('b')), Some(shipped_place));
        assert_eq!(cache.toolchain().unwrap(), Some(recorded));
        assert_eq!(cache.find(&key('c')), None);
    }

    #[test]
    fn toolchain_propagates_malformed_json_instead_of_swallowing() {
        let shipped = tempfile::tempdir().unwrap();
        let local = tempfile::tempdir().unwrap();
        std::fs::write(shipped.path().join(TOOLCHAIN), "{not valid json").unwrap();

        let cache = Cache::new(vec![shipped.path().to_owned()], local.path().to_owned()).unwrap();
        let err = cache.toolchain().unwrap_err();
        assert!(matches!(err, Error::Altered { .. }), "got {err:?}");
    }

    #[test]
    fn hold_cancellable_unlinks_lock_on_drop_and_respects_cancellation() {
        let root = tempfile::tempdir().unwrap();
        let cache = Cache::new(Vec::new(), root.path().to_owned()).unwrap();
        let k = key('e');

        let guard = cache.hold(&k).unwrap();
        let lock_path = root.path().join(LOCKS).join(k.as_str());
        assert!(lock_path.exists());

        // While held, another caller waiting with cancellation stops promptly when cancelled.
        let (cancel, token) = crate::child::Cancel::new().unwrap();
        let waiter_cache = cache.clone();
        let waiter_key = k.clone();
        let waiter =
            std::thread::spawn(move || waiter_cache.hold_cancellable(&waiter_key, Some(&token)));
        std::thread::sleep(std::time::Duration::from_millis(20));
        cancel.cancel();
        let err = waiter.join().unwrap().unwrap_err();
        assert!(matches!(err, Error::Cancelled), "got {err:?}");

        // Dropping the guard unlinks the lock file so `.locks/` does not grow unboundedly.
        drop(guard);
        assert!(!lock_path.exists());

        // A subsequent caller acquires cleanly on a fresh inode (confirming the cancelled waiter
        // thread unlocked cleanly without leaking or deadlocking).
        let second = cache.hold(&k).unwrap();
        drop(second);
        assert!(!lock_path.exists());
    }

    #[test]
    fn hold_cancellable_wakes_and_acquires_via_blocking_flock_when_holder_drops() {
        let root = tempfile::tempdir().unwrap();
        let cache = Cache::new(Vec::new(), root.path().to_owned()).unwrap();
        let k = key('9');
        let guard = cache.hold(&k).unwrap();

        let (_cancel, token) = crate::child::Cancel::new().unwrap();
        let waiter_cache = Cache::new(Vec::new(), root.path().to_owned()).unwrap();
        let waiter_key = k.clone();
        let (started_tx, started_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let waiter = std::thread::spawn(move || {
            started_tx.send(()).unwrap();
            waiter_cache.hold_cancellable(&waiter_key, Some(&token))
        });

        started_rx.recv().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        drop(guard);

        let acquired = waiter
            .join()
            .unwrap()
            .expect("contended hold_cancellable must acquire promptly once holder drops");
        drop(acquired);
        assert!(!root.path().join(LOCKS).join(k.as_str()).exists());
    }

    #[test]
    fn orphan_sweep_keeps_actively_locked_staged_dirs_and_removes_unlocked_orphans() {
        let root = tempfile::tempdir().unwrap();
        let cache = Cache::new(Vec::new(), root.path().to_owned()).unwrap();
        let active_key = key('f');
        let orphan_key = key('1');

        // Active build holds its key lock while staging.
        let active_guard = cache.hold(&active_key).unwrap();
        let active_staged = cache.stage(&active_key).unwrap();

        // Orphaned build left behind an unlocked lock file and staged dir (simulating crash).
        let orphan_lock = root.path().join(LOCKS).join(orphan_key.as_str());
        std::fs::write(&orphan_lock, b"").unwrap();
        let orphan_staged = cache.stage(&orphan_key).unwrap();

        // Opening a fresh Cache instance sweeps only the unlocked orphan, leaving the active build.
        let _second = Cache::new(Vec::new(), root.path().to_owned()).unwrap();
        assert!(
            active_staged.exists(),
            "active locked staged dir must survive"
        );
        assert!(
            !orphan_staged.exists(),
            "unlocked orphan staged dir must be swept"
        );
        assert!(
            !orphan_lock.exists(),
            "unlocked orphan lock file must be swept"
        );

        drop(active_guard);
        let _ = seal::remove_tree(&active_staged);
    }

    #[test]
    fn a_second_publication_keeps_the_first_module() {
        let root = tempfile::tempdir().unwrap();
        let cache = Cache::new(Vec::new(), root.path().to_owned()).unwrap();

        let first = cache.stage(&key('d')).unwrap();
        std::fs::write(first.join("module.cubin"), b"first").unwrap();
        let place = cache.publish(&key('d'), &first, &record()).unwrap();

        let second = cache.stage(&key('d')).unwrap();
        std::fs::write(second.join("module.cubin"), b"second").unwrap();
        assert_eq!(cache.publish(&key('d'), &second, &record()).unwrap(), place);
        assert_eq!(std::fs::read(place.join("module.cubin")).unwrap(), b"first");
        assert!(!second.exists());
    }

    #[test]
    fn verified_file_and_selection_helpers_enforce_single_component_and_first_writer_wins() {
        let ro = tempfile::tempdir().unwrap();
        let rw = tempfile::tempdir().unwrap();
        Cache::prepare_selection_root(rw.path()).unwrap();

        assert!(!Cache::has_file(rw.path(), "metadata.json"));
        assert_eq!(Cache::read_file(rw.path(), "metadata.json").unwrap(), None);
        assert!(Cache::read_file(rw.path(), "../escape").is_err());

        std::fs::write(rw.path().join("metadata.json"), b"{}").unwrap();
        assert!(Cache::has_file(rw.path(), "metadata.json"));
        assert_eq!(
            Cache::read_file(rw.path(), "metadata.json").unwrap(),
            Some(b"{}".to_vec())
        );

        let ro_roots = vec![ro.path().to_owned()];
        assert_eq!(
            Cache::read_selection(&ro_roots, rw.path(), "modkey", "0102").unwrap(),
            None
        );
        assert_eq!(
            Cache::publish_selection(rw.path(), "modkey", "0102", b"first").unwrap(),
            b"first"
        );
        // Second publisher keeps the first-written choice.
        assert_eq!(
            Cache::publish_selection(rw.path(), "modkey", "0102", b"second").unwrap(),
            b"first"
        );
        assert_eq!(
            Cache::read_selection(&ro_roots, rw.path(), "modkey", "0102").unwrap(),
            Some(b"first".to_vec())
        );
        // Read-only root takes precedence over writable root.
        Cache::publish_selection(ro.path(), "modkey", "0102", b"shipped").unwrap();
        assert_eq!(
            Cache::read_selection(&ro_roots, rw.path(), "modkey", "0102").unwrap(),
            Some(b"shipped".to_vec())
        );
    }
}
