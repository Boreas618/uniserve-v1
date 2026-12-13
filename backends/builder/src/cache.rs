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

use std::fs::File;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use serde::{Deserialize, Serialize};

use crate::key::{Key, Toolchains};
use crate::seal::{self, ArtifactVerification, MacKey};
use crate::{Error, Result};

/// The record that makes a module directory a committed module.
pub const COMMITTED: &str = ".committed";

/// The file a root records the toolchain identity its modules were compiled with in, which a
/// host without a toolchain computes its keys against ([`Cache::toolchain`]).
pub const TOOLCHAIN: &str = "toolchain";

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

/// Age after which an orphaned `.staged-*` directory left by a crashed build is swept on startup.
const STALE_STAGED_AGE: Duration = Duration::from_secs(60 * 60);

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
        sweep_stale_staged(&writable);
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
        std::fs::create_dir_all(writable).map_err(|error| Error::io(writable, error))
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
        let staged = directory.join(format!("{TEMPORARY}{}", seal::unique_tag()));

        let written = File::create(&staged).and_then(|mut file| {
            file.write_all(proposal)?;
            file.sync_all()
        });
        let linked = written.and_then(|()| std::fs::hard_link(&staged, &path));
        let _ = std::fs::remove_file(&staged);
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
    pub fn toolchain(&self) -> Option<Toolchains> {
        self.read_only.iter().find_map(|root| {
            let text = std::fs::read_to_string(root.join(TOOLCHAIN)).ok()?;
            serde_json::from_str::<Toolchains>(text.trim()).ok()
        })
    }

    /// Records `toolchains` as the toolchain identities the writable root's modules are compiled
    /// with, for a host that mounts this root read-only.
    ///
    /// # Errors
    ///
    /// [`Error::Io`] when the record cannot be written.
    pub fn record_toolchain(&self, toolchains: &Toolchains) -> Result<()> {
        let path = self.writable.join(TOOLCHAIN);
        #[expect(
            clippy::expect_used,
            reason = "Toolchains contains only strings and always serializes"
        )]
        let bytes = serde_json::to_vec_pretty(toolchains).expect("toolchains serialize");
        // Skip rewriting when the on-disk record already matches to avoid unnecessary shared-FS churn.
        if std::fs::read(&path).is_ok_and(|existing| existing == bytes) {
            return Ok(());
        }
        let staged = self
            .writable
            .join(format!(".{TOOLCHAIN}.{}", seal::unique_tag()));
        let written = File::create(&staged)
            .and_then(|mut file| file.write_all(&bytes).and_then(|()| file.sync_all()))
            .and_then(|()| std::fs::rename(&staged, &path))
            .and_then(|()| seal::sync_dir(&self.writable));
        if let Err(error) = written {
            let _ = std::fs::remove_file(&staged);
            return Err(Error::io(&path, error));
        }
        Ok(())
    }

    /// Holds the compilation of `key` for this process until the guard drops, waiting for
    /// another process that holds it, so a key is compiled once whichever process asks first.
    ///
    /// # Errors
    ///
    /// [`Error::Io`] when the lock file cannot be created or locked.
    pub fn hold(&self, key: &Key) -> Result<File> {
        let path = self.writable.join(LOCKS).join(key.as_str());
        let file = File::create(&path).map_err(|error| Error::io(&path, error))?;
        file.lock().map_err(|error| Error::io(&path, error))?;
        Ok(file)
    }

    /// A new temporary directory for a module of `key`, in the writable root.
    ///
    /// # Errors
    ///
    /// [`Error::Io`] when it cannot be created.
    pub fn stage(&self, key: &Key) -> Result<PathBuf> {
        let staged = self.writable.join(format!(
            "{TEMPORARY}{}-{}",
            key.as_str(),
            seal::unique_tag()
        ));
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
            let aside = self.writable.join(format!(
                "{TEMPORARY}{}-{}-replaced",
                key.as_str(),
                seal::unique_tag()
            ));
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

/// Best-effort cleanup of orphaned `.staged-*` directories left behind by crashed compile jobs
/// older than [`STALE_STAGED_AGE`].
fn sweep_stale_staged(writable: &Path) {
    let Ok(entries) = std::fs::read_dir(writable) else {
        return;
    };
    let now = SystemTime::now();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if !name.starts_with(TEMPORARY) {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        let stale = meta
            .modified()
            .ok()
            .and_then(|modified| now.duration_since(modified).ok())
            .is_some_and(|age| age >= STALE_STAGED_AGE);
        if stale {
            let _ = seal::remove_tree(&path);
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
        assert_eq!(cache.toolchain(), Some(recorded));
        assert_eq!(cache.find(&key('c')), None);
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
