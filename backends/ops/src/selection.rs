//! Kernel selections: the one choice every rank makes for a problem a native module solves
//! with one of several equivalent kernels.
//!
//! A library such as cuBLASLt offers several algorithms for one product, and which is fastest is
//! found only by running them. Measured on each rank and in each process, the choice would follow
//! the timing noise of that run: the ranks of one group would run different algorithms behind
//! one collective, each waiting for the slowest, and two processes of one build would compute
//! with different numerics. A selection is therefore decided once and shared: a module that meets
//! a problem asks the table first ([`find`]), measures its candidates only when no choice is
//! recorded, and proposes its fastest ([`agree`]); the first proposal recorded for a problem is
//! the choice, and every later proposal, by any rank, thread or process, is answered with it.
//! This is the tuned-configuration practice of vLLM, SGLang and TensorRT's timing cache: a choice
//! measured on one device and applied to every device of the model, keyed by what it was measured
//! for. The ranks of one group are devices of one model running the same problem, so the rank
//! that measures first measures for all of them.
//!
//! **Where a choice lives.** A choice is keyed by the module that asked (its compile key, which
//! names its sources, constants, toolchain, GPU target and device model) and the module's own
//! bytes of the problem, and kept in this process's table and, once the engine's start set the
//! roots ([`set_roots`]), in a file of the compile cache's selection directory
//! (`builder::Cache::selection_roots`): `<root>/<module key>/<problem in hexadecimal>`, holding
//! the choice's bytes. A file is published by linking a complete one into place, which fails when
//! another process linked first, so the first file published is the one every process reads.
//! Every process of the host, and every later epoch of the deployment, reads the same choice, and
//! a read-only root shipped with a release's modules carries the choices measured for them.
//! Processes share choices only through a root they share, so the ranks of one group held by
//! several processes, on several hosts, start only once every process proved it records in one
//! directory (the engine's rank load).
//!
//! **Lifetime.** The table lives as long as the process, and its files as long as the cache: a
//! module unloaded and loaded again finds what it chose before. Nothing in the table is removed.
//!
//! **The module's side.** A native module that selects exports `hlse_selection`, which the
//! loader calls once per load with the [`Table`] of the module's key; the module keeps
//! the pointer, which stays valid for the life of the process. Both functions are host work and
//! may be called while the module's stream is capturing. A choice is opaque bytes to the table:
//! the module states what it means and checks that a choice it reads still fits its problem.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

use crate::abi::{self, MESSAGE};
use crate::kernel::{Entry, Image};
use crate::{Error, Result};

/// The C entry a native module that selects exports:
/// `int32_t hlse_selections(const hlse_selection_table* table, void* stream)`, called once
/// per load with the table of the module's key and no stream.
pub(crate) const SELECTION_ENTRY: &str = "hlse_selections";

/// The table of a module's choices, as the module sees it, declared to the modules as
/// `hlse_selection_table`.
///
/// The functions take the problem's bytes, the choice's size and a buffer of
/// `choice_bytes` bytes, and `error`, a buffer of `HLSE_MESSAGE` bytes the message of a
/// failure is written to.
#[repr(C)]
#[derive(abi::Layout)]
pub struct Table {
    /// What the functions below take as their first argument.
    pub handle: *const c_void,
    /// Writes the recorded choice of the problem into `choice` and returns 1, or returns 0 when
    /// none is recorded; -1 when the record cannot be read or holds another size.
    pub find: unsafe extern "C" fn(
        handle: *const c_void,
        problem: *const u8,
        problem_bytes: i64,
        choice: *mut u8,
        choice_bytes: i64,
        error: *mut c_char,
    ) -> i32,
    /// Proposes `choice` for the problem and overwrites it with the choice recorded for it: the
    /// first proposal recorded, this one or another's. Returns 0, or -1 when the choice cannot
    /// be recorded or read.
    pub agree: unsafe extern "C" fn(
        handle: *const c_void,
        problem: *const u8,
        problem_bytes: i64,
        choice: *mut u8,
        choice_bytes: i64,
        error: *mut c_char,
    ) -> i32,
}

// SAFETY: `handle` points at a module key the process never frees ([`bind`]); the functions read
// it only.
unsafe impl Send for Table {}
// SAFETY: as above; the table itself is never written after it is made.
unsafe impl Sync for Table {}

/// The directories choices are read from and recorded in ([`set_roots`]).
struct Roots {
    /// Searched first, in their order, and never written.
    read_only: Vec<PathBuf>,
    /// Searched last; where a new choice is recorded.
    writable: PathBuf,
}

/// The roots of the process, set once by the engine's start; a process with none (a tool, a
/// test) keeps its choices in memory alone.
static ROOTS: OnceLock<Roots> = OnceLock::new();

/// Choices by `(module key, on-disk problem filename)`.
type Chosen = HashMap<(String, String), Vec<u8>>;

/// The choices this process read or recorded. Never held across disk I/O so concurrent callers
/// never serialize behind filesystem reads or `sync_all`.
static CHOSEN: Mutex<Option<Chosen>> = Mutex::new(None);

/// Active quiescent-window scopes that forbid synchronous filesystem I/O during [`find`] and
/// [`agree`]. While non-zero, misses stay in memory and new proposals queue in [`PENDING_PUBLISH`]
/// for off-window persistence via [`flush_deferred_publishes`].
static DEFER_DISK_IO: AtomicUsize = AtomicUsize::new(0);

/// Proposals recorded while [`DEFER_DISK_IO`] was non-zero, keyed by `(module, problem_name)` so
/// duplicate proposals across sibling ranks coalesce before off-window persistence.
static PENDING_PUBLISH: Mutex<Option<Chosen>> = Mutex::new(None);

/// Process-lifetime module selection tables keyed by module name alongside their heap-pinned
/// C-string key (so `Table::handle` stays valid without `Box::leak`).
type ModuleTables = HashMap<String, (Box<CStr>, Box<Table>)>;

/// The table handed to the modules of each key: made once per key and kept for the process's
/// life, so a module may hold the pointer across every load of its library.
static TABLES: Mutex<Option<ModuleTables>> = Mutex::new(None);

/// RAII guard returned by [`defer_disk_io`] that keeps [`find`] and [`agree`] strictly in-memory
/// until dropped (for example across a cluster-wide quiescent serving window).
pub struct DeferredDiskIo {
    _private: (),
}

impl Drop for DeferredDiskIo {
    fn drop(&mut self) {
        DEFER_DISK_IO.fetch_sub(1, Ordering::Release);
    }
}

/// Defers all kernel-selection filesystem I/O (`read_selection` / `publish_selection`) for the
/// lifetime of the returned guard.
///
/// While active, [`find`] serves only from in-memory [`CHOSEN`] and [`agree`] records new
/// proposals into [`CHOSEN`] + an in-memory flush queue so parked serving workers never stall
/// behind shared-filesystem metadata locks or `fsync`. Call [`preload_bound_modules`] before
/// entering the guard and [`flush_deferred_publishes`] after dropping it.
#[must_use]
pub fn defer_disk_io() -> DeferredDiskIo {
    DEFER_DISK_IO.fetch_add(1, Ordering::AcqRel);
    DeferredDiskIo { _private: () }
}

/// Whether synchronous selection disk I/O is currently deferred by an active [`DeferredDiskIo`].
fn disk_io_deferred() -> bool {
    DEFER_DISK_IO.load(Ordering::Acquire) > 0
}

/// Sets the roots choices are read from and recorded in, `builder::Cache::selection_roots`: the
/// engine's start sets them before it loads a module. A process sets them once; a later call
/// keeps the first.
///
/// # Errors
///
/// [`Error::Metadata`] when the writable root cannot be created.
pub fn set_roots((read_only, writable): (Vec<PathBuf>, PathBuf)) -> Result<()> {
    if let Some(existing) = ROOTS.get() {
        if existing.read_only == read_only && existing.writable == writable {
            return Ok(());
        }
        return Err(Error::Metadata(format!(
            "kernel selection roots already configured as {:?} / {}, cannot reconfigure to {:?} / {}",
            existing.read_only,
            existing.writable.display(),
            read_only,
            writable.display()
        )));
    }
    builder::Cache::prepare_selection_root(&writable)
        .map_err(|error| Error::Metadata(format!("kernel selection {error}")))?;
    if let Err(rejected) = ROOTS.set(Roots {
        read_only,
        writable,
    }) && let Some(existing) = ROOTS.get()
        && (existing.read_only != rejected.read_only || existing.writable != rejected.writable)
    {
        return Err(Error::Metadata(format!(
            "kernel selection roots concurrently configured as {:?} / {}, conflicting with {:?} / {}",
            existing.read_only,
            existing.writable.display(),
            rejected.read_only,
            rejected.writable.display()
        )));
    }
    Ok(())
}

/// The roots this process reads and records choices in, as [`set_roots`] set them: the read-only
/// roots in their order and the writable root; `None` when none were set, so choices stay in
/// this process's memory. Processes agree a choice only through roots they share, which a rank
/// group spanning processes checks at its start.
pub fn roots() -> Option<(&'static [PathBuf], &'static Path)> {
    ROOTS
        .get()
        .map(|roots| (roots.read_only.as_slice(), roots.writable.as_path()))
}

/// The choice recorded for `problem` of the module `module`, `None` when none is.
///
/// # Errors
///
/// [`Error::Metadata`] when `module` is not a valid single path component, or when a record exists
/// and cannot be read.
pub fn find(module: &str, problem: &[u8]) -> Result<Option<Vec<u8>>> {
    validate_module(module)?;
    let name = problem_name(problem);
    let key = (module.to_owned(), name);
    if let Some(choice) = cached(&key) {
        return Ok(Some(choice));
    }
    if disk_io_deferred() {
        return Ok(None);
    }
    let Some(found) = read_from_roots_by_name(module, &key.1)? else {
        return Ok(None);
    };
    Ok(Some(insert_or_get(key, found)))
}

/// Proposes `proposal` for `problem` of the module `module` and returns the choice: the first
/// proposal recorded for it, in this process or, through the roots' files, in any.
///
/// # Errors
///
/// [`Error::Metadata`] when `module` is not a valid single path component, or when the choice
/// cannot be recorded or read.
pub fn agree(module: &str, problem: &[u8], proposal: &[u8]) -> Result<Vec<u8>> {
    validate_module(module)?;
    let name = problem_name(problem);
    let key = (module.to_owned(), name);
    if let Some(choice) = cached(&key) {
        return Ok(choice);
    }
    if disk_io_deferred() {
        let chosen = insert_or_get(key.clone(), proposal.to_vec());
        if ROOTS.get().is_some() {
            queue_deferred_publish(key, chosen.clone());
        }
        return Ok(chosen);
    }
    if let Some(found) = read_from_roots_by_name(module, &key.1)? {
        return Ok(insert_or_get(key, found));
    }

    let choice = match ROOTS.get() {
        Some(roots) => publish_by_name(&roots.writable, module, &key.1, proposal)?,
        None => proposal.to_vec(),
    };
    Ok(insert_or_get(key, choice))
}

/// Sorted list of module keys currently bound in [`TABLES`].
pub fn bound_modules() -> Vec<String> {
    let tables = TABLES.lock().unwrap_or_else(PoisonError::into_inner);
    let mut modules: Vec<String> = tables
        .as_ref()
        .map(|map| map.keys().cloned().collect())
        .unwrap_or_default();
    modules.sort();
    modules
}

/// Preloads already-published selection files for every module in `modules` from the configured
/// selection roots into in-memory [`CHOSEN`], skipping keys already cached, and returns the count
/// of newly loaded entries.
///
/// Call this strictly outside any quiescent serving window so [`defer_disk_io`] windows see warm
/// selections from peer hosts or earlier epochs without touching the filesystem.
///
/// # Errors
///
/// [`Error::Metadata`] when an existing selection directory or file cannot be read.
pub fn preload_modules(modules: &[String]) -> Result<usize> {
    let Some(roots) = ROOTS.get() else {
        return Ok(0);
    };
    preload_modules_from_roots(modules, &roots.read_only, &roots.writable)
}

/// Preloads already-published selection files for every currently bound selecting module from the
/// configured selection roots into in-memory [`CHOSEN`], skipping keys already cached.
///
/// Call this strictly outside any quiescent serving window so [`defer_disk_io`] windows see warm
/// selections from peer hosts or earlier epochs without touching the filesystem.
///
/// # Errors
///
/// [`Error::Metadata`] when an existing selection directory or file cannot be read.
pub fn preload_bound_modules() -> Result<()> {
    preload_modules(&bound_modules()).map(|_| ())
}

/// Returns a deterministic sorted snapshot of all in-memory [`CHOSEN`] entries belonging to any
/// module in `modules`, without performing any disk I/O.
///
/// Used by multi-host sanitizer leaders sharing a selection root to broadcast preloaded choices
/// to peer members over TCP so members avoid redundant shared-filesystem metadata walks.
pub fn snapshot_modules(modules: &[String]) -> Vec<(String, String, Vec<u8>)> {
    if modules.is_empty() {
        return Vec::new();
    }
    let wanted: BTreeSet<&str> = modules.iter().map(String::as_str).collect();
    let chosen = CHOSEN.lock().unwrap_or_else(PoisonError::into_inner);
    let mut entries: Vec<(String, String, Vec<u8>)> = chosen
        .as_ref()
        .map(|map| {
            map.iter()
                .filter(|((module, _), _)| wanted.contains(module.as_str()))
                .map(|((module, name), bytes)| (module.clone(), name.clone(), bytes.clone()))
                .collect()
        })
        .unwrap_or_default();
    entries.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    entries
}

/// Imports preloaded `(module, problem_name, bytes)` entries into in-memory [`CHOSEN`] without
/// touching the filesystem, preserving any already-recorded entry (first-writer-wins) and
/// returning the count of newly inserted entries.
pub fn import_cached(entries: Vec<(String, String, Vec<u8>)>) -> usize {
    if entries.is_empty() {
        return 0;
    }
    let mut chosen = CHOSEN.lock().unwrap_or_else(PoisonError::into_inner);
    let chosen = chosen.get_or_insert_with(HashMap::new);
    let mut inserted = 0_usize;
    for (module, name, bytes) in entries {
        if let std::collections::hash_map::Entry::Vacant(slot) = chosen.entry((module, name)) {
            slot.insert(bytes);
            inserted += 1;
        }
    }
    inserted
}

/// Drains proposals queued while [`defer_disk_io`] was active and, when `persist_to_disk` is true,
/// publishes any not-yet-recorded entries to the configured writable selection root off-window.
///
/// When multiple hosts share the same writable root, only the leader passes `persist_to_disk =
/// true` while peers pass `false` to drain the queue without cross-host directory lock contention.
///
/// # Errors
///
/// [`Error::Metadata`] when a deferred selection cannot be read or published.
pub fn flush_deferred_publishes(persist_to_disk: bool) -> Result<()> {
    let pending = drain_deferred_publishes();
    if !persist_to_disk || pending.is_empty() {
        return Ok(());
    }
    let Some(roots) = ROOTS.get() else {
        return Ok(());
    };
    flush_entries_to_roots(pending, &roots.read_only, &roots.writable)
}

/// Hands `image`, the native module published in `directory`, the table of its key (the
/// directory's name) through its [`SELECTION_ENTRY`] when it exports one; a module that selects
/// nothing exports none.
///
/// # Errors
///
/// [`Error::Metadata`] for a selecting module whose directory is named by no key;
/// [`Error::Native`] when the entry refuses the table.
pub(crate) fn bind(image: &Image, directory: &Path) -> Result<()> {
    // SAFETY: probing for the entry reads the library's symbol table and calls nothing; a module
    // that exports it declares it with `Entry`'s signature (`hlse_selections.h`).
    let Ok(entry) = (unsafe { image.native_symbol::<Entry>(SELECTION_ENTRY) }) else {
        return Ok(());
    };
    // A module is published in the directory its key names (`builder::Cache`).
    let module = directory
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| Error::Metadata(format!("{} is named by no key", directory.display())))?;
    validate_module(module)?;
    let table = table(module)?;
    // SAFETY: `table` lives in `TABLES` for the process and has the layout the header declares;
    // the entry records the pointer, issues no device work and takes no stream.
    let status = unsafe {
        entry(
            std::ptr::from_ref(table).cast::<c_void>(),
            std::ptr::null_mut(),
        )
    };
    match status {
        0 => Ok(()),
        status => Err(Error::Native {
            entry: SELECTION_ENTRY.to_owned(),
            status,
            message: None,
        }),
    }
}

/// The table of the module key `module`, made at its first load and owned for the process's life.
fn table(module: &str) -> Result<&'static Table> {
    let mut tables = TABLES.lock().unwrap_or_else(PoisonError::into_inner);
    let tables = tables.get_or_insert_with(HashMap::new);
    if let Some((_, table)) = tables.get(module) {
        let ptr = std::ptr::from_ref(table.as_ref());
        // SAFETY: `TABLES` entries are heap-pinned in `Box<Table>` and never removed or mutated
        // for the lifetime of the process.
        return Ok(unsafe { &*ptr });
    }
    let key = CString::new(module)
        .map_err(|_| Error::Metadata(format!("invalid kernel selection module name `{module}`")))?
        .into_boxed_c_str();
    let table = Box::new(Table {
        handle: key.as_ptr().cast::<c_void>(),
        find: ffi::find_entry,
        agree: ffi::agree_entry,
    });
    let ptr = std::ptr::from_ref(table.as_ref());
    tables.insert(module.to_owned(), (key, table));
    // SAFETY: as above; `table` is now owned by `TABLES` for the lifetime of the process.
    Ok(unsafe { &*ptr })
}

/// Looks up `key` in the in-memory selection cache without performing disk I/O.
fn cached(key: &(String, String)) -> Option<Vec<u8>> {
    let chosen = CHOSEN.lock().unwrap_or_else(PoisonError::into_inner);
    chosen.as_ref().and_then(|map| map.get(key).cloned())
}

/// Inserts `value` for `key` if absent and returns the winning entry.
fn insert_or_get(key: (String, String), value: Vec<u8>) -> Vec<u8> {
    let mut chosen = CHOSEN.lock().unwrap_or_else(PoisonError::into_inner);
    let chosen = chosen.get_or_insert_with(HashMap::new);
    chosen.entry(key).or_insert(value).clone()
}

/// Replaces `key` in the in-memory selection cache with a cluster-agreed on-disk winner.
fn overwrite_cached(key: (String, String), value: Vec<u8>) {
    let mut chosen = CHOSEN.lock().unwrap_or_else(PoisonError::into_inner);
    let chosen = chosen.get_or_insert_with(HashMap::new);
    chosen.insert(key, value);
}

/// Queues a deferred `(module, problem_name) -> proposal` write for off-window persistence.
fn queue_deferred_publish(key: (String, String), proposal: Vec<u8>) {
    let mut pending = PENDING_PUBLISH
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let pending = pending.get_or_insert_with(HashMap::new);
    pending.entry(key).or_insert(proposal);
}

/// Drains all queued deferred publishes without holding [`PENDING_PUBLISH`] across disk I/O.
fn drain_deferred_publishes() -> Vec<((String, String), Vec<u8>)> {
    let mut pending = PENDING_PUBLISH
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    pending
        .as_mut()
        .map(|map| map.drain().collect())
        .unwrap_or_default()
}

/// Reads the first recorded choice for `(module, name)` from the configured roots without
/// holding [`CHOSEN`].
fn read_from_roots_by_name(module: &str, name: &str) -> Result<Option<Vec<u8>>> {
    let Some(roots) = ROOTS.get() else {
        return Ok(None);
    };
    builder::Cache::read_selection(&roots.read_only, &roots.writable, module, name)
        .map_err(|error| Error::Metadata(format!("kernel selection {error}")))
}

/// Scans `read_only` and `writable` for already-published selection files of `modules` and loads
/// any entries absent from [`CHOSEN`], returning the count of newly inserted entries.
fn preload_modules_from_roots(
    modules: &[String],
    read_only: &[PathBuf],
    writable: &Path,
) -> Result<usize> {
    let mut inserted = 0_usize;
    for module in modules {
        validate_module(module)?;
        // Snapshot already-cached problem names for `module` once so `read_module_selections`
        // does not acquire `CHOSEN` per directory entry while traversing the filesystem.
        let mut known: HashSet<String> = {
            let chosen = CHOSEN.lock().unwrap_or_else(PoisonError::into_inner);
            chosen
                .as_ref()
                .map(|map| {
                    map.keys()
                        .filter(|(m, _)| m == module)
                        .map(|(_, name)| name.clone())
                        .collect()
                })
                .unwrap_or_default()
        };
        let loaded = builder::Cache::read_module_selections(read_only, writable, module, |name| {
            known.contains(name)
        })
        .map_err(|error| Error::Metadata(format!("kernel selection {error}")))?;
        if loaded.is_empty() {
            continue;
        }
        let mut chosen = CHOSEN.lock().unwrap_or_else(PoisonError::into_inner);
        let chosen = chosen.get_or_insert_with(HashMap::new);
        for (name, bytes) in loaded {
            known.insert(name.clone());
            if let std::collections::hash_map::Entry::Vacant(slot) =
                chosen.entry((module.clone(), name))
            {
                slot.insert(bytes);
                inserted += 1;
            }
        }
    }
    Ok(inserted)
}

/// Publishes deferred `(module, name) -> proposal` entries to `writable` when not already recorded
/// in `read_only` or `writable`, reconciling [`CHOSEN`] with the cluster-agreed winner.
fn flush_entries_to_roots(
    entries: Vec<((String, String), Vec<u8>)>,
    read_only: &[PathBuf],
    writable: &Path,
) -> Result<()> {
    for ((module, name), proposal) in entries {
        if let Some(existing) = builder::Cache::read_selection(read_only, writable, &module, &name)
            .map_err(|error| Error::Metadata(format!("kernel selection {error}")))?
        {
            overwrite_cached((module, name), existing);
            continue;
        }
        let winner = publish_by_name(writable, &module, &name, &proposal)?;
        overwrite_cached((module, name), winner);
    }
    Ok(())
}

/// Ensures `module` is a single safe directory component (no path separators or traversal).
fn validate_module(module: &str) -> Result<()> {
    if module.is_empty()
        || module == "."
        || module == ".."
        || module.contains('/')
        || module.contains('\\')
        || module.contains('\0')
    {
        return Err(Error::Metadata(format!(
            "invalid kernel selection module name `{module}`"
        )));
    }
    Ok(())
}

/// Maximum raw problem length hex-encoded verbatim; longer problems are hashed to avoid
/// `ENAMETOOLONG` (POSIX `NAME_MAX = 255`).
const MAX_VERBATIM_PROBLEM_BYTES: usize = 64;

/// Single-component filename for `problem` under a selection root's `<module>/` directory.
fn problem_name(problem: &[u8]) -> String {
    if problem.len() <= MAX_VERBATIM_PROBLEM_BYTES {
        let mut hex = String::with_capacity(problem.len() * 2);
        for byte in problem {
            use std::fmt::Write as _;
            let _ = write!(hex, "{byte:02x}");
        }
        hex
    } else {
        format!("h-{:032x}", xxhash_rust::xxh3::xxh3_128(problem))
    }
}

/// Records `proposal` as the choice of `name` in `root` unless a file there records one, and
/// returns the recorded choice. The proposal is written whole into a file of this process and
/// linked into place, which fails when another process linked first: the file linked first is
/// the choice, and no reader finds a partial one.
fn publish_by_name(root: &Path, module: &str, name: &str, proposal: &[u8]) -> Result<Vec<u8>> {
    builder::Cache::publish_selection(root, module, name, proposal)
        .map_err(|error| Error::Metadata(format!("kernel selection {error}")))
}

/// Minimal C-ABI edge translating raw pointers from native modules into checked Rust slices and
/// trapping panics before they can unwind across `extern "C"`.
mod ffi {
    use std::ffi::{CStr, c_char, c_void};
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use super::{MESSAGE, agree, find};

    /// Converts a non-null pointer and non-negative byte length (`<= isize::MAX`) into a shared
    /// byte slice.
    ///
    /// # Safety
    ///
    /// When `ptr` is non-null and `0 <= len <= isize::MAX`, `ptr` must be valid for `len` readable
    /// bytes for `'a`.
    unsafe fn raw_bytes<'a>(ptr: *const u8, len: i64) -> Option<&'a [u8]> {
        let len = usize::try_from(len).ok()?;
        if ptr.is_null() || len > isize::MAX as usize {
            return None;
        }
        // SAFETY: caller guarantees `ptr` is valid for `len` bytes, and `len <= isize::MAX`.
        Some(unsafe { std::slice::from_raw_parts(ptr, len) })
    }

    /// Converts a non-null pointer and non-negative byte length (`<= isize::MAX`) into a mutable
    /// byte slice.
    ///
    /// # Safety
    ///
    /// When `ptr` is non-null and `0 <= len <= isize::MAX`, `ptr` must be valid and uniquely
    /// accessible for `len` writable bytes for `'a`.
    unsafe fn raw_bytes_mut<'a>(ptr: *mut u8, len: i64) -> Option<&'a mut [u8]> {
        let len = usize::try_from(len).ok()?;
        if ptr.is_null() || len > isize::MAX as usize {
            return None;
        }
        // SAFETY: caller guarantees `ptr` is uniquely valid for `len` bytes, and `len <= isize::MAX`.
        Some(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
    }

    /// Borrows a module's `HLSE_MESSAGE`-byte error buffer as a mutable byte slice, or `None` when
    /// the caller passed a null error pointer.
    ///
    /// # Safety
    ///
    /// `error` must be null or point at `MESSAGE` uniquely writable bytes for `'a`.
    unsafe fn raw_error_buf<'a>(error: *mut c_char) -> Option<&'a mut [u8]> {
        if error.is_null() {
            return None;
        }
        // SAFETY: `error` is non-null and holds `MESSAGE` writable bytes (caller contract).
        Some(unsafe { std::slice::from_raw_parts_mut(error.cast::<u8>(), MESSAGE) })
    }

    /// Borrows the process-lifetime module key string from a [`super::Table::handle`].
    ///
    /// # Safety
    ///
    /// `handle` must be null or a [`super::Table::handle`] pointing at a process-lifetime NUL-
    /// terminated UTF-8 string owned by `TABLES`.
    unsafe fn module_from_handle<'a>(handle: *const c_void) -> Option<&'a str> {
        if handle.is_null() {
            return None;
        }
        // SAFETY: `handle` points at a process-lifetime `Box<CStr>` owned by `TABLES`.
        unsafe { CStr::from_ptr(handle.cast::<c_char>()).to_str().ok() }
    }

    /// Writes `message` into `error`, truncated to fit with a trailing NUL byte.
    fn write_error(error: Option<&mut [u8]>, message: &str) {
        let Some(buffer) = error else {
            return;
        };
        let bytes = message.as_bytes();
        let length = bytes.len().min(buffer.len().saturating_sub(1));
        buffer[..length].copy_from_slice(&bytes[..length]);
        if let Some(nul) = buffer.get_mut(length) {
            *nul = 0;
        }
    }

    /// Copies `recorded` into `out` and returns `status`, or writes an error and returns `-1` when
    /// `out` is missing or has another size than `recorded`.
    fn write_choice(
        recorded: &[u8],
        out: Option<&mut [u8]>,
        choice_bytes: i64,
        error: Option<&mut [u8]>,
        status: i32,
    ) -> i32 {
        let Some(dst) = out.filter(|dst| dst.len() == recorded.len()) else {
            let message = format!(
                "the recorded choice holds {} bytes, and the module's choice {choice_bytes}",
                recorded.len()
            );
            write_error(error, &message);
            return -1;
        };
        dst.copy_from_slice(recorded);
        status
    }

    /// Runs a safe FFI body and catches any panic before it can unwind into C.
    fn guard_ffi(mut error: Option<&mut [u8]>, body: impl FnOnce(Option<&mut [u8]>) -> i32) -> i32 {
        match catch_unwind(AssertUnwindSafe(|| body(error.as_deref_mut()))) {
            Ok(status) => status,
            Err(_) => {
                write_error(error, "internal panic in kernel selection callback");
                -1
            }
        }
    }

    /// [`super::Table::find`].
    pub(super) unsafe extern "C" fn find_entry(
        handle: *const c_void,
        problem: *const u8,
        problem_bytes: i64,
        choice: *mut u8,
        choice_bytes: i64,
        error: *mut c_char,
    ) -> i32 {
        // SAFETY: native module passes its table handle and valid buffers of the stated sizes.
        let (error, module, problem, choice) = unsafe {
            (
                raw_error_buf(error),
                module_from_handle(handle),
                raw_bytes(problem, problem_bytes),
                raw_bytes_mut(choice, choice_bytes),
            )
        };
        guard_ffi(error, |error| {
            let (Some(module), Some(problem)) = (module, problem) else {
                write_error(error, "a selection names no problem");
                return -1;
            };
            match find(module, problem) {
                Ok(None) => 0,
                Ok(Some(found)) => write_choice(&found, choice, choice_bytes, error, 1),
                Err(failure) => {
                    write_error(error, &failure.to_string());
                    -1
                }
            }
        })
    }

    /// [`super::Table::agree`].
    pub(super) unsafe extern "C" fn agree_entry(
        handle: *const c_void,
        problem: *const u8,
        problem_bytes: i64,
        choice: *mut u8,
        choice_bytes: i64,
        error: *mut c_char,
    ) -> i32 {
        // SAFETY: native module passes its table handle and valid buffers of the stated sizes.
        let (error, module, problem, choice) = unsafe {
            (
                raw_error_buf(error),
                module_from_handle(handle),
                raw_bytes(problem, problem_bytes),
                raw_bytes_mut(choice, choice_bytes),
            )
        };
        guard_ffi(error, |error| {
            let (Some(module), Some(problem)) = (module, problem) else {
                write_error(error, "a selection names no problem");
                return -1;
            };
            let Some(choice_buf) = choice else {
                write_error(error, "a selection proposes no choice");
                return -1;
            };
            let proposal = choice_buf.to_vec();
            match agree(module, problem, &proposal) {
                Ok(agreed) => write_choice(&agreed, Some(choice_buf), choice_bytes, error, 0),
                Err(failure) => {
                    write_error(error, &failure.to_string());
                    -1
                }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first proposal of a problem is the choice every later proposal is answered with, and
    /// another problem or another module is a choice of its own.
    #[test]
    fn the_first_proposal_is_every_proposers_choice() {
        let module = "the-first-proposal-module";
        assert_eq!(find(module, b"problem").unwrap(), None);

        assert_eq!(agree(module, b"problem", b"fast").unwrap(), b"fast");
        assert_eq!(agree(module, b"problem", b"slow").unwrap(), b"fast");
        assert_eq!(find(module, b"problem").unwrap(), Some(b"fast".to_vec()));

        assert_eq!(agree(module, b"other", b"slow").unwrap(), b"slow");
        assert_eq!(
            agree("another-module", b"problem", b"slow").unwrap(),
            b"slow"
        );
    }

    /// Threads that propose at once, as the ranks of one process do, all leave with one choice.
    #[test]
    #[expect(
        clippy::disallowed_methods,
        reason = "unit test spawns scoped threads to verify concurrent proposal agreement"
    )]
    fn concurrent_proposals_agree_on_one() {
        let module = "the-concurrent-module";
        let chosen: Vec<Vec<u8>> = std::thread::scope(|scope| {
            let proposers: Vec<_> = (0u8..8)
                .map(|rank| scope.spawn(move || agree(module, b"problem", &[rank]).unwrap()))
                .collect();
            proposers
                .into_iter()
                .map(|proposer| proposer.join().unwrap())
                .collect()
        });
        assert!(chosen.iter().all(|choice| *choice == chosen[0]));
    }

    #[test]
    fn rejects_path_traversal_and_hashes_long_problems() {
        for bad in ["", ".", "..", "../escape", "a/b", "a\\b", "a\0b"] {
            assert!(find(bad, b"p").is_err(), "expected `{bad}` to be rejected");
            assert!(
                agree(bad, b"p", b"c").is_err(),
                "expected `{bad}` to be rejected"
            );
        }
        let long_problem = vec![0xab_u8; 256];
        let file_name = problem_name(&long_problem);
        assert!(file_name.starts_with("h-"), "{file_name}");
        assert!(file_name.len() <= 64, "{file_name}");
        assert_eq!(
            agree("mod_long_problem", &long_problem, b"best").unwrap(),
            b"best"
        );
        assert_eq!(
            find("mod_long_problem", &long_problem).unwrap(),
            Some(b"best".to_vec())
        );
    }

    #[test]
    fn ffi_entries_validate_pointers_sizes_and_round_trip() {
        let tbl = table("ffi-roundtrip-module").unwrap();
        let problem = b"gemm-128x128";
        let mut choice = [0_u8; 4];
        let mut error = [0 as c_char; MESSAGE];

        // Null handle or negative problem size is refused with a NUL-terminated error message.
        // SAFETY: buffers match the stated sizes and `error` has `MESSAGE` bytes.
        let status = unsafe {
            (tbl.find)(
                std::ptr::null(),
                problem.as_ptr(),
                problem.len() as i64,
                choice.as_mut_ptr(),
                choice.len() as i64,
                error.as_mut_ptr(),
            )
        };
        assert_eq!(status, -1);
        assert!(abi::message(&error).is_some_and(|msg| msg.contains("no problem")));

        // Miss returns 0 without modifying choice.
        // SAFETY: valid table handle and buffers of stated sizes.
        let status = unsafe {
            (tbl.find)(
                tbl.handle,
                problem.as_ptr(),
                problem.len() as i64,
                choice.as_mut_ptr(),
                choice.len() as i64,
                error.as_mut_ptr(),
            )
        };
        assert_eq!(status, 0);

        // Agree records first proposal and overwrites a later proposal with the winning one.
        let mut first = *b"algo";
        // SAFETY: valid table handle and buffers of stated sizes.
        let status = unsafe {
            (tbl.agree)(
                tbl.handle,
                problem.as_ptr(),
                problem.len() as i64,
                first.as_mut_ptr(),
                first.len() as i64,
                error.as_mut_ptr(),
            )
        };
        assert_eq!(status, 0);
        assert_eq!(&first, b"algo");

        let mut second = *b"slow";
        // SAFETY: valid table handle and buffers of stated sizes.
        let status = unsafe {
            (tbl.agree)(
                tbl.handle,
                problem.as_ptr(),
                problem.len() as i64,
                second.as_mut_ptr(),
                second.len() as i64,
                error.as_mut_ptr(),
            )
        };
        assert_eq!(status, 0);
        assert_eq!(&second, b"algo");

        // Hit returns 1 and writes the agreed choice; mismatched choice size returns -1.
        // SAFETY: valid table handle and buffers of stated sizes.
        let status = unsafe {
            (tbl.find)(
                tbl.handle,
                problem.as_ptr(),
                problem.len() as i64,
                choice.as_mut_ptr(),
                choice.len() as i64,
                error.as_mut_ptr(),
            )
        };
        assert_eq!(status, 1);
        assert_eq!(&choice, b"algo");

        let mut short = [0_u8; 2];
        // SAFETY: valid table handle and buffers of stated sizes.
        let status = unsafe {
            (tbl.find)(
                tbl.handle,
                problem.as_ptr(),
                problem.len() as i64,
                short.as_mut_ptr(),
                short.len() as i64,
                error.as_mut_ptr(),
            )
        };
        assert_eq!(status, -1);
        assert!(abi::message(&error).is_some_and(|msg| msg.contains("holds 4 bytes")));
    }

    #[test]
    fn deferred_disk_io_defers_reads_and_publishes_until_off_window_flush() {
        let dir = std::env::temp_dir().join(format!(
            "hlse-ops-selection-deferred-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let ro = dir.join("ro");
        let rw = dir.join("rw");
        builder::Cache::prepare_selection_root(&ro).unwrap();
        builder::Cache::prepare_selection_root(&rw).unwrap();

        let module = "deferred-disk-io-module";
        let pre_problem = b"already-on-disk";
        let pre_name = problem_name(pre_problem);
        builder::Cache::publish_selection(&rw, module, &pre_name, b"peer-winner").unwrap();

        // Off-window preload pulls existing on-disk entries into `CHOSEN`.
        preload_modules_from_roots(&[module.to_owned()], std::slice::from_ref(&ro), &rw).unwrap();

        // Inside `defer_disk_io()`, preloaded entries hit in memory and unseen proposals stay
        // strictly in memory without touching `rw`.
        let new_problem = b"brand-new-in-window";
        let new_name = problem_name(new_problem);
        {
            let _guard = defer_disk_io();
            assert!(disk_io_deferred());
            assert_eq!(
                find(module, pre_problem).unwrap(),
                Some(b"peer-winner".to_vec())
            );
            assert_eq!(find(module, new_problem).unwrap(), None);
            assert_eq!(
                agree(module, new_problem, b"local-fast").unwrap(),
                b"local-fast"
            );
            assert_eq!(
                agree(module, new_problem, b"local-slow").unwrap(),
                b"local-fast"
            );
            assert!(
                builder::Cache::read_selection(&[], &rw, module, &new_name)
                    .unwrap()
                    .is_none()
            );
        }
        assert!(!disk_io_deferred());

        // Off-window flush persists queued entries and skips anything already on disk.
        let flushed = vec![(
            (module.to_owned(), new_name.clone()),
            b"local-fast".to_vec(),
        )];
        flush_entries_to_roots(flushed, std::slice::from_ref(&ro), &rw).unwrap();
        assert_eq!(
            builder::Cache::read_selection(&[ro], &rw, module, &new_name).unwrap(),
            Some(b"local-fast".to_vec())
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn snapshot_and_import_cached_preserve_first_writer_and_avoid_disk_io() {
        let module = "snapshot-import-module";
        let other = "snapshot-other-module";
        let existing_name = problem_name(b"existing-problem");
        let imported_name = problem_name(b"imported-problem");
        let other_name = problem_name(b"other-problem");

        let _ = insert_or_get(
            (module.to_owned(), existing_name.clone()),
            b"local".to_vec(),
        );
        let _ = insert_or_get((other.to_owned(), other_name.clone()), b"other".to_vec());

        // Importing preserves existing entries (first-writer-wins) and inserts unseen ones.
        let added = import_cached(vec![
            (
                module.to_owned(),
                existing_name.clone(),
                b"overwrite-attempt".to_vec(),
            ),
            (
                module.to_owned(),
                imported_name.clone(),
                b"from-leader".to_vec(),
            ),
        ]);
        assert_eq!(added, 1);

        let snap = snapshot_modules(&[module.to_owned()]);
        assert_eq!(snap.len(), 2);
        assert!(snap.contains(&(module.to_owned(), existing_name, b"local".to_vec())));
        assert!(snap.contains(&(module.to_owned(), imported_name, b"from-leader".to_vec())));
        assert!(!snap.iter().any(|(m, _, _)| m == other));
    }
}
