//! The process's kernels: the built-in kernel package as the base registry every generation
//! resolves its calls in, and the compile jobs that compile what a profile run names.
//!
//! A kernel compiles in its `launch` through `ops::compute::module`, and a forward executes only
//! while the engine prepares: each runner's profile run executes every bucket's forward on the meta
//! backend, and each call's entry of the launch table names the keys of the modules it reached
//! ([`module_keys`]). The engine compiles those keys the cache's roots lack in compile jobs, which
//! are processes of the compile environment bounded by the host's job slots and memory
//! ([`builder::Jobs`]), loads every module into the device's context
//! ([`Compiler::prepare_load`], [`Compiler::finish_load`]), and serves a generation that holds
//! them. Nothing compiles while it serves: a module a launching context lacks is an error.
//!
//! The deployment's revision records the key of every module its engines loaded
//! (`EngineArgs::module_keys`, the architecture documentation), so a restart of the revision finds its
//! modules by that record: a key the record holds is looked up in the cache's roots alone, with no
//! compile request and no compile job. A key outside the record goes through the compile jobs,
//! and every key the process loads is reported to the daemon ([`loaded_keys`]), which adds it to
//! the record.

use std::collections::{BTreeSet, HashMap};
use std::os::fd::{AsRawFd as _, FromRawFd as _, OwnedFd, RawFd};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};

use crate::process::control::host::CancelSignal;

use anyhow::{Context as _, Result, bail};
use builder::{Build, Cache, Jobs, Key, Target};
use hlse::compute::Properties;
use ops::compute::{KernelCatalog, KernelHandle, StagedArtifact};
use ops::{Image, LaunchRecord};
use platform::{Background, DeviceId};
use proto::config::EngineArgs;

/// Terminal state of an in-flight [`SingleFlight`] build slot.
enum FlightOutcome<V> {
    Ready(Arc<V>),
    Failed(String),
    /// The owning caller's epoch was cancelled before compilation finished: healthy sibling
    /// waiters must retry and claim the key themselves rather than inheriting cancellation.
    Cancelled,
}

/// Synchronization slot shared by concurrent callers requesting the same key: `None` while the
/// owning thread is building, or `Some(FlightOutcome)` on completion, failure, or cancellation.
struct FlightSlot<V> {
    state: Mutex<(Option<FlightOutcome<V>>, Vec<RawFd>)>,
    ready: Condvar,
}

/// Opens a non-blocking `O_CLOEXEC` self-pipe `(read, write)` for combining [`FlightSlot`]
/// completion with [`CancelSignal::wake_fd`] inside a single `poll(2)`.
fn flight_wakeup_pipe() -> std::io::Result<(OwnedFd, OwnedFd)> {
    let mut fds = [-1 as RawFd; 2];
    // SAFETY: `pipe2` initializes both descriptors on success.
    if unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_NONBLOCK | libc::O_CLOEXEC) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: both descriptors are newly created and owned exclusively here.
    Ok(unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) })
}

impl<V> FlightSlot<V> {
    fn new() -> Self {
        Self {
            state: Mutex::new((None, Vec::new())),
            ready: Condvar::new(),
        }
    }

    fn complete(&self, outcome: FlightOutcome<V>) {
        let mut guard = service::lock(&self.state);
        guard.0 = Some(outcome);
        let byte = 1_u8;
        for &fd in &guard.1 {
            // SAFETY: every registered `fd` remains open until its waiter unregisters it before
            // dropping the pipe; `O_NONBLOCK` ensures `write` never blocks under the lock.
            let _ = unsafe { libc::write(fd, (&raw const byte).cast(), 1) };
        }
        self.ready.notify_all();
    }

    fn unregister_waiter(&self, write_fd: RawFd) {
        let mut guard = service::lock(&self.state);
        if let Some(pos) = guard.1.iter().position(|&fd| fd == write_fd) {
            guard.1.swap_remove(pos);
        }
    }

    fn take_outcome(outcome: &FlightOutcome<V>) -> Result<Option<Arc<V>>> {
        match outcome {
            FlightOutcome::Ready(value) => Ok(Some(Arc::clone(value))),
            FlightOutcome::Failed(message) => bail!("{message}"),
            FlightOutcome::Cancelled => Ok(None),
        }
    }

    /// Waits for this slot to finish, waking immediately if `cancel` triggers.
    ///
    /// Returns `Ok(Some(value))` on completion, `Ok(None)` if the owning caller was cancelled so a
    /// healthy sibling can re-claim the key, or `Err` on compile failure or caller cancellation.
    fn wait(&self, cancel: Option<&CancelSignal>) -> Result<Option<Arc<V>>> {
        let Some(cancel) = cancel else {
            let mut guard = service::lock(&self.state);
            loop {
                if let Some(outcome) = guard.0.as_ref() {
                    return Self::take_outcome(outcome);
                }
                guard = self
                    .ready
                    .wait(guard)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        };

        let (pipe_read, pipe_write) =
            flight_wakeup_pipe().context("creating SingleFlight wakeup pipe")?;
        let write_fd = pipe_write.as_raw_fd();
        {
            let mut guard = service::lock(&self.state);
            if let Some(outcome) = guard.0.as_ref() {
                return Self::take_outcome(outcome);
            }
            if cancel.is_cancelled() {
                return Err(builder::Error::Cancelled.into());
            }
            guard.1.push(write_fd);
        }
        struct Unregister<'a, V>(&'a FlightSlot<V>, RawFd);
        impl<V> Drop for Unregister<'_, V> {
            fn drop(&mut self) {
                self.0.unregister_waiter(self.1);
            }
        }
        let _unregister = Unregister(self, write_fd);

        let mut fds = [
            libc::pollfd {
                fd: pipe_read.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            },
            libc::pollfd {
                fd: cancel.wake_fd().unwrap_or(-1),
                events: libc::POLLIN,
                revents: 0,
            },
        ];
        let nfds: libc::nfds_t = if cancel.wake_fd().is_some() { 2 } else { 1 };
        loop {
            if let Some(outcome) = service::lock(&self.state).0.as_ref() {
                return Self::take_outcome(outcome);
            }
            if cancel.is_cancelled() {
                return Err(builder::Error::Cancelled.into());
            }
            let timeout_ms: libc::c_int = if cancel.wake_fd().is_some() { -1 } else { 50 };
            // SAFETY: `fds` has length `>= nfds` and holds live file descriptors.
            let rc = unsafe { libc::poll(fds.as_mut_ptr(), nfds, timeout_ms) };
            if rc < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            }
        }
    }
}

/// Process-local single-flight coordinator deduplicating expensive batch construction (compile
/// cache lookup, compilation, seal verification, and disk reads) across concurrent rank threads
/// while storing completed host-staged artifacts directly inside [`KernelCatalog`].
///
/// Lock order is strictly acyclic: `SingleFlight::in_flight` -> [`KernelCatalog`]'s internal
/// mutex (never reversed; [`KernelCatalog`] has no knowledge of [`SingleFlight`]).
///
/// Deadlock-free across arbitrary overlapping batches: a caller always completes or aborts every
/// key it claimed before waiting on any key owned by another thread.
pub(crate) struct SingleFlight<V> {
    in_flight: Mutex<HashMap<Key, Arc<FlightSlot<V>>>>,
}

impl<V> SingleFlight<V> {
    pub(crate) fn new() -> Self {
        Self {
            in_flight: Mutex::new(HashMap::new()),
        }
    }

    /// Resolves every key in `keys` against `catalog`, invoking `build` once for the subset
    /// neither staged in `catalog` nor currently in flight, and waiting on any entries already
    /// being built by concurrent callers.
    #[cfg(test)]
    pub(crate) fn resolve_batch<I>(
        &self,
        catalog: &KernelCatalog<I, V>,
        keys: &[Key],
        build: impl FnOnce(&[Key]) -> Result<Vec<V>>,
    ) -> Result<Vec<(Arc<V>, KernelHandle)>> {
        let mut build = Some(build);
        self.resolve_batch_cancellable(catalog, keys, None, |owned| {
            let f = build
                .take()
                .context("SingleFlight::resolve_batch invoked build more than once")?;
            f(owned)
        })
    }

    /// Resolves every key in `keys` against `catalog`, honoring `cancel` while waiting on sibling
    /// builds and releasing any keys owned by a cancelled caller as [`FlightOutcome::Cancelled`]
    /// so healthy sibling epochs retry and compile them without inheriting a peer's cancellation.
    ///
    /// Every requested key stays pinned in `catalog` across waiting, build execution, and
    /// owner-cancellation retry loops so concurrent reclamation on sibling slots can never evict
    /// its compile request or named-source metadata mid-flight.
    pub(crate) fn resolve_batch_cancellable<I>(
        &self,
        catalog: &KernelCatalog<I, V>,
        keys: &[Key],
        cancel: Option<&CancelSignal>,
        mut build: impl FnMut(&[Key]) -> Result<Vec<V>>,
    ) -> Result<Vec<(Arc<V>, KernelHandle)>> {
        struct FlightGuard<'a, V> {
            in_flight: &'a Mutex<HashMap<Key, Arc<FlightSlot<V>>>>,
            owned: Vec<(usize, Key, Arc<FlightSlot<V>>, KernelHandle)>,
        }

        impl<V> FlightGuard<'_, V> {
            fn clear_and_complete(&mut self, mut outcome: impl FnMut() -> FlightOutcome<V>) {
                let pending = std::mem::take(&mut self.owned);
                if pending.is_empty() {
                    return;
                }
                {
                    let mut map = service::lock(self.in_flight);
                    for (_, key, slot, _) in &pending {
                        let same_slot = map
                            .get(key)
                            .is_some_and(|current| Arc::ptr_eq(current, slot));
                        if same_slot {
                            map.remove(key);
                        }
                    }
                }
                for (_, _, slot, pin) in pending {
                    drop(pin);
                    slot.complete(outcome());
                }
            }

            fn abort_with(&mut self, reason: String) {
                self.clear_and_complete(|| FlightOutcome::Failed(reason.clone()));
            }

            fn abort_cancelled(&mut self) {
                self.clear_and_complete(|| FlightOutcome::Cancelled);
            }
        }

        impl<V> Drop for FlightGuard<'_, V> {
            fn drop(&mut self) {
                if !self.owned.is_empty() {
                    self.abort_with("concurrent module staging panicked".to_owned());
                }
            }
        }

        let initial_pins = catalog.pin_keys(keys);
        let outcome = (|| -> Result<Vec<(Arc<V>, KernelHandle)>> {
            let mut resolved: Vec<Option<(Arc<V>, KernelHandle)>> = vec![None; keys.len()];
            loop {
                if cancel.is_some_and(CancelSignal::is_cancelled) {
                    return Err(builder::Error::Cancelled.into());
                }
                let mut waiting: Vec<(usize, Arc<FlightSlot<V>>, KernelHandle)> = Vec::new();
                let mut owned_keys: Vec<Key> = Vec::new();
                let mut owned_slots: Vec<(usize, Key, Arc<FlightSlot<V>>, KernelHandle)> =
                    Vec::new();
                {
                    let mut map = service::lock(&self.in_flight);
                    let unresolved_positions: Vec<usize> = resolved
                        .iter()
                        .enumerate()
                        .filter_map(|(pos, entry)| entry.is_none().then_some(pos))
                        .collect();
                    let unresolved_keys: Vec<Key> = unresolved_positions
                        .iter()
                        .map(|&pos| keys[pos].clone())
                        .collect();
                    let catalog_hits = catalog.lookup_staged_and_pin(&unresolved_keys);
                    for (position, (staged, pin)) in
                        unresolved_positions.into_iter().zip(catalog_hits)
                    {
                        if let Some(value) = staged {
                            resolved[position] = Some((value, pin));
                        } else if let Some(slot) = map.get(&keys[position]) {
                            waiting.push((position, Arc::clone(slot), pin));
                        } else {
                            let slot = Arc::new(FlightSlot::new());
                            map.insert(keys[position].clone(), Arc::clone(&slot));
                            owned_keys.push(keys[position].clone());
                            owned_slots.push((position, keys[position].clone(), slot, pin));
                        }
                    }
                }

                if !owned_keys.is_empty() {
                    let mut guard = FlightGuard {
                        in_flight: &self.in_flight,
                        owned: owned_slots,
                    };
                    match build(&owned_keys) {
                        Ok(values) if values.len() == owned_keys.len() => {
                            let built: Vec<Arc<V>> = values.into_iter().map(Arc::new).collect();
                            let completed = std::mem::take(&mut guard.owned);
                            {
                                let mut map = service::lock(&self.in_flight);
                                let to_install: Vec<(Key, Arc<V>)> = completed
                                    .iter()
                                    .zip(&built)
                                    .map(|((_, key, _, _), value)| (key.clone(), Arc::clone(value)))
                                    .collect();
                                catalog.install_staged(&to_install);
                                for (_, key, slot, _) in &completed {
                                    if map
                                        .get(key)
                                        .is_some_and(|current| Arc::ptr_eq(current, slot))
                                    {
                                        map.remove(key);
                                    }
                                }
                            }
                            for ((position, _, slot, pin), value) in
                                completed.into_iter().zip(built)
                            {
                                slot.complete(FlightOutcome::Ready(Arc::clone(&value)));
                                resolved[position] = Some((value, pin));
                            }
                        }
                        Ok(values) => {
                            let message = format!(
                                "module staging returned {} entries for {} requested keys",
                                values.len(),
                                owned_keys.len()
                            );
                            guard.abort_with(message.clone());
                            bail!("{message}");
                        }
                        Err(error) => {
                            let is_cancelled = error
                                .downcast_ref::<builder::Error>()
                                .is_some_and(|err| matches!(err, builder::Error::Cancelled))
                                || cancel.is_some_and(CancelSignal::is_cancelled);
                            if is_cancelled {
                                guard.abort_cancelled();
                            } else {
                                guard.abort_with(format!("{error:#}"));
                            }
                            return Err(error);
                        }
                    }
                }

                let mut retry_cancelled = false;
                for (position, slot, pin) in waiting {
                    match slot.wait(cancel)? {
                        Some(value) => resolved[position] = Some((value, pin)),
                        None => retry_cancelled = true,
                    }
                }
                if !retry_cancelled {
                    break;
                }
            }

            resolved
                .into_iter()
                .map(|entry| entry.context("missing staged module entry"))
                .collect()
        })();

        drop(initial_pins);
        if outcome.is_err() {
            // Reclaim any catalog entries that only existed for this failed/cancelled call while
            // preserving any key still pinned by another caller, generation, or device image.
            let _ = catalog.prune_unpinned(keys);
        }
        outcome
    }
}

/// What compiles and loads the modules of the process's devices.
///
/// Durable per-key state (compile requests, named-source metadata, host-staged artifacts, and
/// per-device loaded images) is owned by the single process-wide [`ops::compute::KernelCatalog`].
pub(crate) struct Compiler {
    jobs: Jobs,
    /// The keys the revision(s) hosted in this process record: each is looked up in the cache's
    /// roots by the key alone. Guarded by a mutex so subsequent co-resident epochs can merge
    /// their revision records without reinitializing the compiler or re-running `uv sync`.
    recorded: Mutex<BTreeSet<Key>>,
    /// The key of every module the process loaded on any of its devices, which its reports state.
    loaded: Mutex<BTreeSet<Key>>,
    /// Single-flight coordinator deduplicating concurrent compile/stage jobs across rank threads
    /// while publishing verified host-staged artifacts into [`ops::compute::catalog`].
    flight: SingleFlight<StagedArtifact>,
}

/// Modules staged on the host for one device: already-loaded images reused from the process
/// catalog plus newly compiled/read modules awaiting CUDA driver load ([`Compiler::finish_load`]).
///
/// Holds a [`KernelHandle`] for every key so concurrent reclamation on sibling slots cannot evict
/// any key's catalog entry between [`Compiler::prepare_load`] and [`Compiler::finish_load`].
#[derive(Clone)]
pub(crate) struct PreparedModules {
    device: DeviceId,
    cached: Vec<(Key, Arc<Image>, KernelHandle)>,
    staged: Vec<(Key, Arc<StagedArtifact>, KernelHandle)>,
}

impl PreparedModules {
    /// Whether any module still needs a CUDA driver load (`cuLibraryLoadData` /
    /// `cuKernelGetFunction`).
    pub(crate) fn needs_load(&self) -> bool {
        !self.staged.is_empty()
    }

    /// Number of newly staged modules requiring a CUDA driver load on this device.
    pub(crate) fn staged_len(&self) -> usize {
        self.staged.len()
    }

    /// Number of modules already present in the shared process `KernelCatalog` on this device.
    pub(crate) fn cached_len(&self) -> usize {
        self.cached.len()
    }
}

/// The executable's sysroot (`builder::sysroot`), when it holds a compile environment: what
/// compiles a source the cache's roots lack. A process without one serves what the roots hold,
/// and states why it compiles nothing.
fn sysroot() -> Option<&'static Path> {
    let located = builder::sysroot::locate().and_then(|sysroot| {
        let project = sysroot.path().join(builder::PROJECT);
        anyhow::ensure!(
            project.is_dir(),
            "the sysroot {} (named by {}) holds no compile environment at {}",
            sysroot.path().display(),
            sysroot.origin(),
            project.display()
        );
        Ok(sysroot.path())
    });
    match located {
        Ok(sysroot) => Some(sysroot),
        Err(error) => {
            tracing::warn!(error = %format!("{error:#}"), "this host compiles no kernel");
            None
        }
    }
}

/// The compile environment of the executable's sysroot ([`sysroot`]) brought to its lock, with
/// its toolchain ([`builder::Environment::of`]): what a start's compile jobs compile with
/// ([`start`]). The environment of a lock no build has used under the environments root yet is
/// installed here (`uv sync`), and one already recorded complete is found without running uv,
/// so a start runs this beside the work that does not need it.
///
/// # Errors
///
/// Why the host holds no environment: no sysroot, or one whose environment does not sync or
/// describe itself.
pub(crate) fn environment(
    config: &proto::config::BuilderConfig,
) -> builder::Result<(builder::Environment, builder::Toolchain)> {
    builder::Environment::of_with_config(sysroot(), config)
}

/// What the compile environment's sync ([`environment`]) gives.
type Synced = builder::Result<(builder::Environment, builder::Toolchain)>;

/// The compile environment's sync ([`environment`]) running on a thread of its own beside the
/// start's other work, which the start waits for on every path it takes: for the environment
/// ([`Self::wait`]), or when it drops this, as a start does that fails before its compile jobs
/// need the environment. A start that fails so never ends while uv writes the environment, so
/// the epoch it belongs to is never torn down under an install uv has not finished (which leaves
/// distributions without their files, for the next start to install again).
pub(crate) struct Syncing(Option<std::thread::JoinHandle<Synced>>);

impl Syncing {
    /// Starts the sync on a thread named `compile-environment`.
    ///
    /// # Errors
    ///
    /// When the thread cannot be spawned.
    pub(crate) fn spawn(config: proto::config::BuilderConfig) -> std::io::Result<Self> {
        Self::of(move || environment(&config))
    }

    /// Starts `sync` on a thread named `compile-environment`.
    fn of(sync: impl FnOnce() -> Synced + Send + 'static) -> std::io::Result<Self> {
        let thread = std::thread::Builder::new()
            .name("compile-environment".to_owned())
            .spawn(sync)?;
        Ok(Self(Some(thread)))
    }

    /// The environment, once the sync has ended.
    ///
    /// # Errors
    ///
    /// As [`environment`], and when the sync panicked.
    pub(crate) fn wait(mut self) -> Synced {
        let panicked = || builder::Error::Toolchain {
            kind: None,
            message: "the compile environment's sync panicked".to_owned(),
        };
        match self.0.take() {
            Some(thread) => thread.join().unwrap_or_else(|_| Err(panicked())),
            None => Err(panicked()),
        }
    }
}

impl Drop for Syncing {
    /// Waits for a sync the start did not wait for, discarding what it gives.
    fn drop(&mut self) {
        if let Some(thread) = self.0.take() {
            let _ = thread.join();
        }
    }
}

/// What a module of a process that holds no device is keyed for: its keys only name the modules a
/// profile run reaches, and no module of it is compiled or loaded.
fn meta_build() -> Arc<Build> {
    Arc::new(Build::new("meta", "meta", "meta"))
}

/// Updates the active slot scope's kernel sources (called when a generation update commits).
pub(crate) fn set_slot_sources(sources: Arc<ops::compute::Sources>) {
    if let Some(scope) = ops::current_scope() {
        scope.set_sources(sources);
    }
}

/// Ensures `scope` holds a build (`meta_build` when none was configured).
fn ensure_build_in(scope: &ops::SourceScope) {
    if !scope.has_build() {
        scope.set_build(meta_build());
    }
}

/// Ensures the entered slot scope holds a build (`meta_build` when none was configured); a no-op
/// when no slot scope is entered so standalone callers never mutate a process-global scope.
pub(crate) fn ensure_base() {
    if let Some(scope) = ops::current_scope() {
        ensure_build_in(&scope);
    }
}

/// Loads `launch`'s kernel sources explicitly into `scope` without consulting any global fallback.
///
/// # Errors
///
/// A kernel source the host does not hold by the digest the launch records.
pub(crate) fn serve_in(scope: &ops::SourceScope, launch: &EngineArgs) -> Result<()> {
    let config = &launch.engine_config;
    let sources = super::sources(&config.builtins, config.package.as_deref(), None)
        .context("reading the kernel sources of the epoch's packages")?;
    scope.set_sources(Arc::new(sources));
    Ok(())
}

/// Loads `launch`'s kernel sources into the calling thread's entered [`ops::SourceScope`].
///
/// # Errors
///
/// When no [`ops::SourceScope`] is entered on the calling thread, or a kernel source the host
/// does not hold by the digest the launch records.
pub(crate) fn serve(launch: &EngineArgs) -> Result<()> {
    let scope = ops::current_scope()
        .context("modules::kernels::serve requires an entered ops::SourceScope")?;
    serve_in(&scope, launch)
}

/// Outside a slot start (a test, a tool), populates `scope` with the kernel sources of the
/// tree's built-in module and any modules loaded in [`super::MODULES`] without consulting
/// `registry`'s global `BUILT` table or a module-level `SERVED` cache.
fn serve_built_sources(scope: &ops::SourceScope) {
    let built = super::kernel_directories();
    if built.is_empty() {
        return;
    }
    let mut files = Vec::new();
    for (package, directory) in &built {
        if let Err(error) = read_directory(directory, directory, &mut |file, text| {
            files.push((package.clone(), file, text));
        }) {
            tracing::warn!(%error, directory = %directory.display(), "a kernel directory did not read");
        }
    }
    scope.set_sources(Arc::new(ops::compute::Sources::of(files.iter().map(
        |(package, file, text)| (package.as_str(), file.as_str(), text.as_str()),
    ))));
}

/// Calls `found` with each file under `directory`, by its path relative to `root`, and its text.
fn read_directory(
    root: &Path,
    directory: &Path,
    found: &mut dyn FnMut(String, String),
) -> std::io::Result<()> {
    for entry in std::fs::read_dir(directory)? {
        let path = entry?.path();
        if path.is_dir() {
            let unsourced = path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| hlse::compute::UNSOURCED.contains(&name));
            if !unsourced {
                read_directory(root, &path, found)?;
            }
        } else if let Ok(relative) = path.strip_prefix(root) {
            let text = std::fs::read_to_string(&path)?;
            found(relative.to_string_lossy().into_owned(), text);
        }
    }
    Ok(())
}

/// Generation `number` constructed explicitly from `scope`, defaulting to [`meta_build`] when
/// `scope` has not yet configured a device build.
pub(crate) fn generation_in(scope: &ops::SourceScope, number: u64) -> ops::Generation {
    ensure_build_in(scope);
    scope.generation(number)
}

/// Standalone meta generation `number` over the tree's built-in kernel sources, for standalone
/// tests and tools that intentionally run outside an engine slot's [`ops::SourceScope`].
///
/// Production serving paths must enter their slot's [`ops::SourceScope`] and call [`generation`],
/// never falling back here silently.
pub fn meta_generation(number: u64) -> ops::Generation {
    let scope = ops::SourceScope::new();
    scope.set_build(meta_build());
    serve_built_sources(&scope);
    scope.generation(number)
}

/// Lightweight meta generation `number` over an empty [`ops::SourceScope`] (no filesystem
/// scan, no `registry::tree_builtins()` invocation), used when reopening cached model instances
/// where open-time kernel compilation is short-circuited and no slot scope is entered.
pub(crate) fn detached_meta_generation(number: u64) -> ops::Generation {
    let scope = ops::SourceScope::new();
    scope.set_build(meta_build());
    scope.generation(number)
}

/// Generation `number` of the calling thread's entered [`ops::SourceScope`].
///
/// Calling this without an entered [`ops::SourceScope`] always fails fast (in both production
/// and test builds) rather than silently falling back to [`meta_build`] or compiling
/// `packages/builtins`. Standalone tests that intentionally run outside a slot scope must call
/// [`meta_generation`] explicitly or enter their own [`ops::SourceScope`].
pub fn generation(number: u64) -> ops::Generation {
    let Some(scope) = ops::current_scope() else {
        panic!(
            "modules::kernels::generation requires an entered ops::SourceScope; \
             enter the slot's SourceScope (or call engine::modules::meta_generation explicitly in \
             standalone tests)"
        );
    };
    generation_in(&scope, number)
}

/// Single-flight initialization of a process-wide shared [`Arc<T>`] stored in `slot`: fast-path
/// lock-free read once initialized, serialized under `init_lock` while the first caller constructs
/// the instance so concurrent co-resident epochs (e.g., DP2 startup inside one resident engine
/// process) never construct duplicate compilers, `SingleFlight` coordinators, or compile-job pools.
///
/// Returns `(instance, reused)` where `reused == true` when an already-initialized instance was
/// returned without invoking `init`.
fn get_or_init_shared<T>(
    slot: &std::sync::OnceLock<Arc<T>>,
    init_lock: &Mutex<()>,
    init: impl FnOnce() -> Result<Arc<T>>,
) -> Result<(Arc<T>, bool)> {
    if let Some(existing) = slot.get() {
        return Ok((Arc::clone(existing), true));
    }
    let _guard = service::lock(init_lock);
    if let Some(existing) = slot.get() {
        return Ok((Arc::clone(existing), true));
    }
    let created = init()?;
    let _ = slot.set(Arc::clone(&created));
    Ok((created, false))
}

/// Attaches a co-resident epoch slot to the already-initialized process `compiler`, merging its
/// revision's recorded module keys and binding its `SourceScope` to the compiler's build.
fn reuse_compiler(
    existing: &Arc<Compiler>,
    scope: &ops::SourceScope,
    launch: &EngineArgs,
) -> Result<Arc<Compiler>> {
    let recorded = launch
        .module_keys
        .iter()
        .map(|key| Key::parse(key))
        .collect::<builder::Result<BTreeSet<Key>>>()
        .context("the module keys the revision records")?;
    let added = {
        let mut guard = service::lock(&existing.recorded);
        let before = guard.len();
        guard.extend(recorded);
        guard.len() - before
    };
    scope.set_build(Arc::new(existing.jobs.build().clone()));
    tracing::info!(
        added,
        cached_images = ops::compute::catalog().cached_image_count(),
        "reusing resident process compiler and loaded module cache for co-resident epoch slot"
    );
    Ok(Arc::clone(existing))
}

/// Sets `scope`'s base for the epoch `launch` starts and returns the compiler of its devices;
/// `None` for a start onto the meta device, which compiles nothing.
pub(crate) fn start_in(
    scope: &ops::SourceScope,
    launch: &EngineArgs,
    meta: bool,
    environment: impl FnOnce() -> builder::Result<(builder::Environment, builder::Toolchain)>,
) -> Result<Option<Arc<Compiler>>> {
    serve_in(scope, launch)?;
    if meta || launch.devices.is_empty() {
        scope.set_build(meta_build());
        return Ok(None);
    }

    let (compiler, reused) = get_or_init_shared(&COMPILER, &COMPILER_INIT, || {
        let mut models = BTreeSet::new();
        for &ordinal in &launch.devices {
            let device = DeviceId(ordinal as i32);
            let capability = device.compute_capability()?;
            let target = Target::arch(capability)
                .with_context(|| format!("the target of {device}"))?
                .with_device_limits(
                    device.warp_size()?,
                    device.max_shared_memory_per_block_optin()?,
                );
            let facts = target.facts();
            let multiprocessors = device.multiprocessors()?;
            let clock_hz = device.clock_hz()?;
            let properties = (
                (capability.0 as u32, capability.1 as u32),
                multiprocessors,
                device.memory_bandwidth()?,
                facts
                    .dense_bf16_per_clock
                    .map(|per_clock| u64::from(multiprocessors) * clock_hz * per_clock),
                facts
                    .dense_nvfp4_per_clock
                    .map(|per_clock| u64::from(multiprocessors) * clock_hz * per_clock),
            );
            models.insert((target, device.name()?, properties));
        }
        let (
            target,
            name,
            (capability, multiprocessors, memory_bandwidth, bf16_throughput, nvfp4_throughput),
        ) = match models.len() {
            1 => models
                .into_iter()
                .next()
                .context("a start holds a device")?,
            _ => bail!(
                "the start's devices are of several models ({models:?}); one model keys every module"
            ),
        };

        let options = &launch.engine_config.builder;
        let directory = service::deployment(&service::cache_directory()?, &launch.deployment)?;
        let writable = options
            .writable_root
            .clone()
            .unwrap_or_else(|| directory.join("modules"));
        let cache = Cache::new(options.read_only_roots.clone(), writable)?;
        // The modules' kernel selections are read from and recorded beside them, so every process
        // and every later epoch on the host, and a host that mounts a release's roots, makes the
        // same choice for a problem (`ops::selection`).
        ops::selection::set_roots(cache.selection_roots())?;
        // The host's job slots, which every process of the user that compiles on this host shares.
        let slots = service::RuntimeDirectory::of_user()?
            .path()
            .join("compile-jobs");
        let jobs = Jobs::new(
            cache,
            environment(),
            options,
            slots,
            directory.join("pins"),
            target,
            name,
        )
        .context("the compile cache of the start's devices")?;

        let recorded = launch
            .module_keys
            .iter()
            .map(|key| Key::parse(key))
            .collect::<builder::Result<BTreeSet<Key>>>()
            .context("the module keys the revision records")?;
        tracing::info!(
            recorded = recorded.len(),
            "the revision's record names the modules its engines loaded"
        );

        scope.set_build(Arc::new(jobs.build().clone()));
        // A process starts one epoch over devices of one model: their properties are every kernel's.
        tracing::info!(
            ?capability,
            multiprocessors,
            memory_bandwidth,
            ?bf16_throughput,
            ?nvfp4_throughput,
            "the start's devices"
        );
        let _ = PROPERTIES.set(Properties {
            capability,
            multiprocessors,
            memory_bandwidth,
            bf16_throughput,
            nvfp4_throughput,
        });
        Ok(Arc::new(Compiler {
            jobs,
            recorded: Mutex::new(recorded),
            loaded: Mutex::new(BTreeSet::new()),
            flight: SingleFlight::new(),
        }))
    })?;
    if reused {
        return Ok(Some(reuse_compiler(&compiler, scope, launch)?));
    }
    Ok(Some(compiler))
}

/// Sets the entered slot scope's base for the epoch `launch` starts, and returns the compiler of
/// its devices; `None` for a start onto the meta device, which compiles nothing.
pub(crate) fn start(
    launch: &EngineArgs,
    meta: bool,
    environment: impl FnOnce() -> builder::Result<(builder::Environment, builder::Toolchain)>,
) -> Result<Option<Arc<Compiler>>> {
    let scope = ops::current_scope()
        .context("modules::kernels::start requires an entered ops::SourceScope")?;
    start_in(&scope, launch, meta, environment)
}

/// The compiler of the process's devices, once its start made one.
static COMPILER: std::sync::OnceLock<Arc<Compiler>> = std::sync::OnceLock::new();

/// Serializes one-time initialization of [`COMPILER`] across concurrent co-resident epochs.
static COMPILER_INIT: Mutex<()> = Mutex::new(());

/// The properties of the process's devices, once its start found them.
static PROPERTIES: std::sync::OnceLock<Properties> = std::sync::OnceLock::new();

/// The properties of the process's devices (`hlse::compute::Properties`), which every host a
/// package's kernels run on states alike: the meta host of a profile run and a rank's GPU host
/// answer with the GPU's, so a tactic derived from them launches the same grids on both. A
/// process no start of devices set them in (a test, a tool) computes for its first visible GPU.
///
/// # Errors
///
/// A process that sees no GPU and whose start held none (a start onto the meta device).
pub(crate) fn properties() -> std::result::Result<Properties, String> {
    if let Some(properties) = PROPERTIES.get() {
        return Ok(*properties);
    }
    let device = DeviceId(0);
    let described = device.compute_capability().and_then(|capability| {
        let multiprocessors = device.multiprocessors()?;
        let clock_hz = device.clock_hz()?;
        let facts = Target::arch(capability).ok().map(|target| target.facts());
        Ok(Properties {
            capability: (capability.0 as u32, capability.1 as u32),
            multiprocessors,
            memory_bandwidth: device.memory_bandwidth()?,
            bf16_throughput: facts
                .as_ref()
                .and_then(|f| f.dense_bf16_per_clock)
                .map(|per_clock| u64::from(multiprocessors) * clock_hz * per_clock),
            nvfp4_throughput: facts
                .as_ref()
                .and_then(|f| f.dense_nvfp4_per_clock)
                .map(|per_clock| u64::from(multiprocessors) * clock_hz * per_clock),
        })
    });
    match described {
        Ok(properties) => Ok(*PROPERTIES.get_or_init(|| properties)),
        Err(error) => Err(format!(
            "a process that serves no GPU states no device properties: {error}"
        )),
    }
}

/// The compiler of the process's devices: `None` before a start of devices made one.
pub(crate) fn compiler() -> Option<&'static Compiler> {
    COMPILER.get().map(Arc::as_ref)
}

/// Reuses the process's already-initialized [`Compiler`] in the currently entered
/// [`ops::SourceScope`] (binding its `Build` on that scope) so an in-process sanitizer shares warm
/// `StageCache` and loaded `CUlibrary` images with live serving without re-running toolchain
/// discovery or duplicating `cuLibraryLoadData` for Gen 0 kernels.
pub(crate) fn share_compiler_in_scope() -> Option<Arc<Compiler>> {
    let compiler = COMPILER.get().cloned()?;
    if let Some(scope) = ops::current_scope() {
        scope.set_build(Arc::new(compiler.jobs.build().clone()));
    }
    Some(compiler)
}

/// The already-resolved compile environment and toolchain description of this process's compiler,
/// allowing child processes (such as the colocated sanitizer) to skip re-running
/// `python -m hlse_compile toolchain --json` on every spawn.
pub(crate) fn resolved_environment() -> Option<(builder::Environment, builder::Toolchain)> {
    compiler()?
        .jobs
        .environment()
        .map(|(environment, toolchain)| (environment.clone(), toolchain.clone()))
}

/// What the process's modules are compiled for: its compiler's toolchain, target and device, or
/// the build of no device for a process whose start made no compiler (a start onto the meta
/// device, a test), as the modules of such a process are keyed ([`meta_build`]).
pub(crate) fn build() -> Build {
    compiler().map_or_else(
        || meta_build().as_ref().clone(),
        |compiler| compiler.jobs.build().clone(),
    )
}

/// The key of every module the process loaded, ascending: what its `Serving`, `Parked` and
/// `Prepared` reports state, and the daemon adds to the revision's record. Empty for a process
/// whose start made no compiler.
pub(crate) fn loaded_keys() -> Vec<String> {
    compiler().map_or_else(Vec::new, |compiler| {
        service::lock(&compiler.loaded)
            .iter()
            .map(|key| key.as_str().to_owned())
            .collect()
    })
}

/// Whether `error` is a launching context's refusal of a kernel whose module its generation did
/// not load (`ops::Error::MissingModule`): what a model's opening under a generation that lacks
/// one of its kernels' modules fails with, before that kernel launches. The refusal reaches the
/// opening's caller through the model package's boundary, which carries it as text, so it is
/// read from the error's message, with every cause it carries.
pub(crate) fn missing_module(error: &dyn std::fmt::Display) -> bool {
    format!("{error:#}").contains(MISSING_MODULE)
}

/// How `ops::Error::MissingModule`'s message begins.
const MISSING_MODULE: &str = "the generation loaded no module ";

/// The keys of the modules the calls of `records` reached.
///
/// # Errors
///
/// An entry that names no registered kernel.
pub(crate) fn module_keys<'a>(
    records: impl IntoIterator<Item = &'a LaunchRecord>,
) -> Result<BTreeSet<Key>> {
    let mut modules = BTreeSet::new();
    for record in records {
        if record.key.kernel_id.is_none() {
            bail!(
                "a launch of `{}` at `{}` names no registered kernel",
                record.operator,
                record.key
            );
        }
        modules.extend(record.key.module_keys.iter().cloned());
    }
    Ok(modules)
}

impl Compiler {
    /// The build identity (`toolchain`, `target`, `device`, per-kind toolchains) this compiler
    /// keys every module against.
    pub(crate) fn build(&self) -> &Build {
        self.jobs.build()
    }
    /// Stages each module of `keys` for `device` on the host without touching CUDA: modules
    /// already loaded on `device` are reused from the process cache, and any missing ones are
    /// located or compiled through the compile cache and read from disk.
    ///
    /// Finish with [`Self::finish_load`]; during live serving, run [`Self::finish_load`] at a
    /// batch boundary when no collective is in flight.
    ///
    /// # Errors
    ///
    /// A key outside the record that no profile run of this process computed, a compile job's
    /// failure, or an unreadable/invalid module artifact on disk.
    pub(crate) fn prepare_load(
        &self,
        device: DeviceId,
        keys: &BTreeSet<Key>,
        max_jobs: Option<usize>,
    ) -> Result<PreparedModules> {
        let ops::compute::ImageLookup { cached, missing } =
            ops::compute::catalog().lookup_images(device, keys);
        if missing.is_empty() {
            return Ok(PreparedModules {
                device,
                cached,
                staged: Vec::new(),
            });
        }

        let missing_keys: Vec<Key> = missing.iter().map(|(key, _)| key.clone()).collect();
        let entries = self
            .stage_keys(device, &missing_keys, max_jobs, |key| {
                ops::compute::request(key).with_context(|| {
                    format!("module {key} was named by no profile run of this process")
                })
            })
            .context("compiling the modules the profile runs name")?;

        let staged = missing_keys
            .into_iter()
            .zip(entries)
            .map(|(key, (artifact, pin))| (key, artifact, pin))
            .collect();
        drop(missing);

        Ok(PreparedModules {
            device,
            cached,
            staged,
        })
    }

    /// Loads any uncached modules in `prepared` into their device's primary context, records them
    /// in the process catalog, and returns every `(Key, Arc<Image>)` requested.
    ///
    /// Finishes loading `prepared` onto its device: loads any newly staged modules and installs
    /// them into the process catalog. When [`PreparedModules::needs_load`] is false, returns the
    /// cached images without calling CUDA.
    ///
    /// Takes `&PreparedModules` so retry loops (such as OOM reclaim retry) reuse the staged
    /// artifacts without cloning on each attempt.
    ///
    /// # Errors
    ///
    /// A module the device refuses to load.
    pub(crate) fn finish_load(
        &self,
        background: &Background,
        prepared: &PreparedModules,
    ) -> Result<Vec<(Key, Arc<Image>)>> {
        let device_id = prepared.device;
        let mut cached: Vec<(Key, Arc<Image>)> = prepared
            .cached
            .iter()
            .map(|(key, image, _)| (key.clone(), Arc::clone(image)))
            .collect();
        if prepared.staged.is_empty() {
            return Ok(cached);
        }

        let device = platform::Device::new(device_id)?;
        let mut loaded_now = Vec::with_capacity(prepared.staged.len());
        for (key, entry, _) in &prepared.staged {
            let (directory, module) = entry.as_ref();
            let image = ops::compute::load_staged(background, &device, module)
                .with_context(|| format!("loading module {key} from {}", directory.display()))?;
            loaded_now.push((key.clone(), Arc::new(image)));
        }

        ops::compute::catalog().install_images(device_id, &loaded_now);
        // Record keys as loaded only once every staged module has actually loaded onto the device.
        service::lock(&self.loaded).extend(loaded_now.iter().map(|(key, _)| key.clone()));
        cached.extend(loaded_now);
        Ok(cached)
    }

    /// Unloads up to `max_evict` (or all, when `None`) excess unreferenced images that a quiescent
    /// batch boundary does not keep for a re-attach, and atomically reclaims catalog entries
    /// (`request`, `named`, `staged`) that hold no device images and zero live handles.
    ///
    /// While the process stays within its GPU quota reservation (`!exceeded`), retains at most one
    /// rollback generation's worth of recently unused images (sized dynamically from the currently
    /// referenced active image working set, or `0` when idle). When `exceeded`, retains `0` so
    /// every unreferenced image is unloaded to reclaim device memory.
    pub(crate) fn reclaim_unused_images(&self, exceeded: bool, max_evict: Option<usize>) -> usize {
        ops::compute::catalog().reclaim_unused(exceeded, max_evict)
    }

    /// How many unreferenced images currently exceed the boundary retention target (`0` when
    /// `exceeded`, otherwise the active working-set size).
    pub(crate) fn excess_unused_images(&self, exceeded: bool) -> usize {
        ops::compute::catalog().excess_unused_images(exceeded)
    }

    /// Whether any loaded image is referenced by no generation: what a boundary may unload.
    pub(crate) fn holds_unused_images(&self) -> bool {
        ops::compute::catalog().holds_unused_images()
    }

    /// Unloads every image no generation references any more, between requests where no forward
    /// runs and no image is kept for a re-attach. Returns the number of images unloaded.
    pub(crate) fn release_unused_images(&self) -> usize {
        ops::compute::catalog().reclaim_unused(true, None)
    }

    /// The modules of `source` compiled for each constant set in `variants`, loaded on `device`:
    /// what a part of the engine that launches modules itself (the range markers, weight layout
    /// conversion) compiles at the start.
    ///
    /// # Errors
    ///
    /// Two constants of one module sharing a name, a compile job's failure, or a module the device
    /// does not load.
    pub(crate) fn images<S: AsRef<str>, F: AsRef<[builder::File<S>]>>(
        &self,
        background: &Background,
        device: DeviceId,
        source: &hlse::compute::Source<S, F>,
        variants: &[Vec<hlse::compute::Constant<S>>],
    ) -> Result<Vec<Arc<Image>>> {
        let requests = variants
            .iter()
            .map(|constants| {
                Ok(builder::Request::new(
                    self.jobs.key(source, constants)?,
                    source,
                    constants,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let keys: Vec<Key> = requests.iter().map(|request| request.key.clone()).collect();
        let staged = self.stage_keys(device, &keys, None, |key| {
            requests
                .iter()
                .find(|request| request.key == *key)
                .cloned()
                .with_context(|| format!("module {key} has no source"))
        })?;

        let device = platform::Device::new(device)?;
        let loaded = staged
            .iter()
            .map(|(entry, _)| {
                let (directory, module) = entry.as_ref();
                let image = ops::compute::load_staged(background, &device, module)
                    .with_context(|| format!("loading the module in {}", directory.display()))?;
                Ok(Arc::new(image))
            })
            .collect::<Result<Vec<_>>>()?;
        service::lock(&self.loaded).extend(keys);
        Ok(loaded)
    }

    /// Resolves, compiles, verifies, and stages each key of `keys` once per process via
    /// [`SingleFlight`] into [`ops::compute::catalog`], coalescing concurrent rank requests,
    /// staging missing artifacts in parallel across host threads, and observing the active epoch's
    /// [`CancelSignal`].
    fn stage_keys(
        &self,
        device: DeviceId,
        keys: &[Key],
        max_jobs: Option<usize>,
        request: impl Fn(&Key) -> Result<builder::Request> + Sync,
    ) -> Result<Vec<(Arc<StagedArtifact>, KernelHandle)>> {
        let cancel = crate::process::control::host::EpochContext::current().cancel;
        self.flight.resolve_batch_cancellable(
            ops::compute::catalog(),
            keys,
            cancel.as_deref(),
            |owned| {
                let directories =
                    self.directories(device, owned, max_jobs, cancel.as_deref(), &request)?;
                if cancel.as_deref().is_some_and(CancelSignal::is_cancelled) {
                    return Err(builder::Error::Cancelled.into());
                }
                let pairs: Vec<(&Key, PathBuf)> = owned.iter().zip(directories).collect();
                let cancel_ref = cancel.as_deref();
                service::fork_join(&pairs, |(key, directory)| {
                    if cancel_ref.is_some_and(CancelSignal::is_cancelled) {
                        return Err(builder::Error::Cancelled.into());
                    }
                    let module = ops::compute::stage(directory).with_context(|| {
                        format!("reading module {key} from {}", directory.display())
                    })?;
                    Ok::<_, anyhow::Error>((directory.clone(), Arc::new(module)))
                })
                .into_iter()
                .collect::<Result<Vec<_>>>()
            },
        )
    }

    /// The directory of each module of `keys`, in their order, for `device`, and every key
    /// recorded as loaded by the process.
    ///
    /// A key the revision's record holds is found in the cache's roots by the key alone: no
    /// compile request is made for it and no compile job runs. Any other key, and a recorded one
    /// no root holds any more (a root that was cleared, or a module whose files were altered), is
    /// found or compiled by the compile jobs from the request `request` gives for it; each one no
    /// root holds is logged as it is compiled.
    fn directories(
        &self,
        device: DeviceId,
        keys: &[Key],
        max_jobs: Option<usize>,
        cancel: Option<&CancelSignal>,
        request: impl Fn(&Key) -> Result<builder::Request>,
    ) -> Result<Vec<PathBuf>> {
        if cancel.is_some_and(CancelSignal::is_cancelled) {
            return Err(builder::Error::Cancelled.into());
        }
        let cache = self.jobs.cache();
        // Verify every key against the cache roots once in parallel across host threads rather
        // than walking and SHA-256 hashing module trees sequentially two or three times,
        // short-circuiting immediately if the epoch's cancel signal fires.
        let cached: Vec<Option<PathBuf>> = service::fork_join(keys, |key| {
            if cancel.is_some_and(CancelSignal::is_cancelled) {
                return None;
            }
            cache.find(key)
        });
        if cancel.is_some_and(CancelSignal::is_cancelled) {
            return Err(builder::Error::Cancelled.into());
        }

        let mut directories: Vec<Option<PathBuf>> = vec![None; keys.len()];
        let mut by_record = 0_usize;
        let mut found_outside_record = 0_usize;
        let mut missing_requests = Vec::new();
        let mut missing_indices = Vec::new();

        for (index, (key, hit)) in keys.iter().zip(cached).enumerate() {
            let recorded = service::lock(&self.recorded).contains(key);
            if let Some(directory) = hit {
                if recorded {
                    by_record += 1;
                } else {
                    // Non-recorded keys still require a compile request from the profile run so
                    // unknown keys fail identically even when a root holds their directory.
                    let _ = request(key)?;
                    found_outside_record += 1;
                }
                directories[index] = Some(directory);
                continue;
            }
            if recorded {
                // A committed module at the key's place that `find` refused does not verify
                // under the key the writable root holds: its files, or its seal, were altered.
                let place = cache.writable().join(key.as_str());
                if place.join(builder::COMMITTED).is_file() {
                    tracing::warn!(
                        device = device.0,
                        %key,
                        root = %cache.writable().display(),
                        "a module the revision records is in the writable root under a seal \
                         the root's key does not verify: it was altered"
                    );
                } else {
                    tracing::warn!(
                        device = device.0,
                        %key,
                        "a module the revision records is in no root of the compile cache"
                    );
                }
            }
            let req = request(key)?;
            tracing::info!(
                device = device.0,
                key = %req.key,
                source = %req.source.name(),
                "compiling a module no root of the compile cache holds"
            );
            missing_requests.push(req);
            missing_indices.push(index);
        }

        let compiled = missing_requests.len();
        if !missing_requests.is_empty() {
            let service_cancel = cancel.and_then(CancelSignal::cancellation);
            let built = self.jobs.ensure_bounded_cancellable(
                &missing_requests,
                max_jobs,
                service_cancel.as_ref(),
            )?;
            for (index, directory) in missing_indices.into_iter().zip(built) {
                directories[index] = Some(directory);
            }
        }
        tracing::info!(
            device = device.0,
            modules = keys.len(),
            by_record,
            found_outside_record,
            compiled,
            "found the modules in the compile cache"
        );

        directories
            .into_iter()
            .zip(keys)
            .map(|(directory, key)| {
                directory.with_context(|| format!("module {key} was not found"))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeSet, HashMap};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier};

    use builder::Key;
    use ops::compute::KernelCatalog;
    use platform::DeviceId;

    use super::{SingleFlight, Syncing};

    fn key(byte: char) -> Key {
        Key::parse(&byte.to_string().repeat(64)).unwrap()
    }

    fn key_index(index: usize) -> Key {
        Key::parse(&format!("{index:064x}")).unwrap()
    }

    #[test]
    fn image_cache_preserves_in_use_entries_and_evicts_oldest_unused() {
        let catalog = KernelCatalog::<u64, String>::new();
        let dev0 = DeviceId(0);
        let k1 = key('1');
        let k2 = key('2');
        let k3 = key('3');
        let k4 = key('4');

        // Insert 4 images; hold an external Arc on k1 so it stays active (strong_count == 2),
        // and install k2 last so it has the highest LRU tick among unused images.
        let active_k1 = Arc::new(1);
        catalog.install_images(dev0, &[(k1.clone(), Arc::clone(&active_k1))]);
        catalog.install_images(dev0, &[(k3.clone(), Arc::new(3))]);
        catalog.install_images(dev0, &[(k4.clone(), Arc::new(4))]);
        catalog.install_images(dev0, &[(k2.clone(), Arc::new(2))]);

        // Retaining 1 unused image (matching active count == 1) keeps k1 (active) + k2 (most
        // recently used unused), evicts k3 & k4.
        assert_eq!(catalog.reclaim_unused(false, None), 2);
        assert_eq!(catalog.cached_image_count(), 2);
        assert_eq!(catalog.entry_count(), 2);
        let ops::compute::ImageLookup { cached, missing } =
            catalog.lookup_images(dev0, &BTreeSet::from([k1.clone(), k2.clone()]));
        assert_eq!(cached.len(), 2);
        assert!(missing.is_empty());
        drop(cached);
        assert_eq!(catalog.reclaim_unused(false, None), 0);

        // A boundary whose process exceeds its reservation keeps no unused image: dropping
        // active_k1 makes k1 unused, and it goes with k2 while a referenced image stays.
        drop(active_k1);
        let held_k3 = Arc::new(3);
        catalog.install_images(dev0, &[(key('3'), Arc::clone(&held_k3))]);
        assert_eq!(catalog.reclaim_unused(true, None), 2);
        assert_eq!(catalog.cached_image_count(), 1);
        assert_eq!(catalog.entry_count(), 1);
        let lookup = catalog.lookup_images(dev0, &BTreeSet::from([key('3')]));
        assert_eq!(lookup.cached.len(), 1);
        drop(lookup);
        drop(held_k3);
    }

    #[test]
    fn prune_unused_entries_respects_per_boundary_eviction_cap() {
        let catalog = KernelCatalog::<u64, String>::new();
        let dev0 = DeviceId(0);
        // Hold 2 active images so the non-exceeded retention target (`max_unused`) is 2.
        let active_a = Arc::new(100);
        let active_b = Arc::new(101);
        catalog.install_images(
            dev0,
            &[
                (key_index(100), Arc::clone(&active_a)),
                (key_index(101), Arc::clone(&active_b)),
            ],
        );
        for index in 0..10_usize {
            catalog.install_images(dev0, &[(key_index(index), Arc::new(index as u64))]);
        }

        // First bounded wave evicts only the 3 oldest unused entries (`0, 1, 2`).
        assert_eq!(catalog.reclaim_unused(false, Some(3)), 3);
        assert_eq!(catalog.cached_image_count(), 9);
        assert_eq!(catalog.excess_unused_images(false), 5);

        // Second bounded wave evicts the next 3 oldest (`3, 4, 5`).
        assert_eq!(catalog.reclaim_unused(false, Some(3)), 3);
        assert_eq!(catalog.cached_image_count(), 6);
        assert_eq!(catalog.excess_unused_images(false), 2);

        // Final wave evicts the remaining 2 excess entries (`6, 7`), retaining `8` and `9`.
        assert_eq!(catalog.reclaim_unused(false, Some(3)), 2);
        assert_eq!(catalog.cached_image_count(), 4);
        assert_eq!(catalog.excess_unused_images(false), 0);

        let ops::compute::ImageLookup { cached, missing } =
            catalog.lookup_images(dev0, &BTreeSet::from([key_index(8), key_index(9)]));
        assert_eq!(cached.len(), 2);
        assert!(missing.is_empty());
        drop((cached, active_a, active_b));
    }

    #[test]
    fn image_cache_bounds_memory_across_repeated_generation_churn() {
        let catalog = KernelCatalog::<u64, String>::new();
        let dev0 = DeviceId(0);
        let mut active = Vec::new();

        // Simulate 200 sequential hot-update generations replacing 2 kernels per iteration: the
        // working-set retention target keeps at most one rollback generation (`active.len()`).
        for generation in 0..200_usize {
            let mut next_active = Vec::new();
            for slot in 0..2_usize {
                let k = key_index(generation * 2 + slot);
                let img = Arc::new((generation * 2 + slot) as u64);
                catalog.install_images(dev0, &[(k, Arc::clone(&img))]);
                next_active.push(img);
            }
            // Previous generation retires at commit/rollback; boundary prune runs.
            active = next_active;
            let _ = catalog.reclaim_unused(false, None);
            assert!(catalog.cached_image_count() <= active.len() * 2);
            assert!(catalog.entry_count() <= active.len() * 2);
        }
        assert_eq!(catalog.cached_image_count(), active.len() * 2);

        // Dropping the last active generation drops retention to 0 so idle memory is reclaimed.
        active.clear();
        let _ = catalog.reclaim_unused(false, None);
        assert_eq!(catalog.cached_image_count(), 0);
        assert_eq!(catalog.entry_count(), 0);
    }

    #[test]
    fn image_cache_keeps_catalog_entry_while_cached_on_any_device() {
        let catalog = KernelCatalog::<u64, String>::new();
        let shared = key('a');
        let only_dev0 = key('b');

        // Hold `shared` active on dev1, unused on dev0, and `only_dev0` unused on dev0.
        let held_dev1 = Arc::new(10);
        catalog.install_staged(&[
            (shared.clone(), Arc::new("staged-shared".to_owned())),
            (only_dev0.clone(), Arc::new("staged-dev0".to_owned())),
        ]);
        catalog.install_images(DeviceId(0), &[(shared.clone(), Arc::new(10))]);
        catalog.install_images(DeviceId(1), &[(shared.clone(), Arc::clone(&held_dev1))]);
        catalog.install_images(DeviceId(0), &[(only_dev0.clone(), Arc::new(20))]);

        assert_eq!(catalog.reclaim_unused(true, None), 2);
        // `shared` is still cached on dev1 so its catalog entry and staged artifact survive;
        // `only_dev0` is absent on all devices and unpinned so its entry is reclaimed.
        assert_eq!(catalog.cached_image_count(), 1);
        assert_eq!(catalog.entry_count(), 1);
        let (staged, pin) = catalog
            .lookup_staged_and_pin(std::slice::from_ref(&shared))
            .pop()
            .unwrap();
        assert_eq!(staged.as_deref().map(String::as_str), Some("staged-shared"));
        drop((staged, pin, held_dev1));
    }

    #[test]
    fn stage_cache_coalesces_concurrent_identical_batches_into_one_build() {
        let catalog: Arc<KernelCatalog<u64, String>> = Arc::new(KernelCatalog::new());
        let flight: Arc<SingleFlight<String>> = Arc::new(SingleFlight::new());
        let shared = vec![key('1'), key('2'), key('3')];
        let sentinels = [key('a'), key('b'), key('c')];
        let shared_builds = Arc::new(AtomicUsize::new(0));
        let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
        let in_flight = Arc::new(Barrier::new(4));

        let results = std::thread::scope(|scope| {
            let leader = {
                let catalog = Arc::clone(&catalog);
                let flight = Arc::clone(&flight);
                let shared = shared.clone();
                let shared_builds = Arc::clone(&shared_builds);
                let in_flight = Arc::clone(&in_flight);
                scope.spawn(move || {
                    flight
                        .resolve_batch(&catalog, &shared, |owned| {
                            assert_eq!(owned, shared.as_slice());
                            shared_builds.fetch_add(1, Ordering::SeqCst);
                            let _ = entered_tx.send(());
                            // Hold shared keys `InFlight` until every follower has inspected the
                            // coordinator and queued onto the same `FlightSlot`s.
                            in_flight.wait();
                            Ok(owned.iter().map(|k| format!("staged:{k}")).collect())
                        })
                        .unwrap()
                })
            };
            entered_rx.recv().unwrap();

            let shared_len = shared.len();
            let followers: Vec<_> = sentinels
                .iter()
                .map(|sentinel| {
                    let catalog = Arc::clone(&catalog);
                    let flight = Arc::clone(&flight);
                    let mut batch = shared.clone();
                    batch.push(sentinel.clone());
                    let sentinel = sentinel.clone();
                    let in_flight = Arc::clone(&in_flight);
                    scope.spawn(move || {
                        let out = flight
                            .resolve_batch(&catalog, &batch, |owned| {
                                // Only the follower's disjoint sentinel is uncached; the shared
                                // keys must have coalesced onto the leader's in-flight entries.
                                assert_eq!(owned, std::slice::from_ref(&sentinel));
                                in_flight.wait();
                                Ok(vec![format!("staged:{sentinel}")])
                            })
                            .unwrap();
                        out[..shared_len].to_vec()
                    })
                })
                .collect();

            let mut out = vec![leader.join().unwrap()];
            out.extend(followers.into_iter().map(|h| h.join().unwrap()));
            out
        });

        assert_eq!(shared_builds.load(Ordering::SeqCst), 1);
        for one in &results {
            assert_eq!(one.len(), 3);
            for ((a, _), (b, _)) in one.iter().zip(&results[0]) {
                assert!(Arc::ptr_eq(a, b));
            }
        }
    }

    #[test]
    fn stage_cache_handles_overlapping_batches_without_deadlock_or_duplication() {
        let catalog: Arc<KernelCatalog<u64, String>> = Arc::new(KernelCatalog::new());
        let flight: Arc<SingleFlight<String>> = Arc::new(SingleFlight::new());
        let built_counts: Arc<std::sync::Mutex<HashMap<Key, usize>>> =
            Arc::new(std::sync::Mutex::new(HashMap::new()));
        let k_a = key('a');
        let k_b = key('b');
        let k_c = key('c');
        let start = Arc::new(Barrier::new(2));
        // Both batches own at least one disjoint key (`k_a` vs `k_c`), so both always enter
        // `build`; synchronizing inside `build` deterministically overlaps both in-flight builds.
        let in_build = Arc::new(Barrier::new(2));

        let (res_ab, res_bc) = std::thread::scope(|scope| {
            let h1 = {
                let catalog = Arc::clone(&catalog);
                let flight = Arc::clone(&flight);
                let built_counts = Arc::clone(&built_counts);
                let start = Arc::clone(&start);
                let in_build = Arc::clone(&in_build);
                let batch = vec![k_a.clone(), k_b.clone()];
                scope.spawn(move || {
                    start.wait();
                    flight
                        .resolve_batch(&catalog, &batch, |owned| {
                            in_build.wait();
                            let mut counts = built_counts.lock().unwrap();
                            for k in owned {
                                *counts.entry(k.clone()).or_default() += 1;
                            }
                            Ok(owned.iter().map(|k| format!("v:{k}")).collect())
                        })
                        .unwrap()
                })
            };
            let h2 = {
                let catalog = Arc::clone(&catalog);
                let flight = Arc::clone(&flight);
                let built_counts = Arc::clone(&built_counts);
                let start = Arc::clone(&start);
                let in_build = Arc::clone(&in_build);
                let batch = vec![k_b.clone(), k_c.clone()];
                scope.spawn(move || {
                    start.wait();
                    flight
                        .resolve_batch(&catalog, &batch, |owned| {
                            in_build.wait();
                            let mut counts = built_counts.lock().unwrap();
                            for k in owned {
                                *counts.entry(k.clone()).or_default() += 1;
                            }
                            Ok(owned.iter().map(|k| format!("v:{k}")).collect())
                        })
                        .unwrap()
                })
            };
            (h1.join().unwrap(), h2.join().unwrap())
        });

        assert!(Arc::ptr_eq(&res_ab[1].0, &res_bc[0].0));
        let counts = built_counts.lock().unwrap();
        assert_eq!(counts.get(&k_a), Some(&1));
        assert_eq!(counts.get(&k_b), Some(&1));
        assert_eq!(counts.get(&k_c), Some(&1));
    }

    #[test]
    fn stage_cache_propagates_errors_and_recovers_on_retry_and_eviction() {
        let catalog: Arc<KernelCatalog<u64, usize>> = Arc::new(KernelCatalog::new());
        let flight: Arc<SingleFlight<usize>> = Arc::new(SingleFlight::new());
        let keys = vec![key('d'), key('e')];
        let sentinel = key('f');
        let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
        let in_flight = Arc::new(Barrier::new(2));

        let outcomes = std::thread::scope(|scope| {
            let leader = {
                let catalog = Arc::clone(&catalog);
                let flight = Arc::clone(&flight);
                let keys = keys.clone();
                let in_flight = Arc::clone(&in_flight);
                scope.spawn(move || {
                    flight.resolve_batch(&catalog, &keys, |owned| {
                        assert_eq!(owned, keys.as_slice());
                        let _ = entered_tx.send(());
                        in_flight.wait();
                        anyhow::bail!("simulated compile failure")
                    })
                })
            };
            entered_rx.recv().unwrap();
            let follower = {
                let catalog = Arc::clone(&catalog);
                let flight = Arc::clone(&flight);
                let mut batch = keys.clone();
                batch.push(sentinel.clone());
                let sentinel = sentinel.clone();
                let in_flight = Arc::clone(&in_flight);
                scope.spawn(move || {
                    flight.resolve_batch(&catalog, &batch, |owned| {
                        // Confirms `keys` are observed as `InFlight` by the follower before the
                        // leader fails, so the error is propagated via the shared `FlightSlot`.
                        assert_eq!(owned, std::slice::from_ref(&sentinel));
                        in_flight.wait();
                        Ok(vec![0usize])
                    })
                })
            };
            vec![leader.join().unwrap(), follower.join().unwrap()]
        });
        assert!(outcomes.iter().all(Result::is_err));

        // Retry after failure must succeed without stale in-flight entries blocking it.
        let calls = AtomicUsize::new(0);
        let first = flight
            .resolve_batch(&catalog, &keys, |owned| {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok((0..owned.len()).collect())
            })
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // Second request hits the catalog; once caller drops `keys[0]` handles, pruning removes
        // only `keys[0]` and leaves held `keys[1]` cached.
        let second = flight
            .resolve_batch(&catalog, &keys, |_| panic!("should hit catalog"))
            .unwrap();
        assert!(Arc::ptr_eq(&first[0].0, &second[0].0));
        assert!(Arc::ptr_eq(&first[1].0, &second[1].0));
        let keep_second = first[1].clone();
        drop(first);
        drop(second);

        assert_eq!(catalog.prune_unpinned(std::slice::from_ref(&keys[0])), 1);
        let third = flight
            .resolve_batch(&catalog, &keys, |owned| {
                assert_eq!(owned, std::slice::from_ref(&keys[0]));
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(vec![42])
            })
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(*third[0].0, 42);
        assert!(Arc::ptr_eq(&keep_second.0, &third[1].0));
    }

    #[test]
    fn a_start_that_drops_the_sync_returns_only_once_the_sync_has_ended() {
        let ended = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
        let syncing = {
            let ended = std::sync::Arc::clone(&ended);
            Syncing::of(move || {
                let _ = entered_tx.send(());
                let _ = release_rx.recv();
                ended.store(true, std::sync::atomic::Ordering::SeqCst);
                Err(builder::Error::Toolchain {
                    kind: None,
                    message: "stand-in sync".to_owned(),
                })
            })
            .unwrap()
        };

        entered_rx.recv().unwrap();
        let (dropped_tx, dropped_rx) = std::sync::mpsc::sync_channel(1);
        let dropper = std::thread::spawn(move || {
            drop(syncing);
            let _ = dropped_tx.send(());
        });
        assert!(
            dropped_rx.try_recv().is_err(),
            "drop must not return while sync is still running"
        );
        let _ = release_tx.send(());
        dropped_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("drop completes once sync finishes");
        dropper.join().unwrap();

        assert!(ended.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[test]
    fn stage_cache_evict_unused_preserves_held_entries_and_bounds_cache() {
        let catalog: KernelCatalog<u64, usize> = KernelCatalog::new();
        let flight: SingleFlight<usize> = SingleFlight::new();
        let k1 = key('1');
        let k2 = key('2');
        let k3 = key('3');

        let held = flight
            .resolve_batch(&catalog, &[k1.clone(), k2.clone()], |owned| {
                Ok((0..owned.len()).collect())
            })
            .unwrap();
        // Hold external staged Arc + handle to k1, drop k2 completely.
        let keep_k1 = held[0].clone();
        drop(held);

        assert_eq!(catalog.prune_unpinned(&[k1.clone(), k2, k3]), 1);
        assert_eq!(catalog.entry_count(), 1);
        drop(keep_k1);

        assert_eq!(catalog.prune_unpinned(std::slice::from_ref(&k1)), 1);
        assert_eq!(catalog.entry_count(), 0);
    }

    /// Concurrent co-resident epochs racing to initialize the process compiler (e.g., DP2 startup
    /// inside one resident engine process) must execute initialization exactly once and share one
    /// identical `Arc` instance.
    #[test]
    fn concurrent_compiler_init_runs_once_and_shares_instance() {
        let slot: std::sync::OnceLock<Arc<usize>> = std::sync::OnceLock::new();
        let init_lock: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let init_calls = AtomicUsize::new(0);
        let start = Barrier::new(4);

        let results: Vec<(Arc<usize>, bool)> = std::thread::scope(|scope| {
            let slot_ref = &slot;
            let lock_ref = &init_lock;
            let calls_ref = &init_calls;
            let start_ref = &start;
            let handles: Vec<_> = (0..4)
                .map(|i| {
                    scope.spawn(move || {
                        start_ref.wait();
                        super::get_or_init_shared(slot_ref, lock_ref, || {
                            let n = calls_ref.fetch_add(1, Ordering::SeqCst);
                            Ok(Arc::new(100 + i + n))
                        })
                        .unwrap()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        assert_eq!(init_calls.load(Ordering::SeqCst), 1);
        assert_eq!(results.iter().filter(|(_, reused)| !*reused).count(), 1);
        assert_eq!(results.iter().filter(|(_, reused)| *reused).count(), 3);
        for (instance, _) in &results {
            assert!(Arc::ptr_eq(instance, &results[0].0));
        }
    }

    /// Cancelling a waiting sibling epoch wakes it immediately out of `SingleFlight` without
    /// disturbing the healthy owner currently compiling the shared key.
    #[test]
    fn stage_cache_waiter_unblocks_immediately_on_own_cancel_without_failing_owner() {
        let catalog: Arc<KernelCatalog<u64, String>> = Arc::new(KernelCatalog::new());
        let flight: Arc<SingleFlight<String>> = Arc::new(SingleFlight::new());
        let shared = vec![key('a')];
        let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let (finish_tx, finish_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let waiter_cancel = Arc::new(super::CancelSignal::new().unwrap());

        std::thread::scope(|scope| {
            let owner = {
                let catalog = Arc::clone(&catalog);
                let flight = Arc::clone(&flight);
                let shared = shared.clone();
                scope.spawn(move || {
                    flight.resolve_batch_cancellable(&catalog, &shared, None, |owned| {
                        let _ = entered_tx.send(());
                        finish_rx.recv().unwrap();
                        Ok(owned.iter().map(|k| format!("ok:{k}")).collect())
                    })
                })
            };
            entered_rx.recv().unwrap();

            let waiter = {
                let catalog = Arc::clone(&catalog);
                let flight = Arc::clone(&flight);
                let shared = shared.clone();
                let cancel = Arc::clone(&waiter_cancel);
                scope.spawn(move || {
                    flight.resolve_batch_cancellable(&catalog, &shared, Some(&cancel), |_| {
                        panic!("waiter must coalesce onto owner's in-flight slot")
                    })
                })
            };

            let cancelled_at = std::time::Instant::now();
            waiter_cancel.trigger();
            let err = waiter
                .join()
                .unwrap()
                .expect_err("cancelled waiter must abort immediately");
            assert!(
                err.downcast_ref::<builder::Error>()
                    .is_some_and(|e| matches!(e, builder::Error::Cancelled)),
                "expected builder::Error::Cancelled, got {err:#}"
            );
            assert!(
                cancelled_at.elapsed() < std::time::Duration::from_secs(1),
                "waiter cancel took {:?}",
                cancelled_at.elapsed()
            );

            finish_tx.send(()).unwrap();
            let owner_out = owner.join().unwrap().unwrap();
            assert_eq!(owner_out.len(), 1);
        });
    }

    /// If the owning epoch compiling a shared key is cancelled, healthy sibling epochs waiting on
    /// that key must NOT inherit the cancellation error — they must seamlessly reclaim and compile
    /// the key themselves without losing the key's catalog entry.
    #[test]
    fn stage_cache_owner_cancel_lets_healthy_sibling_reclaim_and_succeed() {
        let catalog: Arc<KernelCatalog<u64, String>> = Arc::new(KernelCatalog::new());
        let flight: Arc<SingleFlight<String>> = Arc::new(SingleFlight::new());
        let shared = vec![key('b')];
        let sentinel = vec![key('c')];
        let owner_cancel = Arc::new(super::CancelSignal::new().unwrap());
        let (owner_entered_tx, owner_entered_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let (sibling_queued_tx, sibling_queued_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let sibling_builds = Arc::new(AtomicUsize::new(0));

        std::thread::scope(|scope| {
            let owner = {
                let catalog = Arc::clone(&catalog);
                let flight = Arc::clone(&flight);
                let shared = shared.clone();
                let cancel = Arc::clone(&owner_cancel);
                scope.spawn(move || {
                    flight.resolve_batch_cancellable(&catalog, &shared, Some(&cancel), |_| {
                        let _ = owner_entered_tx.send(());
                        sibling_queued_rx.recv().unwrap();
                        cancel.trigger();
                        Err(builder::Error::Cancelled.into())
                    })
                })
            };
            owner_entered_rx.recv().unwrap();

            let sibling = {
                let catalog = Arc::clone(&catalog);
                let flight = Arc::clone(&flight);
                let batch = vec![shared[0].clone(), sentinel[0].clone()];
                let sibling_builds = Arc::clone(&sibling_builds);
                scope.spawn(move || {
                    flight.resolve_batch_cancellable(&catalog, &batch, None, |owned| {
                        let pass = sibling_builds.fetch_add(1, Ordering::SeqCst);
                        if pass == 0 {
                            // Pass 0 owns only `sentinel`; `shared[0]` is InFlight under `owner`.
                            assert_eq!(owned, sentinel.as_slice());
                            let _ = sibling_queued_tx.send(());
                        } else {
                            // Pass 1 reclaims `shared[0]` cleanly after `owner` cancelled.
                            assert_eq!(owned, shared.as_slice());
                        }
                        Ok(owned.iter().map(|k| format!("reclaimed:{k}")).collect())
                    })
                })
            };

            let owner_err = owner
                .join()
                .unwrap()
                .expect_err("cancelled owner must return Err(Cancelled)");
            assert!(
                owner_err
                    .downcast_ref::<builder::Error>()
                    .is_some_and(|e| matches!(e, builder::Error::Cancelled))
            );

            let sibling_out = sibling
                .join()
                .unwrap()
                .expect("healthy sibling must reclaim cancelled key and succeed");
            assert_eq!(sibling_out.len(), 2);
            assert!(sibling_out[0].0.starts_with("reclaimed:"));
            assert_eq!(sibling_builds.load(Ordering::SeqCst), 2);
        });
    }

    /// Concurrent pressure reclamation on a sibling slot must never drop staged artifacts or
    /// catalog pins while another slot stages and installs images through `SingleFlight` and
    /// `KernelCatalog`, and once all slots finish, a final pressure reclaim drains to zero.
    #[test]
    fn single_flight_and_catalog_prevent_eviction_during_concurrent_compile_and_reclaim() {
        let catalog: Arc<KernelCatalog<u64, String>> = Arc::new(KernelCatalog::new());
        let flight: Arc<SingleFlight<String>> = Arc::new(SingleFlight::new());
        let keys: Vec<Key> = (1..=16).map(key_index).collect();
        let stop = Arc::new(AtomicBool::new(false));
        let dev0 = DeviceId(0);
        let dev1 = DeviceId(1);

        std::thread::scope(|scope| {
            let evictor = {
                let catalog = Arc::clone(&catalog);
                let keys = keys.clone();
                let stop = Arc::clone(&stop);
                scope.spawn(move || {
                    let mut round = 0_u64;
                    while !stop.load(Ordering::Relaxed) {
                        let k = &keys[(round as usize) % keys.len()];
                        catalog.install_images(dev1, &[(k.clone(), Arc::new(round))]);
                        let _ = catalog.reclaim_unused(true, None);
                        round = round.wrapping_add(1);
                    }
                })
            };

            let workers: Vec<_> = (0..3_usize)
                .map(|worker| {
                    let catalog = Arc::clone(&catalog);
                    let flight = Arc::clone(&flight);
                    let keys = keys.clone();
                    scope.spawn(move || {
                        for iter in 0..48_usize {
                            let start = (worker * 5 + iter) % keys.len();
                            let batch = [
                                keys[start].clone(),
                                keys[(start + 1) % keys.len()].clone(),
                            ];
                            let profile_pins: Vec<_> = batch
                                .iter()
                                .map(|k| {
                                    catalog.remember_request(
                                        k,
                                        builder::Request {
                                            key: k.clone(),
                                            source: hlse::compute::Source::Triton {
                                                module: "m".to_owned(),
                                                kernel: "k".to_owned(),
                                                files: vec![builder::File {
                                                    path: "m.py".to_owned(),
                                                    text: format!("body-{worker}-{iter}"),
                                                }],
                                            },
                                            constants: Vec::new(),
                                        },
                                    )
                                })
                                .collect();
                            let set: BTreeSet<Key> = batch.iter().cloned().collect();
                            let ops::compute::ImageLookup { cached, missing } =
                                catalog.lookup_images(dev0, &set);
                            // Drop profile pins early so only `lookup_images` / `SingleFlight`
                            // pins protect the compile requests during concurrent reclamation.
                            drop(profile_pins);
                            if !missing.is_empty() {
                                let missing_keys: Vec<Key> =
                                    missing.iter().map(|(k, _)| k.clone()).collect();
                                let staged = flight
                                    .resolve_batch_cancellable(
                                        &catalog,
                                        &missing_keys,
                                        None,
                                        |owned| {
                                            for k in owned {
                                                assert!(
                                                    catalog.request(k).is_some(),
                                                    "concurrent reclaim dropped compile request for {k}"
                                                );
                                            }
                                            Ok(owned.iter().map(|k| format!("ok:{k}")).collect())
                                        },
                                    )
                                    .unwrap();
                                assert_eq!(staged.len(), missing_keys.len());
                                let loaded: Vec<(Key, Arc<u64>)> = missing_keys
                                    .iter()
                                    .enumerate()
                                    .map(|(i, k)| (k.clone(), Arc::new((iter + i) as u64)))
                                    .collect();
                                catalog.install_images(dev0, &loaded);
                                drop(staged);
                            }
                            drop((cached, missing));
                        }
                    })
                })
                .collect();

            for worker in workers {
                worker.join().unwrap();
            }
            stop.store(true, Ordering::Relaxed);
            evictor.join().unwrap();
        });

        let _ = catalog.reclaim_unused(true, None);
        assert_eq!(catalog.cached_image_count(), 0);
        assert_eq!(catalog.entry_count(), 0);
    }

    #[test]
    fn generation_in_isolates_explicit_source_scopes() {
        let scope_a = ops::SourceScope::new();
        let scope_b = ops::SourceScope::new();
        scope_a.set_sources(Arc::new(ops::compute::Sources::of([(
            "pkg-a", "op/a.cu", "// a",
        )])));
        scope_b.set_sources(Arc::new(ops::compute::Sources::of([(
            "pkg-b", "op/b.cu", "// b",
        )])));

        let gen_a = super::generation_in(&scope_a, 1);
        let gen_b = super::generation_in(&scope_b, 2);
        assert!(gen_a.sources().file("pkg-a", "op/a.cu").is_ok());
        assert!(gen_a.sources().file("pkg-b", "op/b.cu").is_err());
        assert!(gen_b.sources().file("pkg-b", "op/b.cu").is_ok());
        assert!(gen_b.sources().file("pkg-a", "op/a.cu").is_err());
    }

    #[test]
    fn generation_fails_fast_without_scope_and_preserves_entered_build() {
        // Without an entered SourceScope, `generation` must fail fast immediately instead of
        // silently falling back to `meta_build()` or compiling `packages/builtins`.
        assert!(
            std::panic::catch_unwind(|| super::generation(1)).is_err(),
            "missing SourceScope must fail fast"
        );

        // With an entered SourceScope carrying a real device Build, `generation` preserves that
        // exact Build and Sources (never substituting `meta_build()`).
        let sources = Arc::new(ops::compute::Sources::of([(
            "test-pkg",
            "op/k.cu",
            "extern \"C\" __global__ void k() {}",
        )]));
        let real_build = Arc::new(builder::Build::new("tc-prod", "sm_100a", "test-gpu"));
        let scope = ops::SourceScope::with_build_and_sources(
            Some(Arc::clone(&real_build)),
            Some(Arc::clone(&sources)),
        );
        let entered = scope.enter();

        let prod_gen = super::generation(7);
        assert_eq!(prod_gen.number(), 7);
        assert!(prod_gen.sources().file("test-pkg", "op/k.cu").is_ok());

        let meta_scope =
            ops::SourceScope::with_build_and_sources(Some(super::meta_build()), Some(sources));
        let meta_gen = super::generation_in(&meta_scope, 7);
        let src = hlse::compute::Source::Cuda {
            module: "k".to_owned(),
            files: vec![hlse::compute::File {
                path: "k.cu".to_owned(),
                package: "test-pkg".to_owned(),
                file: "op/k.cu".to_owned(),
            }],
        };
        let key_in = |g: ops::Generation| {
            let ctx = ops::Context::meta(None);
            ctx.set_kernels(Arc::new(g));
            let _ctx_guard = ctx.enter();
            ops::compute::module_message(b"test-msg", |_| Ok((src.clone(), Vec::new())))
                .expect("module keys under meta context")
                .key()
                .to_string()
        };
        assert_ne!(
            key_in(prod_gen),
            key_in(meta_gen),
            "entered real Build must not silently degrade to meta_build"
        );

        drop(entered);
        assert!(
            std::panic::catch_unwind(|| super::generation(7)).is_err(),
            "leaving SourceScope must restore fail-fast behavior"
        );
    }

    #[test]
    fn generation_fails_fast_without_entered_scope_even_in_unit_tests() {
        assert!(
            std::panic::catch_unwind(|| super::generation(1)).is_err(),
            "generation() must fail fast without an entered ops::SourceScope in unit tests too"
        );

        let scope = ops::SourceScope::new();
        let _entered = scope.enter();
        assert_eq!(super::generation(9).number(), 9);
    }
}
