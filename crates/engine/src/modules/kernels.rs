//! The process's kernels: the built-in kernel package as the base registry every generation
//! resolves its calls in, and the compile jobs that compile what a profile run names.
//!
//! A kernel compiles in its `launch` through `ops::compute::module`, and a forward executes only
//! while the engine prepares: each runner's profile run executes every bucket's forward on the meta
//! backend, and each call's entry of the launch table names the keys of the modules it reached
//! ([`module_keys`]). The engine compiles those keys the cache's roots lack in compile jobs, which
//! are processes of the compile environment bounded by the host's job slots and memory
//! ([`compile::Jobs`]), loads every module into the device's context ([`Compiler::load`]), and
//! serves a generation that holds them. Nothing compiles while it serves: a module a launching
//! context lacks is an error.
//!
//! The deployment's revision records the key of every module its engines loaded
//! (`EngineArgs::module_keys`, `specs/design.md` §7), so a restart of the revision finds its
//! modules by that record: a key the record holds is looked up in the cache's roots alone, with no
//! compile request and no compile job. A key outside the record goes through the compile jobs,
//! and every key the process loads is reported to the daemon ([`loaded_keys`]), which adds it to
//! the record.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context as _, Result, bail};
use compile::{Build, Cache, Jobs, Key, Target};
use ops::Image;
use ops::compute::StagedModule;
use platform::DeviceId;
use proto::config::EngineArgs;

/// The launch table keys recorded by a profile run: `(operator, entry)` pairs naming the path,
/// kernel identity, and module keys reached by each launch.
pub(crate) type Keys = std::collections::BTreeSet<(&'static str, String)>;

/// What compiles and loads the modules of the process's devices.
pub(crate) struct Compiler {
    jobs: Jobs,
    /// The keys the revision the process starts for records: each is looked up in the cache's
    /// roots by the key alone.
    recorded: BTreeSet<Key>,
    /// The key of every module the process loaded on any of its devices, which its reports state.
    loaded: Mutex<BTreeSet<Key>>,
    /// Modules already loaded into each device's primary context, retained for the process
    /// lifetime.
    ///
    /// Keeping a reference here serves two invariants during live updates on TP2+/TP4+:
    /// 1. Dropping a rolled-back or discarded generation never triggers `cuLibraryUnload` on
    ///    `cuda-reclaim` while NCCL collectives are running on the device (avoiding an AB-BA
    ///    deadlock on the CUDA driver lock, matching `NativeLibrary`'s `RTLD_NODELETE` lifetime).
    /// 2. Re-attaching a previously loaded module reuses the loaded image without touching CUDA.
    images: Mutex<HashMap<(DeviceId, Key), Arc<Image>>>,
}

/// Modules staged on the host for one device: already-loaded images reused from the process cache
/// plus newly compiled/read modules awaiting CUDA driver load ([`Compiler::finish_load`]).
pub(crate) struct PreparedModules {
    device: DeviceId,
    cached: Vec<(Key, Arc<Image>)>,
    staged: Vec<(Key, PathBuf, StagedModule)>,
}

impl PreparedModules {
    /// Whether any module still needs a CUDA driver load (`cuLibraryLoadData` /
    /// `cuKernelGetFunction`).
    pub(crate) fn needs_load(&self) -> bool {
        !self.staged.is_empty()
    }
}

/// The source tree this executable was built from, when it holds a compile environment: what
/// compiles a source the cache's roots lack. An installation without the tree serves what its
/// roots hold.
fn tree() -> Option<PathBuf> {
    let tree = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    tree.join(compile::PROJECT).is_dir().then_some(tree)
}

/// What a module of a process that holds no device is keyed for: its keys only name the modules a
/// profile run reaches, and no module of it is compiled or loaded.
fn meta_build() -> Arc<Build> {
    Arc::new(Build {
        toolchain: "meta".to_owned(),
        target: "meta".to_owned(),
        device: "meta".to_owned(),
    })
}

/// Makes the built-in kernels the process's base with modules keyed for no device, unless the
/// start set a base: what a forward on the meta backend outside a serving start resolves in.
pub(crate) fn ensure_base() {
    if !ops::has_base() {
        kernels::install(Some(meta_build()));
    }
}

/// Generation `number` of the process's base: the base a start set, or the built-in kernels keyed
/// for no device when no start set one ([`ensure_base`]). Every generation of the engine is made
/// here, so none resolves its calls in an empty registry.
pub(crate) fn generation(number: u64) -> ops::Generation {
    ensure_base();
    ops::Generation::new(number)
}

/// Sets the process's base for the epoch `launch` starts, and returns the compiler of its
/// devices; `None` for a start onto the meta device, which compiles nothing.
///
/// The devices' architecture and model key every module, so a start's devices are of one model.
/// The cache's roots and its jobs' bounds are the deployment's `compile_config`: its read-only
/// roots are searched first, in order, then its writable root, the deployment's in the user's
/// cache directory (`deployments/<name>/modules`) unless the options state one. The pinned
/// third-party sources lie in the deployment's cache directory (`pins`).
///
/// The launch's `module_keys` are the revision's record, which the compiler finds modules by.
///
/// # Errors
///
/// Devices of several models, a device the driver does not describe, a cache root that cannot
/// be created, a host with neither a compile environment nor a root that records one, or a
/// recorded key that does not read.
pub(crate) fn start(launch: &EngineArgs, meta: bool) -> Result<Option<Arc<Compiler>>> {
    if meta || launch.devices.is_empty() {
        kernels::install(Some(meta_build()));
        return Ok(None);
    }

    let mut models = BTreeSet::new();
    for &ordinal in &launch.devices {
        let device = DeviceId(ordinal as i32);
        let target = Target::arch(device.compute_capability()?)
            .with_context(|| format!("the target of {device}"))?;
        models.insert((target, device.name()?));
    }
    let (target, name) = match models.len() {
        1 => models
            .into_iter()
            .next()
            .context("a start holds a device")?,
        _ => bail!(
            "the start's devices are of several models ({models:?}); one model keys every module"
        ),
    };

    let options = &launch.engine_config.compile;
    let directory = service::deployment(&service::cache_directory()?, &launch.deployment)?;
    let writable = options
        .writable_root
        .clone()
        .unwrap_or_else(|| directory.join("modules"));
    let cache = Cache::new(options.read_only_roots.clone(), writable)?;
    // The host's job slots, which every process of the user that compiles on this host shares.
    let slots = service::RuntimeDirectory::of_user()?
        .path()
        .join("compile-jobs");
    let jobs = Jobs::new(
        cache,
        tree().as_deref(),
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
        .collect::<compile::Result<BTreeSet<Key>>>()
        .context("the module keys the revision records")?;
    tracing::info!(
        recorded = recorded.len(),
        "the revision's record names the modules its engines loaded"
    );

    kernels::install(Some(Arc::new(jobs.build().clone())));
    let compiler = Arc::new(Compiler {
        jobs,
        recorded,
        loaded: Mutex::new(BTreeSet::new()),
        images: Mutex::new(HashMap::new()),
    });
    // A process starts one epoch: its compiler is the one every later step of the start reads.
    let _ = COMPILER.set(Arc::clone(&compiler));
    Ok(Some(compiler))
}

/// The compiler of the process's devices, once its start made one.
static COMPILER: std::sync::OnceLock<Arc<Compiler>> = std::sync::OnceLock::new();

/// The compiler of the process's devices: `None` before a start of devices made one.
pub(crate) fn compiler() -> Option<&'static Compiler> {
    COMPILER.get().map(Arc::as_ref)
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

/// The keys of the modules the calls of `keys` reached: each entry of a launch table is the path
/// the call resolved to, its kernel's identity and the key of every module its launch reached
/// (`ops::call`).
///
/// # Errors
///
/// An entry that names no registered kernel, or a module key that does not read.
pub(crate) fn module_keys(keys: &Keys) -> Result<BTreeSet<Key>> {
    let mut modules = BTreeSet::new();
    for (operator, entry) in keys {
        if !entry.contains(' ') {
            bail!("a launch of `{operator}` at `{entry}` names no registered kernel");
        }
        for word in entry.split(' ').skip(2) {
            modules.insert(Key::parse(word)?);
        }
    }
    Ok(modules)
}

impl Compiler {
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
    ) -> Result<PreparedModules> {
        let mut cached = Vec::with_capacity(keys.len());
        let mut missing = Vec::new();
        {
            let images = service::lock(&self.images);
            for key in keys {
                if let Some(image) = images.get(&(device, key.clone())) {
                    cached.push((key.clone(), Arc::clone(image)));
                } else {
                    missing.push(key.clone());
                }
            }
        }
        if missing.is_empty() {
            return Ok(PreparedModules {
                device,
                cached,
                staged: Vec::new(),
            });
        }

        let directories = self
            .directories(device, &missing, |key| {
                ops::compute::request(key).with_context(|| {
                    format!("module {key} was named by no profile run of this process")
                })
            })
            .context("compiling the modules the profile runs name")?;

        let staged = missing
            .into_iter()
            .zip(directories)
            .map(|(key, directory)| {
                let module = ops::compute::stage(&directory).with_context(|| {
                    format!("reading module {key} from {}", directory.display())
                })?;
                Ok((key, directory, module))
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(PreparedModules {
            device,
            cached,
            staged,
        })
    }

    /// Loads any uncached modules in `prepared` into their device's primary context, records them
    /// in the process cache, and returns every `(Key, Arc<Image>)` requested.
    ///
    /// When [`PreparedModules::needs_load`] is false, this returns the cached images without
    /// calling CUDA.
    ///
    /// # Errors
    ///
    /// A module the device refuses to load.
    pub(crate) fn finish_load(&self, prepared: PreparedModules) -> Result<Vec<(Key, Arc<Image>)>> {
        let PreparedModules {
            device: device_id,
            mut cached,
            staged,
        } = prepared;
        if staged.is_empty() {
            return Ok(cached);
        }

        let device = platform::Device::new(device_id)?;
        let mut loaded_now = Vec::with_capacity(staged.len());
        for (key, directory, module) in staged {
            let image = ops::compute::load_staged(&device, &module)
                .with_context(|| format!("loading module {key} from {}", directory.display()))?;
            loaded_now.push((key, Arc::new(image)));
        }

        {
            let mut images = service::lock(&self.images);
            for (key, image) in &loaded_now {
                images.insert((device_id, key.clone()), Arc::clone(image));
            }
        }
        cached.extend(loaded_now);
        Ok(cached)
    }

    /// Each module of `keys` loaded on `device`: a key the revision's record holds found in the
    /// cache's roots by the key alone, any other found there or compiled by a compile job first
    /// from the request a profile run of this process named for it.
    ///
    /// # Errors
    ///
    /// A key outside the record that no profile run of this process computed, a compile job's
    /// failure, or a module the device does not load.
    pub(crate) fn load(
        &self,
        device: DeviceId,
        keys: &BTreeSet<Key>,
    ) -> Result<Vec<(Key, Arc<Image>)>> {
        let prepared = self.prepare_load(device, keys)?;
        self.finish_load(prepared)
    }

    /// The modules of `sources`, each a source and its constants, loaded on `device`: what a
    /// part of the engine that launches modules itself (the range markers) compiles at the start.
    ///
    /// # Errors
    ///
    /// Two constants of one module sharing a name, a compile job's failure, or a module the device
    /// does not load.
    pub(crate) fn images(
        &self,
        device: DeviceId,
        sources: &[(compile::Source, Vec<compile::Constant>)],
    ) -> Result<Vec<Arc<Image>>> {
        let requests = sources
            .iter()
            .map(|(source, constants)| {
                Ok(compile::Request {
                    key: self.jobs.key(source, constants)?,
                    source: *source,
                    constants: constants.clone(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let keys: Vec<Key> = requests.iter().map(|request| request.key.clone()).collect();
        let directories = self.directories(device, &keys, |key| {
            requests
                .iter()
                .find(|request| request.key == *key)
                .cloned()
                .with_context(|| format!("module {key} has no source"))
        })?;

        let device = platform::Device::new(device)?;
        directories
            .iter()
            .map(|directory| {
                let image = ops::compute::load(&device, directory)
                    .with_context(|| format!("loading the module in {}", directory.display()))?;
                Ok(Arc::new(image))
            })
            .collect()
    }

    /// The directory of each module of `keys`, in their order, for `device`, and every key
    /// recorded as loaded by the process.
    ///
    /// A key the revision's record holds is found in the cache's roots by the key alone: no
    /// compile request is made for it and no compile job runs. Any other key, and a recorded one
    /// no root holds any more (a root that was cleared), is found or compiled by the compile jobs
    /// from the request `request` gives for it; each one no root holds is logged as it is
    /// compiled.
    fn directories(
        &self,
        device: DeviceId,
        keys: &[Key],
        request: impl Fn(&Key) -> Result<compile::Request>,
    ) -> Result<Vec<PathBuf>> {
        let cache = self.jobs.cache();
        let mut directories: Vec<Option<PathBuf>> = vec![None; keys.len()];
        let mut by_record = 0_usize;
        let mut requests = Vec::new();
        let mut asked = Vec::new();
        for (index, key) in keys.iter().enumerate() {
            if self.recorded.contains(key) {
                if let Some(directory) = cache.find(key) {
                    directories[index] = Some(directory);
                    by_record += 1;
                    continue;
                }
                tracing::warn!(
                    device = device.0,
                    %key,
                    "a module the revision records is in no root of the compile cache"
                );
            }
            requests.push(request(key)?);
            asked.push(index);
        }

        // What the jobs find in a root needs no job; the rest is compiled, each logged.
        let mut compiled = 0_usize;
        for request in &requests {
            if cache.find(&request.key).is_none() {
                compiled += 1;
                tracing::info!(
                    device = device.0,
                    key = %request.key,
                    source = %request.source.name(),
                    "compiling a module no root of the compile cache holds"
                );
            }
        }
        let found = self.jobs.ensure(&requests)?;
        for (index, directory) in asked.into_iter().zip(found) {
            directories[index] = Some(directory);
        }
        tracing::info!(
            device = device.0,
            modules = keys.len(),
            by_record,
            found_outside_record = requests.len() - compiled,
            compiled,
            "found the modules in the compile cache"
        );

        service::lock(&self.loaded).extend(keys.iter().cloned());
        directories
            .into_iter()
            .zip(keys)
            .map(|(directory, key)| {
                directory.with_context(|| format!("module {key} was not found"))
            })
            .collect()
    }
}
