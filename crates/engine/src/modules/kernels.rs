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

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context as _, Result, bail};
use compile::{Build, Cache, Jobs, Key, Target};
use ops::Image;
use platform::DeviceId;
use proto::config::EngineArgs;

use crate::process::ranks::rank::text::Keys;

/// What compiles and loads the modules of the process's devices.
pub(crate) struct Compiler {
    jobs: Jobs,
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
/// # Errors
///
/// Devices of several models, a device the driver does not describe, a cache root that cannot
/// be created, or a host with neither a compile environment nor a root that records one.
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

    kernels::install(Some(Arc::new(jobs.build().clone())));
    let compiler = Arc::new(Compiler { jobs });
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
    /// Each module of `keys` loaded on `device`: found in the cache's roots or compiled by a
    /// compile job first.
    ///
    /// # Errors
    ///
    /// A key no profile run of this process computed, a compile job's failure, or a module the
    /// device does not load.
    pub(crate) fn load(
        &self,
        device: DeviceId,
        keys: &BTreeSet<Key>,
    ) -> Result<Vec<(Key, Arc<Image>)>> {
        let requests = keys
            .iter()
            .map(|key| {
                ops::compute::request(key).with_context(|| {
                    format!("module {key} was named by no profile run of this process")
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let directories = self
            .jobs
            .ensure(&requests)
            .context("compiling the modules the profile runs name")?;

        let device = platform::Device::new(device)?;
        keys.iter()
            .zip(directories)
            .map(|(key, directory)| {
                let image = ops::compute::load(&device, &directory).with_context(|| {
                    format!("loading module {key} from {}", directory.display())
                })?;
                Ok((key.clone(), Arc::new(image)))
            })
            .collect()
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
        let directories = self.jobs.ensure(&requests)?;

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
}
