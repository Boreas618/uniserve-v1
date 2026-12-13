//! A model package served on a rank: the `Model` registered for the checkpoint's architecture,
//! opened in a unified wasm [`registry::Registry`] layering the deployment's module over
//! `hlse-builtins`, as the causal runner's model (`docs/architecture.md`, "Runners").
//!
//! A registered model is opened twice:
//!
//! - over extents alone ([`host::Meta`]), whose forward of one token states what the base
//!   allocates before it computes anything: each attention layer's keys and values, the
//!   hidden width, the element type and the vocabulary;
//! - on the rank ([`host::Runtime`]), its weights read through the rank's loader, where its
//!   forward runs once per captured bucket and is replayed from then on.
//!
//! A step is the model's own forward, whole: token ids in, each row's token out, the base's
//! `sample` operator's kernel choosing each row's token over the sampling record the step lends
//! ([`crate::runner::model::Sampling`]).
//!
//! A model that declares a context keyed by content takes images: the context is its encoder's
//! output, which the base computes into the rank's content staging for the prefill that writes
//! the image's block, and which lives for that prefill (`crate::runner::step::stage`). The
//! model's processor sized the image's block from its probed dimensions; the rank decodes the
//! client's container into a frame and the model's function `encode` resizes, normalizes and
//! patches it on the device and computes the rows ([`PackageModel::encode_content`]). A prefill
//! lends the context as the rows its image tokens take and their marks, with each token's rotary
//! coordinates as its positions (`hlse::context`).

mod compute;
pub(crate) mod dispatch;
mod host;
pub(crate) mod media;
pub(crate) mod processor;
mod shapes;

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};

use hlse::kernel::methods as kernel_methods;
use hlse::mesh::{DeviceMesh, Split};
use hlse::model::{Outputs, methods as model_methods};
use hlse::request::Request;
use ops::family::{ExpertOrder, ExpertShape, TextSplit, TokenHistory};
use ops::{ExpertExchange, ForwardBatch};
use proto::checkpoint::RootFile;
use registry::{
    Access, Argument, Budget, Handles, Koid, Module, ObjectEntry, Objects, Registry, koid,
};
use service::lock;
use tensor::{DType, Tensor};
use weights::CheckpointLoader;

use crate::runner::model::Sampling;
use crate::storage::context::{self, ContextLayout, StateField};
use crate::storage::pool::Blocks;
use crate::storage::pool::View;
use host::{Files, Meta, Overwritten, Replaced, Runtime};
pub(crate) use host::{element, package_element};
use platform::Background;
use shapes::{NO_REQUESTS, NO_WORKSPACE, ProbedShapes, lend_checkpoint, refused};

/// The function of a model that computes an image's rows of its context keyed by content.
const ENCODE: &str = "encode";

/// A rank that holds every part of every tensor.
const WHOLE: DeviceMesh = DeviceMesh::WHOLE;

/// The live state inside [`Loaded`]: one unified [`Registry`] (`hlse-builtins` + optional
/// deployment module), its shared [`Runtime`], and the opened model handle.
struct LoadedState {
    registry: Registry,
    host: Arc<Mutex<Runtime>>,
    model: u64,
}

/// A model's registry and the opened model's handle in it, whose calls run one at a time.
pub(crate) struct Loaded(Mutex<LoadedState>);

impl Loaded {
    fn new(registry: Registry, host: Arc<Mutex<Runtime>>, model: u64) -> Self {
        Self(Mutex::new(LoadedState {
            registry,
            host,
            model,
        }))
    }
}

impl Replaced for Loaded {
    fn has_reference(&self, key: &str) -> bool {
        let loaded = lock(&self.0);
        loaded.registry.resolves(kernel_methods::NAME, key)
    }

    fn launch_reference(
        &self,
        key: &str,
        arguments: &[Argument],
        tensors: &mut Handles<ObjectEntry>,
        launched: &mut u64,
        step: &host::Step,
    ) -> Result<Option<&'static str>, String> {
        let mut loaded = lock(&self.0);
        let reference = if loaded
            .registry
            .resolves_in_deployment(kernel_methods::NAME, key)
        {
            "module"
        } else if loaded.registry.resolves(kernel_methods::NAME, key) {
            "base"
        } else {
            return Ok(None);
        };

        let host = Arc::clone(&loaded.host);
        let (listed, lent) = lock(&host).bridge_arguments(
            arguments,
            tensors,
            loaded
                .registry
                .objects_for(kernel_methods::NAME, key)
                .handles_mut(),
        )?;
        *launched += 1;
        // The present halves the step names are kept by identity; the callee's copy of each
        // bridged tensor is another object, whose identity stands for the caller's.
        let callee = loaded
            .registry
            .objects_for(kernel_methods::NAME, key)
            .handles();
        let renamed: Vec<(Koid, Koid)> = lent
            .iter()
            .filter_map(|&(caller, there, _)| Some((koid(tensors, caller)?, koid(callee, there)?)))
            .collect();
        let made = Runtime::with_reference(&host, step, &renamed, || {
            loaded
                .registry
                .call::<_, Vec<u32>>(
                    kernel_methods::NAME,
                    key,
                    kernel_methods::LAUNCH_ARGUMENTS,
                    &listed,
                )
                .map_err(|error| error.to_string())
        });
        lock(&host).return_bridged(
            lent,
            made,
            key,
            tensors,
            loaded.registry.objects_mut().handles_mut(),
        )?;
        Ok(Some(reference))
    }
}

/// A model as the scheduler's thread asks it what each request computes next (`Model::next`): the
/// model registered for the checkpoint's architecture in `hlse-builtins` or the deployment's
/// module, opened over the checkpoint's extents alone, so the thread holds no weight.
pub(crate) struct Next {
    registry: Registry,
    host: Arc<Mutex<Meta>>,
    architecture: String,
    /// Pre-encoded `(model, Request::new(RequestId(0), None))` argument payload for `Model::next`,
    /// avoiding repeated postcard serialization on every scheduler query.
    next_input: Vec<u8>,
}

impl std::fmt::Debug for Next {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Next")
            .field("architecture", &self.architecture)
            .finish_non_exhaustive()
    }
}

/// What a model's `next` reads of a request: its prompt's tokens, the tokens it generated, the
/// positions whose results reached the host and those its steps on the device may still commit
/// (the core's record of the request), those the base has not computed yet (the rest of the
/// prompt, or the token just sampled and the drafts that follow it), and, for a media request,
/// its record (`Request::media`), whose calls are its positions.
#[derive(Clone, Debug, Default)]
pub(crate) struct Waiting {
    pub(crate) prompt: u32,
    pub(crate) generated: u32,
    pub(crate) computed: u32,
    pub(crate) in_flight: u32,
    pub(crate) uncomputed: u32,
    pub(crate) media: Option<Arc<hlse::request::Media>>,
}

impl Next {
    /// The model the deployment's `module` or the built-in packages' module `builtins` registers
    /// for the architecture of `checkpoint`, opened over the checkpoint's extents; `None` when
    /// neither registers a model for it.
    pub(crate) fn open(
        builtins: &Module,
        module: Option<&Module>,
        checkpoint: Arc<weights::Checkpoint>,
        drafts: u32,
        store: &Arc<crate::stats::Store>,
        egress: Arc<dyn registry::Egress>,
    ) -> weights::Result<Option<Self>> {
        let architecture = architecture(checkpoint.root())?;
        if !serves_architecture(builtins, module, &architecture)? {
            return Ok(None);
        }
        // A config-only checkpoint (`load_format = "dummy"`) holds no weight shards; open `Meta`
        // in `"dummy"` format so `Model::open` resolves `load/dummy` over meta extents instead of
        // querying safetensors shards on the scheduler thread.
        let load_format = if !checkpoint.is_pipeline() && checkpoint.dtypes().is_empty() {
            "dummy"
        } else {
            "safetensors"
        };
        let (objects, host) = Meta::new(Arc::clone(&checkpoint))
            .with_format(load_format)
            .with_drafts(drafts)
            .into_objects(store, egress);
        let mut registry =
            Registry::with_builtins(builtins, module, objects, Budget::MODEL).map_err(refused)?;
        if !registry.resolves(model_methods::NAME, &architecture) {
            return Ok(None);
        }

        let checkpoint = lend_checkpoint(&mut registry, &architecture)?;
        let model = registry
            .call::<_, u64>(
                model_methods::NAME,
                &architecture,
                model_methods::OPEN,
                &(checkpoint, WHOLE),
            )
            .map_err(refused)?;
        registry.downgrade_owned(Objects::TENSOR_INTERFACE);
        let view = Request::new(hlse::request::RequestId(0), None);
        let next_input = hlse::abi::encode(&(model, view)).map_err(refused)?;
        Ok(Some(Self {
            registry,
            host,
            architecture,
            next_input,
        }))
    }

    /// What the request `waiting` states computes next, with opaque request `extras` served to
    /// `Request::extra`: the function and the tokens that wait for it; `None` when the model ends
    /// the request.
    pub(crate) fn next(
        &mut self,
        waiting: Waiting,
        extras: &BTreeMap<String, String>,
    ) -> weights::Result<Option<hlse::model::Forward>> {
        lock(&self.host).begin_next(waiting, extras);
        let raw = self.registry.invoke(
            model_methods::NAME,
            &self.architecture,
            model_methods::NEXT,
            &self.next_input,
        );
        lock(&self.host).end_next(self.registry.objects_mut().handles_mut());
        let output = raw.map_err(refused)?;
        hlse::abi::decode(&output).map_err(refused)
    }

    /// The fuel the model's registry consumed since this was last asked (`Registry::take_fuel`).
    pub(crate) fn take_fuel(&mut self) -> u64 {
        self.registry.take_fuel()
    }
}

pub(crate) use crate::modules::module;

/// The loader a package's model reads `checkpoint` through, over `weights`: the checkpoint's own
/// quantization declaration resolved against its shards, so a packed weight is read in its packed
/// representation whichever model reads it.
///
/// # Errors
///
/// A declaration the checkpoint states that no operator serves, or one its shards contradict.
pub(crate) fn loader<'a>(
    checkpoint: &'a weights::Checkpoint,
    weights: &'a dyn weights::RetainedWeights,
) -> weights::Result<CheckpointLoader<'a>> {
    Ok(CheckpointLoader::new(checkpoint, weights, None))
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct CheckpointCacheKey {
    root: PathBuf,
    base: Option<PathBuf>,
    drafter: Option<PathBuf>,
    root_files: [Option<weights::FileIdentity>; 4],
    drafter_files: [Option<weights::FileIdentity>; 4],
}

impl CheckpointCacheKey {
    fn of(root: &Path, base: Option<&Path>, drafter: Option<&Path>) -> Self {
        let canonical =
            |path: &Path| std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let root_identities = |dir: &Path| {
            [
                weights::FileIdentity::of(&dir.join("config.json")).ok(),
                weights::FileIdentity::of(&dir.join("modular_model_index.json")).ok(),
                weights::FileIdentity::of(&dir.join("model.safetensors.index.json")).ok(),
                weights::FileIdentity::of(&dir.join("model.safetensors")).ok(),
            ]
        };
        let root_path = canonical(root);
        let drafter_path = drafter.map(canonical);
        let root_files = root_identities(&root_path);
        let drafter_files = drafter_path
            .as_deref()
            .map(root_identities)
            .unwrap_or_default();
        Self {
            root: root_path,
            base: base.map(canonical),
            drafter: drafter_path,
            root_files,
            drafter_files,
        }
    }
}

enum CheckpointSlot {
    Loading,
    Ready(Weak<weights::Checkpoint>),
}

/// Ownership-driven single-flight checkpoint deduplication table.
///
/// Holds only [`Weak`] references to opened [`weights::Checkpoint`] handles (strong ownership
/// lives in active epochs' [`crate::process::control::host::EpochContext`]): concurrent opens
/// share one mmap/header parse, co-resident epochs reuse live shards, and shard handles release
/// automatically as soon as the last active owner drops — with zero FD caps or `/proc/self/fd`
/// polling.
struct CheckpointRegistry {
    slots: Mutex<HashMap<CheckpointCacheKey, CheckpointSlot>>,
    ready: Condvar,
}

impl CheckpointRegistry {
    fn new() -> Self {
        Self {
            slots: Mutex::new(HashMap::new()),
            ready: Condvar::new(),
        }
    }

    fn resolve(
        &self,
        key: CheckpointCacheKey,
        open: impl Fn() -> weights::Result<weights::Checkpoint>,
    ) -> weights::Result<Arc<weights::Checkpoint>> {
        self.resolve_checked(key, open, weights::Checkpoint::is_current)
    }

    fn resolve_checked(
        &self,
        key: CheckpointCacheKey,
        open: impl Fn() -> weights::Result<weights::Checkpoint>,
        is_current: impl Fn(&weights::Checkpoint) -> bool,
    ) -> weights::Result<Arc<weights::Checkpoint>> {
        loop {
            let mut slots = lock(&self.slots);
            // Prune expired weak references opportunistically so retired checkpoints leave no
            // metadata behind.
            slots.retain(|_, slot| match slot {
                CheckpointSlot::Loading => true,
                CheckpointSlot::Ready(weak) => weak.strong_count() > 0,
            });

            match slots.get(&key) {
                Some(CheckpointSlot::Ready(weak)) => {
                    if let Some(existing) = weak.upgrade() {
                        let checked = Weak::clone(weak);
                        // Release the global registry lock before stat'ing shard files on disk so
                        // concurrent opens and cache hits never stall behind filesystem I/O.
                        drop(slots);
                        if is_current(&existing) {
                            return Ok(existing);
                        }
                        // A shard changed on disk without altering the root/index files: re-lock
                        // and remove only if the slot still points to the exact stale checkpoint we
                        // checked, so a concurrently installed fresher checkpoint is never evicted.
                        let mut slots = lock(&self.slots);
                        if matches!(
                            slots.get(&key),
                            Some(CheckpointSlot::Ready(current)) if Weak::ptr_eq(current, &checked)
                        ) {
                            slots.remove(&key);
                        }
                        continue;
                    }
                    slots.remove(&key);
                }
                Some(CheckpointSlot::Loading) => {
                    let _guard = self
                        .ready
                        .wait(slots)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    continue;
                }
                None => {}
            }

            slots.insert(key.clone(), CheckpointSlot::Loading);
            drop(slots);

            struct LoadingGuard<'a> {
                registry: &'a CheckpointRegistry,
                key: Option<CheckpointCacheKey>,
            }
            impl Drop for LoadingGuard<'_> {
                fn drop(&mut self) {
                    if let Some(key) = self.key.take() {
                        let mut slots = lock(&self.registry.slots);
                        if matches!(slots.get(&key), Some(CheckpointSlot::Loading)) {
                            slots.remove(&key);
                        }
                        self.registry.ready.notify_all();
                    }
                }
            }

            let mut guard = LoadingGuard {
                registry: self,
                key: Some(key.clone()),
            };
            let opened = open()?;
            let arc = Arc::new(opened);

            let mut slots = lock(&self.slots);
            slots.insert(key, CheckpointSlot::Ready(Arc::downgrade(&arc)));
            guard.key = None;
            self.ready.notify_all();
            return Ok(arc);
        }
    }

    #[cfg(test)]
    fn contains_live(&self, key: &CheckpointCacheKey) -> bool {
        let mut slots = lock(&self.slots);
        slots.retain(|_, slot| match slot {
            CheckpointSlot::Loading => true,
            CheckpointSlot::Ready(weak) => weak.strong_count() > 0,
        });
        matches!(slots.get(key), Some(CheckpointSlot::Ready(weak)) if weak.strong_count() > 0)
    }
}

fn checkpoint_registry() -> &'static CheckpointRegistry {
    static REGISTRY: OnceLock<CheckpointRegistry> = OnceLock::new();
    REGISTRY.get_or_init(CheckpointRegistry::new)
}

/// Classifies a checkpoint's root file: returns the leader-classified `model.root` when set,
/// otherwise classifies `model.model` directly on disk via [`RootFile::of`].
///
/// Direct engine launches (bypassing leader preparation) leave `model.root` unset while
/// [`open_checkpoint_uncached`] still classifies the directory via [`RootFile::of`]; resolving
/// through this single helper keeps media-rank processors and ingress classification consistent
/// with checkpoint loading.
pub(crate) fn resolved_root(model: &proto::config::ModelConfig) -> Option<RootFile> {
    model
        .root
        .or_else(|| RootFile::of(Path::new(&model.model)).ok())
}

fn open_checkpoint_uncached(
    root: &Path,
    base: Option<&Path>,
    drafter: Option<&Path>,
) -> weights::Result<weights::Checkpoint> {
    let checkpoint = match RootFile::of(root).map_err(unstated)? {
        RootFile::Config => weights::Checkpoint::open(root)?,
        RootFile::ModularIndex => {
            let source = weights::Source::Local(root.to_path_buf());
            let base = base.map(|base| weights::Source::Local(base.to_path_buf()));
            weights::PipelineIndex::read(&source, RootFile::ModularIndex)?
                .open(&source, base.as_ref())?
        }
    };
    let drafter = drafter.map(weights::Checkpoint::open).transpose()?;

    compose_drafter(checkpoint, drafter)
}

/// The configuration of the checkpoint at `root` and of the drafter released as a checkpoint of
/// its own at `drafter`, composed as [`open_checkpoint`] composes them, reading or mapping no
/// weight shard of either (`load_format = "dummy"`).
///
/// # Errors
///
/// A drafter that does not compose.
pub(crate) fn config_checkpoint(
    root: &Path,
    drafter: Option<&Path>,
) -> weights::Result<weights::Checkpoint> {
    compose_drafter(
        weights::Checkpoint::config_only(root),
        drafter.map(weights::Checkpoint::config_only),
    )
}

/// `checkpoint` with `drafter`, a drafter released as a checkpoint of its own, composed as its
/// component [`hlse::checkpoint::DRAFTER`]: the model reads the drafter's tensors under the
/// component's name and its files below it, each from the drafter's own shards and directory,
/// so its weights are kept under its own files (`weights::WeightKey`).
fn compose_drafter(
    checkpoint: weights::Checkpoint,
    drafter: Option<weights::Checkpoint>,
) -> weights::Result<weights::Checkpoint> {
    match drafter {
        Some(drafter) => checkpoint.with_component(hlse::checkpoint::DRAFTER, drafter),
        None => Ok(checkpoint),
    }
}

/// The checkpoint at `root` as a model package reads it, by the root file it is classified by
/// (`proto::checkpoint::RootFile::of`, the rule the leader classified the launch by): the shard
/// set of a transformers checkpoint, or the pipeline a diffusers modular pipeline's
/// `modular_model_index.json` declares, each of its components from its own directory with its
/// own shards (`weights::PipelineIndex::open`): under `root`, or under `base`, the snapshot of the base
/// release an export continues (`proto::config::ModelConfig::base`), for a component the export
/// omits. A pipeline holds no shard set at its root. A drafter released as a checkpoint of its
/// own (`drafter`, `speculative_config.model_dir`) is composed as its `drafter` component
/// ([`compose_drafter`]).
///
/// Shares open immutable shard handles and parsed headers across concurrent rank and profile loads
/// via a process-local single-flight cache, validating shard file identities so modified files are
/// never served stale.
///
/// # Errors
///
/// A directory that states neither, a pipeline component neither holds, shards that do not
/// parse, or a drafter that does not compose.
pub(crate) fn open_checkpoint(
    root: &Path,
    base: Option<&Path>,
    drafter: Option<&Path>,
) -> weights::Result<weights::Checkpoint> {
    let key = CheckpointCacheKey::of(root, base, drafter);
    let cached =
        checkpoint_registry().resolve(key, || open_checkpoint_uncached(root, base, drafter))?;
    crate::process::control::host::EpochContext::retain_checkpoint(&cached);
    cached.fresh().ok_or_else(|| weights::Error::Checkpoint {
        path: root.to_path_buf(),
        problem: "cached checkpoint cannot produce an unadapted view".to_owned(),
    })
}

/// The architecture the checkpoint at `checkpoint` states, read from the root file it is
/// classified by (`proto::checkpoint::architecture`): the first of `architectures` in a
/// transformers checkpoint's `config.json`, or the pipeline class a modular pipeline's
/// `modular_model_index.json` names (`_class_name`).
///
/// # Errors
///
/// A checkpoint that holds neither file, a file that cannot be read, or one that states no
/// architecture.
pub(crate) fn architecture(checkpoint: &Path) -> weights::Result<String> {
    proto::checkpoint::architecture(checkpoint).map_err(unstated)
}

/// A checkpoint the shared rule classifies no format or architecture of, as the model library
/// states a refusal of it.
fn unstated(error: proto::checkpoint::Error) -> weights::Error {
    use proto::checkpoint::Error;

    match error {
        Error::Io { path, source } => weights::Error::Io { path, source },
        Error::Unstated { path } => weights::Error::Checkpoint {
            path,
            problem: "it holds neither config.json nor modular_model_index.json".to_owned(),
        },
        Error::Malformed { path, problem } => weights::Error::Checkpoint { path, problem },
    }
}

/// Checks whether the deployment's `module` or the built-in packages' module `builtins`
/// registers a model for `architecture` using cached per-`Module` registration tables
/// (instantiating each module at most once per process instead of spinning up a fresh `Registry`
/// `Store` on every query).
fn serves_architecture(
    builtins: &Module,
    module: Option<&Module>,
    architecture: &str,
) -> weights::Result<bool> {
    if let Some(module) = module
        && registers(module, architecture)?
    {
        return Ok(true);
    }
    registers(builtins, architecture)
}

/// Whether `module`'s `main` registers a model for `architecture`; its registrations are read
/// once a module and kept.
fn registers(module: &Module, architecture: &str) -> weights::Result<bool> {
    Ok(module
        .registrations(Budget::MODEL)
        .map_err(refused)?
        .resolve(model_methods::NAME, architecture)
        .is_some())
}

/// The blocks the model the deployment's `module` or the built-in packages' module `builtins`
/// registers for the architecture of `checkpoint` declares (`hlse::model::Model::blocks`):
/// what the rank path places a deployment's worker groups by. The model reads the checkpoint's
/// files alone to answer; no weight is read and no rank's place is lent.
///
/// # Errors
///
/// No model registered for the architecture, or a model whose declaration fails.
pub(crate) fn blocks(
    (builtins, module): (&Module, Option<&Module>),
    checkpoint: &weights::Checkpoint,
) -> weights::Result<Vec<hlse::model::Block>> {
    let architecture = architecture(checkpoint.root())?;
    if !serves_architecture(builtins, module, &architecture)? {
        return Err(refused(format!(
            "no model is registered for {architecture}"
        )));
    }
    let opened = Arc::new(weights::Checkpoint::config_only(checkpoint.root()));
    let store = Arc::new(crate::stats::Store::new());
    let (objects, _host) = Meta::new(opened).into_objects(&store, Arc::new(registry::Unreachable));
    let mut registry =
        Registry::with_builtins(builtins, module, objects, Budget::MODEL).map_err(refused)?;
    let lent = lend_checkpoint(&mut registry, &architecture)?;

    registry
        .call(
            model_methods::NAME,
            &architecture,
            model_methods::BLOCKS,
            &lent,
        )
        .map_err(refused)
}

/// The declarative weight-adapter format the registered model declares for the architecture of
/// `checkpoint` (`hlse::model::Model::adapter_format`), or `None` when the model declares none.
///
/// # Errors
///
/// No model registered for the architecture, or a package call failure.
pub(crate) fn adapter_format(
    (builtins, module): (&Module, Option<&Module>),
    checkpoint: &weights::Checkpoint,
) -> weights::Result<Option<hlse::model::AdapterFormat>> {
    let architecture = architecture(checkpoint.root())?;
    if !serves_architecture(builtins, module, &architecture)? {
        return Err(refused(format!(
            "no model is registered for {architecture}"
        )));
    }
    let opened = Arc::new(weights::Checkpoint::config_only(checkpoint.root()));
    let store = Arc::new(crate::stats::Store::new());
    let (objects, _host) = Meta::new(opened).into_objects(&store, Arc::new(registry::Unreachable));
    let mut registry =
        Registry::with_builtins(builtins, module, objects, Budget::MODEL).map_err(refused)?;

    registry
        .call(
            model_methods::NAME,
            &architecture,
            model_methods::ADAPTER_FORMAT,
            &(),
        )
        .map_err(refused)
}

/// Whether the deployment's `module` or a model package of the built-in packages' module
/// `builtins` registers a model for `architecture`.
///
/// # Errors
///
/// A module whose `main` fails.
pub(crate) fn serves(
    builtins: &Module,
    module: Option<&Module>,
    _checkpoint: &weights::Checkpoint,
    architecture: &str,
) -> weights::Result<bool> {
    serves_architecture(builtins, module, architecture)
}

/// Where a model loads from and onto: its checkpoint with the format its weights are read in
/// (`load.format`: `auto`, `safetensors`, `dummy`, ...), the mesh of its ranks, each block's mesh
/// with the weights no block reads, and the order of its experts.
pub(crate) type Placement<'a> = (
    (&'a Arc<weights::Checkpoint>, &'a str),
    DeviceMesh,
    (&'a BTreeMap<String, DeviceMesh>, &'a [String]),
    &'a ExpertOrder,
);

/// How a model's verifications accept its drafts under `speculative` (`Checkpoint::acceptance`):
/// the deployment's rule and draft sample method, and the synthetic rule's rate at each depth.
pub(crate) fn acceptance(
    speculative: &proto::config::SpeculativeConfig,
) -> hlse::progress::Acceptance {
    hlse::progress::Acceptance {
        rule: speculative.rejection_sample_method,
        drafting: speculative.draft_sample_method,
        rates: speculative.synthetic_conditional_rates(),
    }
}

/// The model the deployment's `module` or the built-in packages' module `builtins` registers
/// for `architecture`, opened over `checkpoint` at the rank's place `mesh` and read through
/// `loader` in `load_format` (both of the placement); `bracketed` names the module functions the generation's probes
/// attach to, `drafts` states how many speculative draft tokens the deployment proposes per
/// step (`0` without speculation) and `acceptance` how its verifications accept them (the rule,
/// how the drafter drafts and the synthetic rule's rates), which the model reads when it opens,
/// on the meta device and on the rank alike
/// (`Checkpoint::drafts`, `Checkpoint::acceptance`). Both modules are the ones of one
/// generation's configuration (`proto::config::EngineConfig::builtins` and `package`).
///
/// # Errors
///
/// No model registered for the architecture, a module whose `main` or the model's `open` fails,
/// or a forward that lays out no context of every layer's keys and values.
pub(crate) fn load_with_format(
    background: &Background,
    (builtins, module): (&Module, Option<&Module>),
    architecture: &str,
    ((checkpoint, load_format), mesh, (blocks, unread), order): Placement<'_>,
    loader: &CheckpointLoader<'_>,
    bracketed: &[String],
    (drafts, acceptance): (u32, &hlse::progress::Acceptance),
) -> weights::Result<Arc<crate::package::PackageModel>> {
    let placed_in_blocks = !blocks.is_empty();
    let ProbedShapes {
        width,
        dtype,
        vocabulary,
        backings,
        history,
        routed,
        routed_blocks,
    } = shapes::cached_probe(
        (builtins, module),
        architecture,
        ((checkpoint, load_format), mesh, (blocks, unread), order),
        (drafts, acceptance),
    )?;
    let Opened {
        registry,
        tensor_host,
        model,
        kernels,
        served,
        bracketed,
        files,
        open_keys,
    } = open_with_format(
        background,
        (builtins, module),
        architecture,
        ((checkpoint, load_format), mesh, (blocks, unread), order),
        loader,
        bracketed,
        (drafts, acceptance),
    )?;
    #[derive(Debug)]
    enum BackingKind {
        Pages,
        State,
        Content,
        Rows,
    }
    let contexts: Vec<(&str, BackingKind)> = backings
        .iter()
        .map(|layout| {
            let kind = if layout.decl.by_content {
                BackingKind::Content
            } else if layout.is_paged() {
                BackingKind::Pages
            } else if !layout.fields.is_empty() {
                BackingKind::State
            } else {
                BackingKind::Rows
            };
            (layout.name.as_str(), kind)
        })
        .collect();
    let message = if module.is_some() {
        "the deployment's model package serves the checkpoint's architecture"
    } else {
        "the model package serves the checkpoint's architecture"
    };
    tracing::info!(
        %architecture,
        ?mesh,
        %load_format,
        ?contexts,
        "{message}"
    );

    if !placed_in_blocks && context::pages(&backings).is_none() {
        return Err(refused(
            "it declares no context of every layer's keys and values",
        ));
    }

    Ok(Arc::new(PackageModel {
        instance: Arc::new(Loaded::new(registry, tensor_host, model)),
        kernels,
        builtins: builtins.clone(),
        module: served,
        deployment: module.cloned(),
        bracketed,
        files,
        architecture: architecture.to_owned(),
        mesh,
        order: order.clone(),
        routed: routed.map(|routed| ExpertShape {
            // An expert's whole width: the rank holds its block of it under the mesh.
            intermediate: routed.intermediate * mesh.expert_tensor().parts,
            ..routed
        }),
        routed_blocks,
        hidden: width as u32,
        vocabulary: vocabulary as u32,
        dtype,
        history,
        acceptance: acceptance.clone(),
        backings,
        open_keys,
    }))
}

/// A model opened at the rank's place by its `Model::open` over a weight loader, before the
/// base lays out the contexts it declares: what [`load_with_format`] builds a
/// [`PackageModel`] of, and all a plan of the rank's weight loads needs of it.
pub(crate) struct Opened {
    /// The registry whose instance of the model holds it.
    registry: Registry,
    /// The host the model's open borrowed its checkpoint and tensors of.
    tensor_host: Arc<Mutex<Runtime>>,
    /// The model's handle in `registry`.
    model: u64,
    /// The kernels the base's calls on the model's behalf resolve in.
    kernels: Arc<dispatch::Kernels>,
    /// The deployment module the model's instance runs, in its probed copy where the probes
    /// attach to it.
    served: Option<Module>,
    /// The module functions the probes attach to; empty without a served deployment module.
    bracketed: Vec<String>,
    /// The checkpoint's files as the model reads them.
    files: Files,
    /// The kernels `open` launched on a meta device, which the rank compiles ahead of its load.
    open_keys: std::collections::BTreeSet<ops::LaunchRecord>,
}

/// The model of [`load_with_format`]'s arguments, opened over `loader` without the probe of its
/// shapes: every weight `loader` is asked for is one the load asks for, in the load's order,
/// since the shape probe reads no weight through it. A meta loader thereby states the rank's
/// weights at the cost of one open.
///
/// # Errors
///
/// No model registered for the architecture, or a module whose `main` or the model's `open`
/// fails.
pub(crate) fn open_with_format(
    background: &Background,
    (builtins, module): (&Module, Option<&Module>),
    architecture: &str,
    ((checkpoint, load_format), mesh, (blocks, unread), order): Placement<'_>,
    loader: &CheckpointLoader<'_>,
    bracketed: &[String],
    (drafts, acceptance): (u32, &hlse::progress::Acceptance),
) -> weights::Result<Opened> {
    if !serves_architecture(builtins, module, architecture)? {
        return Err(refused(format!(
            "no model is registered for {architecture}"
        )));
    }

    // A model of the deployment module serves in its probed copy when probes attach to its
    // functions; a deployment module that only overrides kernels still loads so cross-instance
    // `Kernel` calls reach it. The deployment's registration resolves over the built-ins', so
    // the model is the deployment's exactly when its module registers the architecture.
    let model_from_deployment = match module {
        Some(module) => registers(module, architecture)?,
        None => false,
    };
    let served = match (model_from_deployment, module) {
        (true, Some(module)) if !bracketed.is_empty() => {
            Some(module.probed(bracketed).map_err(refused)?)
        }
        (_, module) => module.cloned(),
    };
    let bracketed = match served {
        Some(_) => bracketed.to_vec(),
        None => Vec::new(),
    };
    // The kernels the base's calls on the model's behalf resolve in, from its open on: the
    // conversions and copies its loading asks the base for are kernels of these modules.
    let kernels = Arc::new(dispatch::Kernels::new(builtins, served.as_ref())?);
    let files = Files::of(checkpoint)
        .with_format(load_format)
        .without(unread);
    let tensor_host = Runtime::new(files.clone())
        .with_drafts(drafts)
        .with_acceptance(acceptance.clone())
        .bracketing(bracketed.clone())
        .placed(mesh, order.clone());
    let tensor_host = match blocks.is_empty() {
        true => tensor_host,
        false => tensor_host.placed_in(blocks.clone()),
    };
    let store = Arc::new(crate::stats::Store::new());
    let (tensor_objects, tensor_host) =
        host::runtime_objects(tensor_host, &store, Arc::new(registry::Unreachable));
    let mut registry =
        Registry::with_builtins(builtins, served.as_ref(), tensor_objects, Budget::MODEL)
            .map_err(refused)?;
    if !registry.resolves(model_methods::NAME, architecture) {
        return Err(refused(format!(
            "no model is registered for {architecture}"
        )));
    }

    let (model, finalized, open_keys) =
        Runtime::with_loader(&tensor_host, &mut registry, loader, |registry| {
            // A weight loader such as `load/dummy` may compile and launch device kernels during
            // `open`. When no execution context is installed on this thread (for example on a
            // meta/host open), install a meta context for the duration of `Model::open` and record
            // every kernel it asks for so the rank compiles them ahead of its device load.
            let fallback_ctx = ops::compute::device().is_err().then(|| {
                crate::modules::kernels::ensure_base();
                let ctx = ops::Context::meta(None);
                ctx.set_kernels(Arc::new(crate::modules::kernels::generation(0)));
                ctx.record_launches();
                ctx
            });
            let _fallback_guard = fallback_ctx.as_ref().map(ops::Context::enter);
            let entered = ops::packages::enter(Arc::clone(&kernels) as Arc<dyn ops::Packages>);
            let checkpoint = lend_checkpoint(registry, architecture)?;
            let model = registry.call::<_, u64>(
                model_methods::NAME,
                architecture,
                model_methods::OPEN,
                &(checkpoint, mesh),
            );
            let finalized = match &model {
                Ok(_) => lock(&tensor_host).finalize_open(background),
                Err(_) => Ok(()),
            };
            drop(entered);
            drop(_fallback_guard);
            let open_keys: std::collections::BTreeSet<ops::LaunchRecord> = fallback_ctx
                .as_ref()
                .map(|ctx| {
                    ctx.take_launches()
                        .into_iter()
                        .map(|record| record.key_only())
                        .collect()
                })
                .unwrap_or_default();
            Ok::<_, weights::Error>((model, finalized, open_keys))
        })?;
    // Every tensor created during `open` is published read-only from here on.
    registry.downgrade_owned(Objects::TENSOR_INTERFACE);

    finalized.map_err(refused)?;
    let model = model.map_err(refused)?;
    Ok(Opened {
        registry,
        tensor_host,
        model,
        kernels,
        served,
        bracketed,
        files,
        open_keys,
    })
}

/// The rank's place in the mesh a model package is opened at (`Model::open`), from the rank's
/// split: its tensor, pipeline and sequence splits, and its window of the routed experts,
/// which is the tensor group's own when that group holds whole experts
/// (`TextSplit::tensor_experts`) and the expert group's otherwise; `union` states that the
/// rank is a member of an expert union, whose routed layers exchange their routes.
pub(crate) fn mesh(text_split: &TextSplit, union: bool) -> DeviceMesh {
    DeviceMesh {
        tensor: text_split.tensor,
        pipeline: text_split.pipeline,
        sequence: text_split.sequence.split,
        gather: Split::WHOLE,
        projection: text_split.sequence.projection,
        experts: match text_split.tensor_experts && text_split.tensor.parts > 1 {
            true => text_split.tensor,
            false => text_split.experts,
        },
        exchange: union,
    }
}

/// The names of the fields of the layers `layers`, which every layer of an overwritten context
/// a kernel addresses by name keeps alike.
fn field_names(layers: &[Vec<StateField>]) -> Vec<String> {
    layers
        .first()
        .map(|fields| fields.iter().map(|field| field.name.clone()).collect())
        .unwrap_or_default()
}

/// The elements one request's state of each field of `layers` holds, in the fields' order,
/// which every layer of an overwritten context shares.
fn field_elements(layers: &[Vec<StateField>]) -> Vec<usize> {
    layers
        .first()
        .map(|fields| {
            fields
                .iter()
                .map(|field| field.dims.iter().product())
                .collect()
        })
        .unwrap_or_default()
}

/// Outputs of one `PackageModel::step` invocation.
pub struct StepOutput {
    /// Selected (or committed during verification) token ids.
    pub tokens: Tensor,
    /// Per-token commit flags (`[tokens]` U32, `1` = standing, `0` = rejected) on verification steps.
    pub commit: Option<Tensor>,
    /// Next-step speculative proposal.
    pub propose: Option<Proposed>,
    /// Final normalized hidden states `[tokens, hidden]`.
    pub hidden: Tensor,
}

/// The tokens a step proposes for its rows' next steps (`hlse::model::Proposal`).
pub struct Proposed {
    /// `[rows, drafts]` U32: each row's proposed tokens.
    pub tokens: Tensor,
    /// `[rows, drafts]` I32: each proposed token's parent among them, −1 for one that follows the
    /// row's next token.
    pub parents: Tensor,
    /// `[rows, drafts, vocabulary]` F32: the distribution each proposed token was drawn from;
    /// `None` for tokens chosen without one.
    pub distributions: Option<Tensor>,
}

/// A model package's model on a rank, as the causal runner computes with it.
///
/// The model's instance is soft state: a trap ends it, and the base loads the same package again in
/// a new instance and opens the model there over the tensors the first `open` read, which the host
/// keeps, so nothing is read again and the requests' contexts, which the base holds, stay as they
/// are.
pub struct PackageModel {
    /// The model's registry, whose calls run one at a time, and the opened model's handle in it.
    /// The model that replaces it in an update computes its compared calls' references in it
    /// ([`PackageModel::replaces`]).
    instance: Arc<Loaded>,
    /// The kernels of the model's modules as the base calls them: what every computation with the
    /// model, and its loading, resolves the base's calls of operators in ([`dispatch::Kernels`]).
    kernels: Arc<dispatch::Kernels>,
    /// The built-in packages' module of the generation the model was loaded for, which every
    /// registry of the model (and of the rank's runner) layers the deployment's module over.
    builtins: Module,
    /// The deployment's module (its probed copy when probes attach to its functions, which
    /// `bracketed` names), `None` when running the built-in packages alone.
    module: Option<Module>,
    /// The deployment's module, whether or not it registers the model: the module the rank's
    /// other packages (its runner) resolve in.
    deployment: Option<Module>,
    bracketed: Vec<String>,
    files: Files,
    architecture: String,
    /// The rank's place in the mesh the model is opened at, and the order its routed blocks'
    /// experts are held in.
    mesh: DeviceMesh,
    order: ExpertOrder,
    /// What the model's routed blocks state of their experts, `None` for a model that routes
    /// none.
    routed: Option<ExpertShape>,
    /// The routed blocks of the decoder stack by module path, each with its experts.
    routed_blocks: BTreeMap<String, u32>,
    hidden: u32,
    vocabulary: u32,
    dtype: DType,
    /// The ids before each entry the model's forward reads, which every step lends it.
    history: Option<TokenHistory>,
    /// How the deployment's verifications accept the model's drafts, as the model opened with it
    /// (`Checkpoint::acceptance`).
    acceptance: hlse::progress::Acceptance,
    /// What backs each context the model declares, by name, in its order.
    backings: Vec<ContextLayout>,
    /// Kernel keys recorded during a meta `Model::open` (e.g. `load/dummy`'s `fill` kernel) so
    /// the rank compiles them ahead of its device load.
    open_keys: std::collections::BTreeSet<ops::LaunchRecord>,
}

/// What one call of the model's function computes over: the batch, its token ids, the rows
/// whose logits it computes and its sampling parameters, the appended contexts its attention
/// layers read with the expert group's exchange of a model whose experts it exchanges, and the
/// buffers of the overwritten contexts of a model that declares any.
type Over<'a> = (
    &'a ForwardBatch,
    (&'a Tensor, &'a Tensor, &'a Tensor),
    (&'a [Blocks], Option<&'a ExpertExchange>),
    Option<&'a View>,
);

/// One call of a media request as a runner lends it ([`PackageModel::call_media`]).
pub struct MediaCall {
    /// The function the call runs: the one the model named for the request's call at `index`.
    pub function: String,
    /// The request's record (`Request::media`); `None` for a call no request makes
    /// (`initialize`), which is lent no request.
    pub media: Option<Arc<hlse::request::Media>>,
    /// The call's index among the request's calls (`Request::computed`, whose calls are its
    /// positions).
    pub index: u32,
    /// The prompt's ids, `[tokens]` U32, and the offsets of its one sequence, `[0, tokens]`
    /// U32, on the call's device: the batch's `ids` and `offsets`; `None` for a call of no
    /// request.
    pub ids: Option<Tensor>,
    pub offsets: Option<Tensor>,
    /// Each context's halves by its name, past read-only: the request's storage of it on the
    /// rank; `None` for a half the call is not lent.
    pub contexts: Vec<(String, Option<Tensor>, Option<Tensor>)>,
    /// The request's buffers on the rank by their names (`Model::workspace`).
    pub workspace: Vec<(String, Tensor)>,
}

/// Runs `body` against `loaded` with an RAII cleanup guard that unconditionally invokes
/// [`Runtime::end_lending`] on normal return, early `?` error, or unwind.
fn with_lending<R>(loaded: &mut LoadedState, body: impl FnOnce(&mut LoadedState) -> R) -> R {
    struct Cleanup<'a>(&'a mut LoadedState);
    impl Drop for Cleanup<'_> {
        fn drop(&mut self) {
            lock(&self.0.host).end_lending(self.0.registry.objects_mut().handles_mut());
        }
    }
    let cleanup = Cleanup(loaded);
    body(cleanup.0)
}

impl PackageModel {
    /// Kernel keys launched during a meta `Model::open` (such as `load/dummy`'s fill kernel).
    pub(crate) fn open_keys(&self) -> &std::collections::BTreeSet<ops::LaunchRecord> {
        &self.open_keys
    }

    fn call(
        &self,
        function: &str,
        over: Over<'_>,
        sampling: Option<&Sampling>,
        request_extras: &[BTreeMap<String, String>],
    ) -> weights::Result<StepOutput> {
        self.guarded(|model, loaded| {
            model.attempt(loaded, function, over, sampling, request_extras)
        })
    }

    /// `attempt` in the serving registry; when a deployment model traps, unregisters it so a
    /// covered `hlse-builtins` model takes over (or reloads a fresh deployment registry over
    /// the cached device tensors when nothing was covered beneath), and retries when no kernel
    /// had launched yet.
    fn guarded<T>(
        &self,
        mut attempt: impl FnMut(&Self, &mut LoadedState) -> weights::Result<T>,
    ) -> weights::Result<T> {
        // The base's calls on the model's behalf during the call (a host object's copy, a
        // conversion) resolve in the model's modules.
        let _packages = ops::packages::enter(self.packages());
        let mut loaded = lock(&self.instance.0);
        let first = with_lending(&mut loaded, |loaded| attempt(self, loaded));
        let Some(trap) = loaded.registry.deployment_ended() else {
            return first;
        };
        let launched = lock(&loaded.host).launched_count();
        self.reload(&mut loaded)?;
        tracing::warn!(
            architecture = %self.architecture,
            %trap,
            launched,
            "the model package trapped and was loaded again"
        );
        if launched > 0 {
            return first;
        }
        with_lending(&mut loaded, |loaded| attempt(self, loaded))
    }

    /// Encodes an opaque content input payload directly into the model's declared content context
    /// field views by invoking `Model::forward("encode")`.
    pub fn encode_content(
        &self,
        payload: &Tensor,
        fields: &[(String, Tensor)],
    ) -> weights::Result<()> {
        self.guarded(|model, loaded| {
            let handle = loaded.model;
            let (contexts, requests) = lock(&loaded.host).prepare_encode_content(
                loaded
                    .registry
                    .objects_for(model_methods::NAME, &model.architecture)
                    .handles_mut(),
                &model.backings,
                payload,
                fields,
            );

            let computed: Result<Outputs, _> = loaded.registry.call(
                model_methods::NAME,
                &model.architecture,
                model_methods::FORWARD,
                &(
                    handle,
                    ENCODE,
                    0u32,
                    hlse::model::BatchHandles::default(),
                    contexts,
                    &requests[..],
                    NO_WORKSPACE,
                ),
            );
            computed.map_err(refused).and_then(|outputs| {
                let mut host = lock(&loaded.host);
                let handles = loaded.registry.objects_mut().handles_mut();
                let returned = outputs.chosen().into_iter().chain(outputs.last_hidden());
                for tensor in returned.chain(outputs.outputs().map(|(_, tensor)| tensor)) {
                    host.take(handles, tensor.handle()).map_err(refused)?;
                }
                Ok(())
            })
        })
    }

    /// The buffers the calls of the media request `media` are lent on this rank
    /// (`Model::workspace`), as the model states them for the request's record.
    ///
    /// # Errors
    ///
    /// The model's refusal.
    pub fn workspace(
        &self,
        media: &Arc<hlse::request::Media>,
    ) -> weights::Result<Vec<hlse::model::Workspace>> {
        self.guarded(|model, loaded| {
            let handle = loaded.model;
            let record = host::Record {
                media: Some(Arc::clone(media)),
                ..host::Record::default()
            };
            let [request] = lock(&loaded.host).begin_media_call(record);
            loaded
                .registry
                .call::<_, Vec<hlse::model::Workspace>>(
                    model_methods::NAME,
                    &model.architecture,
                    model_methods::WORKSPACE,
                    &(handle, request),
                )
                .map_err(refused)
        })
    }

    /// What the model's `next` names for the media request `media`, one call in order: its
    /// plan, whose calls are its positions, each its function and the unit it states
    /// (`hlse::model::Forward::unit`). Bounded across the whole plan by `Budget::MODEL.fuel`.
    ///
    /// # Errors
    ///
    /// The model's refusal, or a plan exhausting `Budget::MODEL.fuel`.
    pub fn plan(
        &self,
        media: &Arc<hlse::request::Media>,
    ) -> weights::Result<Vec<hlse::model::Forward>> {
        self.guarded(|model, loaded| {
            let handle = loaded.model;
            let _ = loaded.registry.take_fuel();
            let mut plan = Vec::new();
            let mut fuel_used: u64 = 0;
            loop {
                let issued = u64::try_from(plan.len()).unwrap_or(u64::MAX);
                let record = host::Record {
                    media: Some(Arc::clone(media)),
                    computed: issued,
                    ..host::Record::default()
                };
                let [request] = lock(&loaded.host).begin_media_call(record);
                let next = loaded
                    .registry
                    .call::<_, Option<hlse::model::Forward>>(
                        model_methods::NAME,
                        &model.architecture,
                        model_methods::NEXT,
                        &(handle, request),
                    )
                    .map_err(refused);
                lock(&loaded.host).end_media_call();
                fuel_used = fuel_used.saturating_add(loaded.registry.take_fuel());
                match next? {
                    Some(forward) => plan.push(forward),
                    None => return Ok(plan),
                }
                if fuel_used >= Budget::MODEL.fuel {
                    return Err(refused(format!(
                        "a media request plan exhausted its {} fuel budget after {} calls",
                        Budget::MODEL.fuel,
                        plan.len()
                    )));
                }
            }
        })
    }

    /// Runs `call`, one call of a media request (`Model::forward` of a batch of that one
    /// request): the model reads the request's record and the call's index among its calls
    /// through the request it is lent, its prompt's ids, each context's halves and the
    /// request's buffers by name, and writes what it computes into them. A media call's results
    /// are what it wrote; it returns the rows of the request's buffers the call finished
    /// (`Outputs::finishing`), as `(buffer, first, rows)`.
    ///
    /// # Errors
    ///
    /// The model's refusal or a failure of what it launched.
    pub fn call_media(&self, call: &MediaCall) -> weights::Result<Vec<(String, u32, u32)>> {
        self.call_media_with_extras(call, &BTreeMap::new())
    }

    /// Like [`Self::call_media`], also exposing `extras` through `Request::extra` inside
    /// `Model::forward`.
    pub fn call_media_with_extras(
        &self,
        call: &MediaCall,
        extras: &BTreeMap<String, String>,
    ) -> weights::Result<Vec<(String, u32, u32)>> {
        self.guarded(|model, loaded| {
            let handle = loaded.model;
            let extra = if extras.is_empty() {
                std::collections::HashMap::new()
            } else {
                extras.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
            };
            let record = host::Record {
                extra,
                media: call.media.clone(),
                computed: u64::from(call.index),
                ..host::Record::default()
            };
            let (requests, inputs, contexts, workspace) = {
                let mut host = lock(&loaded.host);
                // A call of no request is lent none.
                let view = host.begin_media_call(record);
                let requests: Vec<Request> = match call.media {
                    Some(_) => view.into_iter().collect(),
                    None => Vec::new(),
                };
                let handles = loaded
                    .registry
                    .objects_for(model_methods::NAME, &model.architecture)
                    .handles_mut();
                let mut lent = |tensor: &Option<Tensor>, access| match tensor {
                    Some(tensor) => host.lend(handles, tensor.clone(), access),
                    None => 0,
                };
                let inputs: hlse::model::BatchHandles = [
                    lent(&call.ids, Access::Read),
                    0,
                    0,
                    lent(&call.offsets, Access::Read),
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ];
                let contexts: Vec<(String, u32, u32)> = call
                    .contexts
                    .iter()
                    .map(|(name, past, present)| {
                        (
                            name.clone(),
                            lent(past, Access::Read),
                            lent(present, Access::Write),
                        )
                    })
                    .collect();
                let workspace: Vec<(String, u32)> = call
                    .workspace
                    .iter()
                    .map(|(name, tensor)| {
                        (name.clone(), lent(&Some(tensor.clone()), Access::Write))
                    })
                    .collect();
                (requests, inputs, contexts, workspace)
            };

            let computed: Result<Outputs, _> = loaded.registry.call(
                model_methods::NAME,
                &model.architecture,
                model_methods::FORWARD,
                &(
                    handle,
                    call.function.as_str(),
                    0u32,
                    inputs,
                    contexts,
                    &requests[..],
                    workspace,
                ),
            );
            computed.map_err(refused).and_then(|outputs| {
                let mut host = lock(&loaded.host);
                let handles = loaded.registry.objects_mut().handles_mut();
                let returned = outputs.chosen().into_iter().chain(outputs.last_hidden());
                for tensor in returned.chain(outputs.outputs().map(|(_, tensor)| tensor)) {
                    host.take(handles, tensor.handle()).map_err(refused)?;
                }
                Ok(outputs
                    .finished()
                    .map(|(buffer, first, rows)| (buffer.to_owned(), first, rows))
                    .collect())
            })
        })
    }

    /// Opens a fresh Wasm instance for `self` over a pre-populated `host` (holding already-cached
    /// device weights from `open`), carrying forward any `taken_down` kernels and binding base
    /// operator calls during `Model::open` to `packages`.
    fn open_cached_instance(
        &self,
        host: Runtime,
        taken_down: &[(String, String)],
        packages: Arc<dyn ops::Packages>,
    ) -> weights::Result<LoadedState> {
        let store = Arc::new(crate::stats::Store::new());
        let (objects, host) = host::runtime_objects(host, &store, Arc::new(registry::Unreachable));
        let mut registry =
            Registry::with_builtins(&self.builtins, self.module.as_ref(), objects, Budget::MODEL)
                .map_err(refused)?;
        for (interface, key) in taken_down {
            registry.take_down(interface, key);
        }
        // Isolate `Model::open` from any enclosing `examine` / `capture` context so reopening
        // over cached tensors never records `open`'s weight-loading operator calls into the
        // caller's launch table, touches a capture stream, panics when no `SourceScope` is
        // entered, or resolves hot-updated open-time kernel sources against stale gen-0
        // `SourceScope::sources()`.
        let open_ctx = ops::Context::meta(None);
        let open_kernels = ops::current_scope()
            .map(|scope| crate::modules::kernels::generation_in(&scope, 0))
            .unwrap_or_else(|| crate::modules::kernels::detached_meta_generation(0));
        open_ctx.set_kernels(Arc::new(open_kernels));
        let open_guard = open_ctx.enter();
        let entered = ops::packages::enter(packages);
        let reopen_guard = host::enter_cached_reopen();
        let model = Runtime::with_lending(&host, &mut registry, |registry| {
            let checkpoint = lend_checkpoint(registry, &self.architecture)?;
            registry
                .call::<_, u64>(
                    model_methods::NAME,
                    &self.architecture,
                    model_methods::OPEN,
                    &(checkpoint, self.mesh),
                )
                .map_err(refused)
        });
        drop(reopen_guard);
        drop(entered);
        drop(open_guard);
        registry.downgrade_owned(Objects::TENSOR_INTERFACE);
        let model = model?;
        Ok(LoadedState {
            registry,
            host,
            model,
        })
    }

    /// Recovers after a deployment model trap by reloading a fresh instance of `self.module` over
    /// the cached device weights from `open` without rereading any checkpoint files.
    fn reload(&self, loaded: &mut LoadedState) -> weights::Result<()> {
        let host = lock(&loaded.host).reopened_from(
            self.files.clone(),
            self.bracketed.clone(),
            self.mesh,
            self.order.clone(),
        );
        let taken_down = loaded.registry.taken_down().to_vec();
        *loaded = self.open_cached_instance(host, &taken_down, self.packages())?;
        Ok(())
    }

    /// Creates an independent `PackageModel` owning both a fresh Wasm model instance and an
    /// independent [`dispatch::Kernels`] store opened over this model's already-cached device
    /// weights (zero checkpoint I/O, zero GPU weight duplication), eliminating shared Wasm store
    /// mutexes and `Runtime::axes` aliasing between serving workers and background capture/plan
    /// threads.
    pub fn clone_instance(&self) -> weights::Result<Arc<Self>> {
        let kernels = Arc::new(self.kernels.clone_instance()?);
        let (host, taken_down) = {
            let loaded = lock(&self.instance.0);
            let host = lock(&loaded.host).cloned_from(
                self.files.clone(),
                self.bracketed.clone(),
                self.mesh,
                self.order.clone(),
            );
            (host, loaded.registry.taken_down().to_vec())
        };
        let packages = Arc::clone(&kernels) as Arc<dyn ops::Packages>;
        let state = self.open_cached_instance(host, &taken_down, packages)?;
        Ok(Arc::new(Self {
            instance: Arc::new(Loaded(Mutex::new(state))),
            kernels,
            builtins: self.builtins.clone(),
            module: self.module.clone(),
            deployment: self.deployment.clone(),
            bracketed: self.bracketed.clone(),
            files: self.files.clone(),
            architecture: self.architecture.clone(),
            mesh: self.mesh,
            order: self.order.clone(),
            routed: self.routed,
            routed_blocks: self.routed_blocks.clone(),
            hidden: self.hidden,
            vocabulary: self.vocabulary,
            dtype: self.dtype,
            history: self.history,
            acceptance: self.acceptance.clone(),
            backings: self.backings.clone(),
            open_keys: self.open_keys.clone(),
        }))
    }

    /// One call of `function` in the registry `loaded`.
    fn attempt(
        &self,
        loaded: &mut LoadedState,
        function: &str,
        (batch, (ids, logits, parameters), (pages, exchange), state): Over<'_>,
        record: Option<&Sampling>,
        request_extras: &[BTreeMap<String, String>],
    ) -> weights::Result<StepOutput> {
        let model = loaded.model;
        let host_arc = Arc::clone(&loaded.host);
        let (inputs, contexts, requests, appended, overwritten) = {
            let mut host = lock(&host_arc);
            let handles = loaded
                .registry
                .objects_for(model_methods::NAME, &self.architecture)
                .handles_mut();
            let positions = &batch.positions;
            let parents = match &batch.parents {
                Some(parents) => host.lend(handles, parents.clone(), Access::Read),
                None => 0,
            };
            let draws = match &batch.draws {
                Some(draws) => host.lend(handles, draws.clone(), Access::Read),
                None => 0,
            };
            let following = match &batch.following {
                Some(following) => host.lend(handles, following.clone(), Access::Read),
                None => 0,
            };
            // The slots' draft distributions, read in place by a verification's acceptance.
            let draft = match &batch.draft {
                Some(draft) => host.lend(handles, draft.clone(), Access::Read),
                None => 0,
            };
            let draft_rows = match &batch.draft_rows {
                Some(rows) => host.lend(handles, rows.clone(), Access::Read),
                None => 0,
            };
            let inputs: hlse::model::BatchHandles = [
                host.lend(handles, ids.clone(), Access::Read),
                parents,
                host.lend(handles, positions.clone(), Access::Read),
                host.lend(handles, batch.query_offsets.clone(), Access::Read),
                host.lend(handles, logits.clone(), Access::Read),
                draws,
                host.lend(handles, parameters.clone(), Access::Read),
                following,
                draft,
                draft_rows,
            ];

            let mut first = 0;
            let mut page_index = 0usize;
            let mut overwritten = Vec::new();
            let mut kept = None;
            let mut appended = Vec::new();
            let mut contexts: Vec<(String, u32, u32)> = Vec::with_capacity(self.backings.len());
            // The present half of a context names the context's writes of this step: a tensor
            // of no bytes, lent writable, through which the kernels ask for the fields they
            // write (`context::pages`, `context::field`). The base's control data (the slots,
            // the block tables, the lengths) is lent only read-only, inside those fields and as
            // the past half; no handle lends it writable.
            let marker = || Runtime::present(batch.seq_lens.device()).map_err(refused);
            for ctx in &self.backings {
                let name = &ctx.name;
                let (past, present) = if ctx.is_content() {
                    let lent = match &batch.content {
                        Some(content) => {
                            let present = host.lend(handles, content.marks.clone(), Access::Write);
                            let identity = koid(handles, present).ok_or_else(|| {
                                refused(format!("its content context `{name}` names no tensor"))
                            })?;
                            host.lend_content(
                                identity,
                                content
                                    .fields
                                    .iter()
                                    .map(|(name, t)| (name.clone(), t.clone(), Access::Read))
                                    .collect(),
                            );
                            (0, present)
                        }
                        None => (0, 0),
                    };
                    contexts.push((name.clone(), lent.0, lent.1));
                    continue;
                } else if ctx.is_paged() {
                    let blocks = pages.get(page_index).ok_or_else(|| {
                        refused(format!(
                            "its appended context `{name}` needs cache group {page_index}, and \
                             the runner lent {}",
                            pages.len()
                        ))
                    })?;
                    page_index += 1;
                    let past = host.lend(handles, batch.seq_lens.clone(), Access::Read);
                    let present = host.lend(handles, marker()?, Access::Write);
                    let identity = koid(handles, present).ok_or_else(|| {
                        refused(format!("the present half of `{name}` names no tensor"))
                    })?;
                    appended.push((identity, blocks, field_names(&ctx.fields)));
                    contexts.push((name.clone(), past, present));
                    continue;
                } else if ctx.is_overwrite() {
                    let layers = &ctx.fields;
                    let fields = layers.first().map_or(0, Vec::len);
                    let row = first;
                    first += layers.len() * fields;
                    match (state, &batch.state_pages) {
                        (Some(_), Some(pages)) => {
                            let present = host.lend(handles, marker()?, Access::Write);
                            let identity = koid(handles, present).ok_or_else(|| {
                                refused(format!("the present half of `{name}` names no tensor"))
                            })?;
                            overwritten.push(Overwritten {
                                present: identity,
                                row,
                                fields: field_names(layers),
                                elements: field_elements(layers),
                                dtypes: layers
                                    .first()
                                    .map(|fields| fields.iter().map(|field| field.dtype).collect())
                                    .unwrap_or_default(),
                            });
                            contexts.push((
                                name.clone(),
                                host.lend(handles, pages.clone(), Access::Read),
                                present,
                            ));
                            continue;
                        }
                        _ => (batch.seq_lens.clone(), marker()?),
                    }
                } else {
                    (batch.seq_lens.clone(), marker()?)
                };
                let present = host.lend(handles, present, Access::Write);
                if ctx.ephemeral {
                    kept = koid(handles, present);
                }
                contexts.push((
                    name.clone(),
                    host.lend(handles, past, Access::Read),
                    present,
                ));
            }

            if appended.is_empty() {
                return Err(refused(format!(
                    "it declares no context of the keys and values its {function} writes"
                )));
            }
            host.lend_rows(kept);
            let requests = if request_extras.is_empty() {
                Vec::new()
            } else {
                let records = request_extras
                    .iter()
                    .map(|extras| host::Record {
                        extra: extras.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
                        ..host::Record::default()
                    })
                    .collect();
                host.begin_requests(records)
            };
            (inputs, contexts, requests, appended, overwritten)
        };

        let lent_requests: &[Request] = if requests.is_empty() {
            NO_REQUESTS
        } else {
            &requests[..]
        };
        Runtime::with_step(
            &host_arc,
            batch,
            appended,
            exchange,
            (state, overwritten),
            record,
            || {
                let mut ops_fault = host::capture_ops_fault();
                let computed: Result<Outputs, _> = loaded.registry.call(
                    model_methods::NAME,
                    &self.architecture,
                    model_methods::FORWARD,
                    &(
                        model,
                        function,
                        0u32,
                        inputs,
                        contexts,
                        lent_requests,
                        NO_WORKSPACE,
                    ),
                );
                let computed = match computed {
                    Ok(outputs) => Ok(outputs),
                    Err(error) => match ops_fault.take() {
                        Some(captured) => Err(weights::Error::Ops(captured)),
                        None => Err(refused(error)),
                    },
                };
                computed.and_then(|outputs| {
                    let mut host = lock(&loaded.host);
                    let handles = loaded.registry.objects_mut().handles_mut();
                    let returned = outputs.last_hidden().map(hlse::tensor::Tensor::handle);
                    if let Some(copied) = host.kept_rows()
                        && Some(copied) != returned
                    {
                        return Err(refused(format!(
                            "its {function} keeps other rows than the hidden states it returns"
                        )));
                    }

                    let take = |host: &mut Runtime,
                                handles: &mut Handles<ObjectEntry>,
                                tensor: Option<&hlse::tensor::Tensor>,
                                what| {
                        tensor
                            .ok_or_else(|| refused(format!("its {function} stated no {what}")))
                            .and_then(|tensor| host.take(handles, tensor.handle()).map_err(refused))
                    };
                    let tokens = take(&mut host, handles, outputs.chosen(), "tokens")?;
                    let hidden = take(&mut host, handles, outputs.last_hidden(), "hidden states")?;
                    let commit = outputs
                        .committed()
                        .map(|tensor| host.take(handles, tensor.handle()).map_err(refused))
                        .transpose()?;
                    let propose = outputs
                        .proposal()
                        .map(|proposal| {
                            let prop_tokens = host
                                .take(handles, proposal.tokens.handle())
                                .map_err(refused)?;
                            let prop_parents = host
                                .take(handles, proposal.parents.handle())
                                .map_err(refused)?;
                            let distributions = proposal
                                .distributions
                                .as_ref()
                                .map(|tensor| host.take(handles, tensor.handle()).map_err(refused))
                                .transpose()?;
                            Ok::<_, weights::Error>(Proposed {
                                tokens: prop_tokens,
                                parents: prop_parents,
                                distributions,
                            })
                        })
                        .transpose()?;
                    for (_, tensor) in outputs.outputs() {
                        host.take(handles, tensor.handle()).map_err(refused)?;
                    }
                    Ok(StepOutput {
                        tokens,
                        commit,
                        propose,
                        hidden,
                    })
                })
            },
        )
    }

    /// Computes logits from final normalized hidden rows via `Model::compute_logits`.
    pub fn compute_logits(&self, hidden: &Tensor) -> weights::Result<Tensor> {
        self.guarded(|model, loaded| {
            let handle = loaded.model;
            let lent = lock(&loaded.host).prepare_logits(
                loaded
                    .registry
                    .objects_for(model_methods::NAME, &model.architecture)
                    .handles_mut(),
                hidden,
            );

            let computed: Result<u32, _> = loaded.registry.call(
                model_methods::NAME,
                &model.architecture,
                model_methods::COMPUTE_LOGITS,
                &(handle, lent),
            );
            computed.map_err(refused).and_then(|logits| {
                lock(&loaded.host)
                    .take(loaded.registry.objects_mut().handles_mut(), logits)
                    .map_err(refused)
            })
        })
    }

    /// Runs one step of the model's `function` (`"forward"` or `"verify"`) over `batch`, its
    /// appended contexts `pages`, optional overwritten state and expert exchange, and the sampling
    /// record its `sample` operator's kernel chooses the rows' tokens under (`None` where the step
    /// takes each row's largest logit by the model's own selection).
    pub fn step(
        &self,
        function: &str,
        batch: &ForwardBatch,
        inputs: (&Tensor, &Tensor, &Tensor),
        (pages, state, exchange): (&[Blocks], Option<&View>, Option<&ExpertExchange>),
        sampling: Option<&Sampling>,
    ) -> weights::Result<StepOutput> {
        self.call(
            function,
            (batch, inputs, (pages, exchange), state),
            sampling,
            &[],
        )
    }

    /// Like [`Self::step`], also lending per-row request extras so eager/non-captured callers can
    /// read `Request::extra` inside `Model::forward` without perturbing bucketed CUDA graphs.
    pub fn step_with_extras(
        &self,
        function: &str,
        batch: &ForwardBatch,
        inputs: (&Tensor, &Tensor, &Tensor),
        (pages, state, exchange): (&[Blocks], Option<&View>, Option<&ExpertExchange>),
        sampling: Option<&Sampling>,
        request_extras: &[BTreeMap<String, String>],
    ) -> weights::Result<StepOutput> {
        self.call(
            function,
            (batch, inputs, (pages, exchange), state),
            sampling,
            request_extras,
        )
    }

    /// Partitions the forwards that follow along `axes`, in the order their collectives address
    /// them (`Runtime::position`): the axes of the block of the function they compute, which
    /// the runner binds before each forward of it; `None` for a forward of one axis.
    pub(crate) fn partition(&self, axes: Option<Vec<hlse::mesh::Axis>>) {
        let loaded = lock(&self.instance.0);
        lock(&loaded.host).partition(axes);
    }

    pub fn hidden(&self) -> u32 {
        self.hidden
    }

    pub fn vocabulary(&self) -> u32 {
        self.vocabulary
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn contexts(&self) -> Vec<ContextLayout> {
        self.backings.clone()
    }

    pub fn experts(&self) -> Option<ExpertShape> {
        self.routed
    }

    pub fn expert_layers(&self) -> BTreeMap<String, u32> {
        self.routed_blocks.clone()
    }

    pub fn token_history(&self) -> Option<TokenHistory> {
        self.history
    }

    /// Whether the request slots keep the distributions the model's proposed drafts were drawn
    /// from, which its verifications read in place (`Acceptance::keeps_distributions`).
    pub fn keeps_distributions(&self) -> bool {
        self.acceptance.keeps_distributions()
    }

    /// Whether the model's drafter draws its drafts (`Drafting::Sampled`), each by a draw the
    /// step prepares beside the token's own (`PrepareArgs::draws`, the drafter's stage).
    pub fn draws_drafts(&self) -> bool {
        self.acceptance.drafting == hlse::progress::Drafting::Sampled
    }

    pub fn content_context(&self) -> Option<&ContextLayout> {
        self.backings.iter().find(|ctx| ctx.is_content())
    }

    /// The deployment's module of the generation the model was loaded for, whether or not it
    /// registers the model: what the rank's runner resolves in over [`PackageModel::builtins`].
    pub fn module(&self) -> Option<Module> {
        self.deployment.clone()
    }

    /// The built-in packages' module of the generation the model was loaded for.
    pub fn builtins(&self) -> &Module {
        &self.builtins
    }

    pub fn replaces(&self, serving: &Arc<PackageModel>) {
        let replaced = Some(Arc::clone(&serving.instance) as Arc<dyn Replaced>);
        let loaded = lock(&self.instance.0);
        lock(&loaded.host).replace(replaced.as_ref());
        self.kernels.replaces(&serving.kernels);
    }

    /// The kernels the base's calls on the model's behalf resolve in: what a computation with the
    /// model enters (`ops::packages::enter`).
    pub fn packages(&self) -> Arc<dyn ops::Packages> {
        Arc::clone(&self.kernels) as Arc<dyn ops::Packages>
    }

    /// Creates an independent [`ops::Packages`] instance over this model's compiled modules so
    /// background capture/planning threads never contend on the serving worker's `Kernels` mutex.
    pub fn clone_packages(&self) -> weights::Result<Arc<dyn ops::Packages>> {
        Ok(Arc::new(self.kernels.clone_instance()?) as Arc<dyn ops::Packages>)
    }

    /// The answer of the model's packages to the query `Q`, decided on the host by the kernel
    /// registered at the most specific path covering `Q::KERNEL` (`hlse::kernel::Kernel::query`).
    ///
    /// # Errors
    ///
    /// No package kernel answers `Q`, or the kernel's refusal.
    pub fn query<Q: hlse::kernel::Query>(&self, arguments: &Q::Args) -> weights::Result<Q::Answer> {
        self.kernels.query::<Q>(arguments).map_err(refused)
    }
}

#[cfg(test)]
mod tests {
    use super::open_checkpoint;

    #[test]
    fn open_checkpoint_caches_immutable_shards_and_reopens_on_disk_change() {
        let dir = tempfile::tempdir().unwrap();
        let write_shard = |bytes: &[u8]| {
            let mut tensors = std::collections::HashMap::new();
            tensors.insert(
                "w".to_owned(),
                safetensors::tensor::TensorView::new(
                    safetensors::Dtype::U8,
                    vec![bytes.len()],
                    bytes,
                )
                .unwrap(),
            );
            safetensors::serialize_to_file(&tensors, None, &dir.path().join("model.safetensors"))
                .unwrap();
        };
        std::fs::write(dir.path().join("config.json"), r#"{"architectures":["M"]}"#).unwrap();
        write_shard(&[1, 2, 3, 4]);

        let first = open_checkpoint(dir.path(), None, None).unwrap();
        let second = open_checkpoint(dir.path(), None, None).unwrap();
        assert_eq!(first.fingerprint().unwrap(), second.fingerprint().unwrap());
        assert_eq!(first.read("w").unwrap(), vec![1, 2, 3, 4]);
        // Independent read tracking across cached views.
        assert!(second.reading().0.is_empty());

        // Replacing the shard invalidates the cache and reads the new bytes.
        write_shard(&[9, 8, 7, 6, 5, 4]);
        let third = open_checkpoint(dir.path(), None, None).unwrap();
        assert_ne!(third.fingerprint().unwrap(), first.fingerprint().unwrap());
        assert_eq!(third.read("w").unwrap(), vec![9, 8, 7, 6, 5, 4]);
    }

    #[test]
    fn open_checkpoint_retains_within_epoch_scope_and_reclaims_weak_on_exit() {
        let dir = tempfile::tempdir().unwrap();
        let mut tensors = std::collections::HashMap::new();
        let bytes = [1_u8, 2, 3, 4];
        tensors.insert(
            "w".to_owned(),
            safetensors::tensor::TensorView::new(safetensors::Dtype::U8, vec![bytes.len()], &bytes)
                .unwrap(),
        );
        std::fs::write(dir.path().join("config.json"), r#"{"architectures":["M"]}"#).unwrap();
        safetensors::serialize_to_file(&tensors, None, &dir.path().join("model.safetensors"))
            .unwrap();

        let key = super::CheckpointCacheKey::of(dir.path(), None, None);
        let scope = crate::process::control::host::EpochContext::default().with_checkpoint_scope();
        {
            let _entered = scope.enter();
            let first = open_checkpoint(dir.path(), None, None).unwrap();
            let second = open_checkpoint(dir.path(), None, None).unwrap();
            assert_eq!(first.fingerprint().unwrap(), second.fingerprint().unwrap());
            drop(first);
            drop(second);
            // Still retained by the active epoch scope while the epoch lives.
            assert!(super::checkpoint_registry().contains_live(&key));
        }
        // Dropping the epoch's `EpochContext` drops its retained checkpoint handles, allowing the
        // weak registry entry to reclaim its mmaps and file descriptors automatically.
        drop(scope);
        assert!(!super::checkpoint_registry().contains_live(&key));
    }

    fn write_test_checkpoint(dir: &std::path::Path, bytes: &[u8]) {
        let mut tensors = std::collections::HashMap::new();
        tensors.insert(
            "w".to_owned(),
            safetensors::tensor::TensorView::new(safetensors::Dtype::U8, vec![bytes.len()], bytes)
                .unwrap(),
        );
        std::fs::write(dir.join("config.json"), r#"{"architectures":["M"]}"#).unwrap();
        safetensors::serialize_to_file(&tensors, None, &dir.join("model.safetensors")).unwrap();
    }

    /// `CheckpointRegistry::resolve` must drop the global `slots` mutex before executing
    /// `is_current()` so concurrent resolves on the same or other checkpoints proceed without
    /// waiting on filesystem `stat()` calls.
    #[test]
    fn checkpoint_registry_checks_freshness_outside_slots_lock() {
        use std::sync::{Arc, Barrier};

        let dir_a = tempfile::tempdir().unwrap();
        let dir_b = tempfile::tempdir().unwrap();
        write_test_checkpoint(dir_a.path(), &[1, 2, 3, 4]);
        write_test_checkpoint(dir_b.path(), &[5, 6, 7, 8]);

        let registry = Arc::new(super::CheckpointRegistry::new());
        let key_a = super::CheckpointCacheKey::of(dir_a.path(), None, None);
        let key_b = super::CheckpointCacheKey::of(dir_b.path(), None, None);

        // Seed `key_a` and keep a strong reference alive so the next resolve hits `Ready`.
        let seeded_a = registry
            .resolve(key_a.clone(), || weights::Checkpoint::open(dir_a.path()))
            .unwrap();

        let entered_check = Arc::new(Barrier::new(2));
        let release_check = Arc::new(Barrier::new(2));

        let reg_a = Arc::clone(&registry);
        let key_a_thread = key_a.clone();
        let path_a = dir_a.path().to_path_buf();
        let entered_a = Arc::clone(&entered_check);
        let release_a = Arc::clone(&release_check);
        let handle = std::thread::spawn(move || {
            reg_a
                .resolve_checked(
                    key_a_thread,
                    || weights::Checkpoint::open(&path_a),
                    |cp| {
                        entered_a.wait();
                        release_a.wait();
                        cp.is_current()
                    },
                )
                .unwrap()
        });

        // Wait until thread A is inside `is_current()`. If `slots` were still locked, both
        // resolves below would deadlock before reaching `release_check.wait()`.
        entered_check.wait();
        let resolved_b = registry
            .resolve(key_b, || weights::Checkpoint::open(dir_b.path()))
            .unwrap();
        let resolved_a_concurrent = registry
            .resolve(key_a, || weights::Checkpoint::open(dir_a.path()))
            .unwrap();
        release_check.wait();

        let resolved_a = handle.join().unwrap();
        assert!(Arc::ptr_eq(&seeded_a, &resolved_a));
        assert!(Arc::ptr_eq(&seeded_a, &resolved_a_concurrent));
        assert_eq!(resolved_b.read("w").unwrap(), vec![5, 6, 7, 8]);
    }

    /// When two threads observe a stale checkpoint outside the lock, the thread that loses the
    /// race must verify `Weak::ptr_eq` after re-locking so it never evicts the fresher checkpoint
    /// installed concurrently, and instead loops to adopt that fresher checkpoint without reopening.
    #[test]
    fn checkpoint_registry_stale_eviction_preserves_concurrent_fresh_slot() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Arc, Barrier};

        let dir = tempfile::tempdir().unwrap();
        write_test_checkpoint(dir.path(), &[1, 2, 3, 4]);

        let registry = Arc::new(super::CheckpointRegistry::new());
        let key = super::CheckpointCacheKey::of(dir.path(), None, None);
        let opens = Arc::new(AtomicUsize::new(0));

        let open_counted = {
            let opens = Arc::clone(&opens);
            let path = dir.path().to_path_buf();
            move || {
                opens.fetch_add(1, Ordering::SeqCst);
                weights::Checkpoint::open(&path)
            }
        };

        let v1 = registry.resolve(key.clone(), &open_counted).unwrap();
        assert_eq!(opens.load(Ordering::SeqCst), 1);

        // Replace shard on disk so `v1` is stale while keeping `v1` alive (strong_count > 0).
        write_test_checkpoint(dir.path(), &[9, 8, 7, 6, 5, 4]);
        let v1_weak = Arc::downgrade(&v1);

        let paused_on_v1 = Arc::new(Barrier::new(2));
        let v2_installed = Arc::new(Barrier::new(2));

        let reg_a = Arc::clone(&registry);
        let key_a = key.clone();
        let opens_a = Arc::clone(&opens);
        let path_a = dir.path().to_path_buf();
        let paused_a = Arc::clone(&paused_on_v1);
        let resume_a = Arc::clone(&v2_installed);
        let handle = std::thread::spawn(move || {
            reg_a
                .resolve_checked(
                    key_a,
                    || {
                        opens_a.fetch_add(1, Ordering::SeqCst);
                        weights::Checkpoint::open(&path_a)
                    },
                    |cp| {
                        if std::ptr::eq(std::ptr::from_ref(cp), v1_weak.as_ptr()) {
                            paused_a.wait();
                            resume_a.wait();
                            return false;
                        }
                        cp.is_current()
                    },
                )
                .unwrap()
        });

        // Wait until thread A has upgraded `v1`, dropped `slots`, and entered `is_current(v1)`.
        paused_on_v1.wait();

        // Thread B sees `v1` is stale, evicts `v1`, opens `v2`, and installs `Ready(v2)`.
        let v2 = registry.resolve(key.clone(), &open_counted).unwrap();
        assert!(!Arc::ptr_eq(&v1, &v2));
        assert_eq!(opens.load(Ordering::SeqCst), 2);
        assert_eq!(v2.read("w").unwrap(), vec![9, 8, 7, 6, 5, 4]);

        // Now let thread A report `v1` stale: its `Weak::ptr_eq` check must preserve `v2` and
        // its retry loop must adopt `v2` without triggering a third open.
        v2_installed.wait();
        let resolved_a = handle.join().unwrap();
        assert!(Arc::ptr_eq(&v2, &resolved_a));
        assert_eq!(opens.load(Ordering::SeqCst), 2);
        assert!(registry.contains_live(&key));
    }

    #[test]
    fn runtime_exposes_opaque_request_extras_to_model_forward() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"architectures":["TestkitAdaptiveToken"]}"#,
        )
        .unwrap();
        let deployment_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/crates/testkit/tests/deployment");
        let deployment = crate::package::module(&proto::config::Package {
            directory: deployment_dir.to_string_lossy().into_owned(),
            digest: String::new(),
            kernels: proto::config::Kernels::new(),
        })
        .expect("build testkit-deployment wasm module");
        let builtins = registry::tree_builtins().expect("build builtins");

        let files = super::host::Files::at(dir.path().to_path_buf());
        let host = super::host::Runtime::new(files);
        let store = std::sync::Arc::new(crate::stats::Store::new());
        let (objects, host) =
            super::host::runtime_objects(host, &store, std::sync::Arc::new(registry::Unreachable));
        let mut reg = registry::Registry::with_builtins(
            builtins,
            Some(&deployment),
            objects,
            registry::Budget::MODEL,
        )
        .expect("instantiate registry");
        let checkpoint = super::lend_checkpoint(&mut reg, "TestkitAdaptiveToken").unwrap();
        let model: u64 = reg
            .call(
                hlse::model::methods::NAME,
                "TestkitAdaptiveToken",
                hlse::model::methods::OPEN,
                &(checkpoint, super::WHOLE),
            )
            .expect("open TestkitAdaptiveToken");

        let record = super::host::Record {
            extra: std::collections::HashMap::from([(
                "forward_tag".to_owned(),
                "gold-42".to_owned(),
            )]),
            ..super::host::Record::default()
        };
        let requests = service::lock(&host).begin_requests(vec![record]);
        let result: Result<hlse::model::Outputs, _> = reg.call(
            hlse::model::methods::NAME,
            "TestkitAdaptiveToken",
            hlse::model::methods::FORWARD,
            &(
                model,
                "forward",
                0u32,
                hlse::model::BatchHandles::default(),
                Vec::<(String, u32, u32)>::new(),
                &requests[..],
                super::NO_WORKSPACE,
            ),
        );
        service::lock(&host).end_lending(reg.objects_mut().handles_mut());
        let err = result.expect_err("TestkitAdaptiveToken::forward reports observed extra");
        assert!(
            err.to_string().contains("forward_tag=gold-42"),
            "Model::forward must observe Request::extra via Runtime, got: {err}"
        );
    }

    /// `PackageModel::clone_instance` must isolate BOTH `PackageModel::instance` and
    /// `dispatch::Kernels` (including `Runtime::axes`) so a background capture/planning thread
    /// holding its Wasm locks while blocked in `platform::driver_gate::run_plan_gated(true, ..)`
    /// behind a serving worker's `GroupHold::enter(GroupMode::Eager)` never AB-BA deadlocks with the
    /// serving worker invoking its own `PackageModel` and `Kernels` stores.
    #[test]
    fn clone_instance_isolates_wasm_model_and_kernel_stores_from_driver_gate_abba() {
        platform::background::run(platform::Admission::Immediate, |background| {
            use std::sync::atomic::{AtomicBool, Ordering};
            use std::sync::{Arc, Barrier, mpsc};

            let dir = tempfile::tempdir().unwrap();
            std::fs::write(
                dir.path().join("config.json"),
                r#"{"architectures":["TestkitPlannedMedia"]}"#,
            )
            .unwrap();
            let deployment_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/crates/testkit/tests/deployment");
            let deployment = super::module(&proto::config::Package {
                directory: deployment_dir.to_string_lossy().into_owned(),
                digest: String::new(),
                kernels: proto::config::Kernels::new(),
            })
            .expect("build testkit-deployment wasm module");
            let builtins = registry::tree_builtins().expect("build builtins");
            let checkpoint = Arc::new(super::config_checkpoint(dir.path(), None).unwrap());
            let store = weights::MetaWeights::new();
            let loader = super::loader(&checkpoint, &store).unwrap();
            let blocks = std::collections::BTreeMap::from([(
                "block".to_owned(),
                hlse::mesh::DeviceMesh::WHOLE,
            )]);

            let scope = ops::SourceScope::new();
            let _scope = scope.enter();
            let serving = super::load_with_format(
                background,
                (builtins, Some(&deployment)),
                "TestkitPlannedMedia",
                (
                    (&checkpoint, "safetensors"),
                    hlse::mesh::DeviceMesh::WHOLE,
                    (&blocks, &[]),
                    &ops::family::ExpertOrder::new(),
                ),
                &loader,
                &[],
                (0, &hlse::progress::Acceptance::default()),
            )
            .expect("load TestkitPlannedMedia");
            let capture = serving.clone_instance().expect("clone isolated instance");
            let media_packages = serving.clone_packages().expect("clone isolated packages");

            // Disjoint `Loaded` model stores, disjoint `Kernels` dispatch stores, and disjoint
            // `Runtime` hosts eliminate every shared Wasm lock and `Runtime::axes` race.
            assert!(!Arc::ptr_eq(&serving.instance, &capture.instance));
            assert!(!Arc::ptr_eq(&serving.kernels, &capture.kernels));
            assert!(!Arc::ptr_eq(
                serving.kernels.loaded(),
                capture.kernels.loaded()
            ));
            assert!(!Arc::ptr_eq(&serving.packages(), &media_packages));

            // Verify `Runtime::axes` isolation between serving and capture instances.
            {
                let cap_loaded = service::lock(&capture.instance.0);
                service::lock(&cap_loaded.host).partition(Some(vec![hlse::mesh::Axis::Experts]));
            }
            {
                let srv_loaded = service::lock(&serving.instance.0);
                service::lock(&srv_loaded.host).partition(Some(vec![hlse::mesh::Axis::Tensor]));
                assert_eq!(
                    service::lock(&srv_loaded.host).position(hlse::mesh::Axis::Tensor),
                    Ok(Some(0))
                );
                assert!(
                    service::lock(&srv_loaded.host)
                        .position(hlse::mesh::Axis::Experts)
                        .is_err()
                );
            }
            {
                let cap_loaded = service::lock(&capture.instance.0);
                assert_eq!(
                    service::lock(&cap_loaded.host).position(hlse::mesh::Axis::Experts),
                    Ok(Some(0))
                );
            }

            // Deterministic AB-BA concurrency check (zero sleep/yield/timeout):
            // Thread B (serving worker) holds Side A (`GroupHold::enter(GroupMode::Eager)`).
            // Thread A (capture thread) holds BOTH `capture.instance.0` AND `capture.kernels.loaded().0`,
            // signals Thread B, then blocks inside `driver_gate::run_plan_gated(true, ..)` waiting for
            // Side A to drain. While holding Side A, Thread B locks BOTH `serving.instance.0` and
            // `serving.kernels.loaded().0` — impossible without deadlock if either store were aliased.
            let b_in_eager = Arc::new(Barrier::new(2));
            let (a_locked_tx, a_locked_rx) = mpsc::sync_channel::<()>(1);
            let ran_plan = Arc::new(AtomicBool::new(false));

            let capture_bg = Arc::clone(&capture);
            let b_in_eager_bg = Arc::clone(&b_in_eager);
            let ran_plan_bg = Arc::clone(&ran_plan);
            let capture_thread = std::thread::spawn(move || {
                b_in_eager_bg.wait();
                let _cap_model = service::lock(&capture_bg.instance.0);
                let _cap_kernels = service::lock(&capture_bg.kernels.loaded().0);
                a_locked_tx.send(()).unwrap();
                platform::driver_gate::run_plan_gated(true, || {
                    ran_plan_bg.store(true, Ordering::Release);
                });
            });

            let eager_scope =
                platform::driver_gate::GroupHold::enter(platform::driver_gate::GroupMode::Eager);
            b_in_eager.wait();
            a_locked_rx.recv().unwrap();

            // Thread A holds capture's Wasm locks and is blocked behind `eager_scope`; Thread B must
            // acquire serving's Wasm model and kernel dispatch locks with zero contention or deadlock.
            {
                let srv_model = service::lock(&serving.instance.0);
                let _srv_host = service::lock(&srv_model.host);
                let srv_kernels = service::lock(&serving.kernels.loaded().0);
                let _srv_khost = service::lock(&srv_kernels.host);
            }

            drop(eager_scope);
            capture_thread
                .join()
                .expect("capture thread finishes cleanly");
            assert!(ran_plan.load(Ordering::Acquire));
        })
    }

    /// `dispatch::Kernels::clone_instance` creates an independent `Loaded` store/mutex and
    /// preserves diagnostic comparison references (`replaces`) so kernel dispatch on a capture
    /// thread never aliases serving locks.
    #[test]
    fn kernels_clone_instance_isolates_locks_and_preserves_replaced_reference() {
        let builtins = registry::tree_builtins().expect("build builtins");
        let base = super::dispatch::Kernels::new(builtins, None).expect("build base kernels");
        let candidate =
            super::dispatch::Kernels::new(builtins, None).expect("build candidate kernels");
        candidate.replaces(&base);

        let cloned = candidate.clone_instance().expect("clone kernels");
        assert!(!std::sync::Arc::ptr_eq(candidate.loaded(), cloned.loaded()));
        assert!(!std::sync::Arc::ptr_eq(base.loaded(), cloned.loaded()));

        let cloned_loaded = service::lock(&cloned.loaded().0);
        let replaced = service::lock(&cloned_loaded.host)
            .compare()
            .replaced_weak()
            .and_then(|weak| weak.upgrade());
        assert!(
            replaced.is_some(),
            "cloned Kernels must preserve the live comparison reference from replaces()"
        );
    }
}
