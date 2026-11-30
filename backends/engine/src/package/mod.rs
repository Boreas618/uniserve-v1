//! A model package served on a rank: the `Model` registered for the checkpoint's architecture,
//! opened in a unified wasm [`registry::Registry`] layering the deployment's module over
//! `evoserve-builtins`, as the causal runner's model (the architecture documentation, §4.2;
//! the architecture documentation).
//!
//! A registered model is opened twice:
//!
//! - over extents alone ([`host::ShapeHost`]), whose forward of one token states what the base
//!   allocates before it computes anything: each attention layer's keys and values, the
//!   hidden width, the element type and the vocabulary;
//! - on the rank ([`host::TensorHost`]), its weights read through the rank's loader, where its
//!   forward runs once per captured bucket and is replayed from then on.
//!
//! A step is the model's own forward, whole: token ids in, each row's token out, the base's
//! `sample` operator's kernel choosing each row's token over the sampling record the step lends
//! ([`crate::runner::model::Sampling`]).
//!
//! A model that declares a context keyed by content takes images: the context is its encoder's
//! output, which the base computes into the rank's content staging for the prefill that writes
//! the image's block, and which lives for that prefill (`crate::runner::step::content`). The
//! model's processor sized the image's block from its probed dimensions; the rank decodes the
//! client's container into a frame and the model's function `encode` resizes, normalizes and
//! patches it on the device and computes the rows ([`PackageModel::encode_content`]). A prefill
//! lends the context as the rows its image tokens take and their marks, with each token's rotary
//! coordinates as its positions (`evoserve::context`).

mod compute;
pub(crate) mod dispatch;
mod host;
pub(crate) mod media;
pub(crate) mod processor;
#[cfg(test)]
mod profile;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use evoserve::context::Context;
use evoserve::mesh::{DeviceMesh, Split};
use evoserve::model::Outputs;
use evoserve::objects::CheckpointObject;
use evoserve::request::Request;
use nn::family::{ExpertOrder, ExpertShape, TextSplit, TokenHistory};
use nn::{ExpertExchange, TokenBatch, WeightLoader};
use proto::checkpoint::RootFile;
use registry::{
    Access, Argument, Budget, Extent, Handle, Handles, Koid, Module, ObjectEntry, Objects,
    Registry, Term, koid,
};
use service::lock;
use tensor::{DType, Tensor};

use crate::memory::context::{self, ContextLayout, StateField};
use crate::memory::pool::Blocks;
use crate::memory::pool::View;
use crate::modules::kernels::StageCache;
use crate::runner::model::Sampling;
pub(crate) use host::element;
use host::{Files, Overwritten, Paged, Replaced, ShapeHost, TensorHost};

/// The interface a model is registered under.
const MODEL: &str = "Model";

/// The methods of the interface `Model` in their declaration order (`evoserve::register`).
const OPEN: u32 = 0;

/// Lends the instance of the model registered for `architecture` the rank's checkpoint (the
/// store's `Checkpoint` object) for the call that opens the model, which lends it on to the
/// `load` kernels of the other module it calls; it ends with that call's lending
/// (`Handles::end_call`).
fn lend_checkpoint(registry: &mut Registry, architecture: &str) -> nn::Result<Handle> {
    registry
        .objects_for(MODEL, architecture)
        .lend_payload(
            <dyn CheckpointObject as evoserve::interface::Interface>::NAME,
            (),
            Extent::whole(),
            Access::Read,
            Term::Call,
        )
        .map_err(refused)
}
const STATE: u32 = 1;
const NEXT: u32 = 2;
const FORWARD: u32 = 3;
const COMPUTE_LOGITS: u32 = 4;
const BLOCKS: u32 = 5;
const WORKSPACE: u32 = 6;

/// The requests a causal step lends its model's forward: none, its rows being in its tensors.
const NO_REQUESTS: &[Request] = &[];

/// The buffers a causal step lends its model's forward: none, being no media request's call.
const NO_WORKSPACE: &[(String, u32)] = &[];

/// The function of a model that computes an image's rows of its context keyed by content.
const ENCODE: &str = "encode";

/// A rank that holds every part of every tensor.
const WHOLE: DeviceMesh = DeviceMesh::WHOLE;

/// The live state inside [`Loaded`]: one unified [`Registry`] (`evoserve-builtins` + optional
/// deployment module), its shared [`TensorHost`], and the opened model handle.
struct LoadedState {
    registry: Registry,
    host: Arc<Mutex<TensorHost>>,
    model: u64,
}

/// A model's registry and the opened model's handle in it, whose calls run one at a time.
pub(crate) struct Loaded(Mutex<LoadedState>);

impl Loaded {
    fn new(registry: Registry, host: Arc<Mutex<TensorHost>>, model: u64) -> Self {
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
        loaded.registry.resolves("Kernel", key)
    }

    fn launch_reference(
        &self,
        key: &str,
        arguments: &[Argument],
        tensors: &mut Handles<ObjectEntry>,
        launched: &mut u64,
        step: &host::LentStep,
    ) -> Result<Option<&'static str>, String> {
        let mut loaded = lock(&self.0);
        let reference = if loaded.registry.resolves_in_deployment("Kernel", key) {
            "module"
        } else if loaded.registry.resolves("Kernel", key) {
            "base"
        } else {
            return Ok(None);
        };

        let host = Arc::clone(&loaded.host);
        let (listed, lent) = lock(&host).bridge_arguments(
            arguments,
            tensors,
            loaded.registry.objects_for("Kernel", key).handles_mut(),
        )?;
        *launched += 1;
        // The present halves the step names are kept by identity; the callee's copy of each
        // bridged tensor is another object, whose identity stands for the caller's.
        let callee = loaded.registry.objects_for("Kernel", key).handles();
        let renamed: Vec<(Koid, Koid)> = lent
            .iter()
            .filter_map(|&(caller, there, _)| Some((koid(tensors, caller)?, koid(callee, there)?)))
            .collect();
        let made = TensorHost::with_reference(&host, step, &renamed, || {
            loaded
                .registry
                .call::<_, Vec<u32>>("Kernel", key, host::LAUNCH_ARGUMENTS, &listed)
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

/// A model as the scheduler's thread asks it what each request computes next (`Model::next`,
/// the architecture documentation step 2): the model registered for the checkpoint's architecture in
/// `evoserve-builtins` or the deployment's module, opened over the checkpoint's extents alone, so
/// the thread holds no weight.
pub(crate) struct Next {
    registry: Registry,
    host: Arc<Mutex<ShapeHost>>,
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
    pub(crate) media: Option<Arc<evoserve::request::Media>>,
}

impl Next {
    /// The model the deployment's `module` or the built-in packages' module `builtins` registers
    /// for the architecture of `checkpoint`, opened over the checkpoint's extents; `None` when
    /// neither registers a model for it.
    pub(crate) fn open(
        builtins: &Module,
        module: Option<&Module>,
        checkpoint: Arc<nn::Checkpoint>,
        drafts: u32,
    ) -> nn::Result<Option<Self>> {
        let architecture = architecture(checkpoint.root())?;
        if !serves_architecture(builtins, module, &architecture)? {
            return Ok(None);
        }
        // A config-only checkpoint (`load_format = "dummy"`) holds no weight shards; open `ShapeHost`
        // in `"dummy"` format so `Model::open` resolves `load/dummy` over meta extents instead of
        // querying safetensors shards on the scheduler thread.
        let load_format = if !checkpoint.is_pipeline() && checkpoint.dtypes().is_empty() {
            "dummy"
        } else {
            "safetensors"
        };
        let (objects, host) = ShapeHost::new(Arc::clone(&checkpoint))
            .with_format(load_format)
            .with_drafts(drafts)
            .into_objects();
        let mut registry =
            Registry::with_builtins(builtins, module, objects, Budget::MODEL).map_err(refused)?;
        if !registry.resolves(MODEL, &architecture) {
            return Ok(None);
        }

        let checkpoint = lend_checkpoint(&mut registry, &architecture)?;
        let model = registry
            .call::<_, u64>(MODEL, &architecture, OPEN, &(checkpoint, WHOLE))
            .map_err(refused)?;
        registry.downgrade_owned(Objects::TENSOR_INTERFACE);
        let view = Request::new(evoserve::request::RequestId(0), None);
        let next_input = evoserve::abi::encode(&(model, view)).map_err(refused)?;
        Ok(Some(Self {
            registry,
            host,
            architecture,
            next_input,
        }))
    }

    /// What the request `waiting` states computes next: the function and the tokens that wait
    /// for it; `None` when the model ends the request.
    pub(crate) fn next(
        &mut self,
        waiting: Waiting,
    ) -> nn::Result<Option<evoserve::model::Forward>> {
        lock(&self.host).begin_next(waiting);
        let raw = self
            .registry
            .invoke(MODEL, &self.architecture, NEXT, &self.next_input);
        lock(&self.host).end_next(self.registry.objects_mut().handles_mut());
        let output = raw.map_err(refused)?;
        evoserve::abi::decode(&output).map_err(refused)
    }

    /// The fuel the model's registry consumed since this was last asked (`Registry::take_fuel`).
    pub(crate) fn take_fuel(&mut self) -> u64 {
        self.registry.take_fuel()
    }
}

/// The error of a call into the module, as the model library states a refusal.
fn refused(error: impl std::fmt::Display) -> nn::Error {
    nn::Error::Unsupported(format!("the deployment's model package: {error}"))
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
    checkpoint: &'a nn::Checkpoint,
    weights: &'a dyn nn::RetainedWeights,
) -> nn::Result<WeightLoader<'a>> {
    Ok(WeightLoader::new(checkpoint, weights, None))
}

/// Maximum number of open checkpoints kept in [`CHECKPOINT_CACHE`] to bound open file descriptors.
const MAX_CACHED_CHECKPOINTS: usize = 8;

/// Maximum number of probed model layouts kept in [`SHAPE_CACHE`] across generations.
const MAX_CACHED_SHAPES: usize = 64;

#[derive(Clone, PartialEq, Eq, Hash)]
struct CheckpointCacheKey {
    root: PathBuf,
    base: Option<PathBuf>,
    drafter: Option<PathBuf>,
    root_files: [Option<nn::FileIdentity>; 4],
    drafter_files: [Option<nn::FileIdentity>; 4],
}

impl CheckpointCacheKey {
    fn of(root: &Path, base: Option<&Path>, drafter: Option<&Path>) -> Self {
        let canonical =
            |path: &Path| std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let root_identities = |dir: &Path| {
            [
                nn::FileIdentity::of(&dir.join("config.json")).ok(),
                nn::FileIdentity::of(&dir.join("modular_model_index.json")).ok(),
                nn::FileIdentity::of(&dir.join("model.safetensors.index.json")).ok(),
                nn::FileIdentity::of(&dir.join("model.safetensors")).ok(),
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

fn checkpoint_cache() -> &'static StageCache<CheckpointCacheKey, nn::Checkpoint> {
    static CACHE: OnceLock<StageCache<CheckpointCacheKey, nn::Checkpoint>> = OnceLock::new();
    CACHE.get_or_init(StageCache::new)
}

fn open_checkpoint_uncached(
    root: &Path,
    base: Option<&Path>,
    drafter: Option<&Path>,
) -> nn::Result<nn::Checkpoint> {
    let checkpoint = match RootFile::of(root).map_err(unstated)? {
        RootFile::Config => nn::Checkpoint::open(root)?,
        RootFile::ModularIndex => {
            let source = nn::Source::Local(root.to_path_buf());
            let base = base.map(|base| nn::Source::Local(base.to_path_buf()));
            nn::PipelineIndex::read(&source, RootFile::ModularIndex)?
                .open(&source, base.as_ref())?
        }
    };
    let drafter = drafter.map(nn::Checkpoint::open).transpose()?;

    compose_drafter(checkpoint, drafter)
}

/// The configuration of the checkpoint at `root` and of the drafter released as a checkpoint of
/// its own at `drafter`, composed as [`open_checkpoint`] composes them, reading or mapping no
/// weight shard of either (`load_format = "dummy"`).
///
/// # Errors
///
/// A drafter that does not compose.
pub(crate) fn config_checkpoint(root: &Path, drafter: Option<&Path>) -> nn::Result<nn::Checkpoint> {
    compose_drafter(
        nn::Checkpoint::config_only(root),
        drafter.map(nn::Checkpoint::config_only),
    )
}

/// `checkpoint` with `drafter`, a drafter released as a checkpoint of its own, composed as its
/// component [`evoserve::checkpoint::DRAFTER`]: the model reads the drafter's tensors under the
/// component's name and its files below it, each from the drafter's own shards and directory,
/// so its weights are kept under its own files (`nn::WeightKey`).
fn compose_drafter(
    checkpoint: nn::Checkpoint,
    drafter: Option<nn::Checkpoint>,
) -> nn::Result<nn::Checkpoint> {
    match drafter {
        Some(drafter) => checkpoint.with_component(evoserve::checkpoint::DRAFTER, drafter),
        None => Ok(checkpoint),
    }
}

/// The checkpoint at `root` as a model package reads it, by the root file it is classified by
/// (`proto::checkpoint::RootFile::of`, the rule the leader classified the launch by): the shard
/// set of a transformers checkpoint, or the pipeline a diffusers modular pipeline's
/// `modular_model_index.json` declares, each of its components from its own directory with its
/// own shards (`nn::PipelineIndex::open`): under `root`, or under `base`, the snapshot of the base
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
) -> nn::Result<nn::Checkpoint> {
    let cache = checkpoint_cache();
    let key = CheckpointCacheKey::of(root, base, drafter);
    if cache.len() >= MAX_CACHED_CHECKPOINTS {
        cache.clear_ready();
    }
    let mut own_error: Option<nn::Error> = None;
    let resolve = |cache: &StageCache<CheckpointCacheKey, nn::Checkpoint>,
                   key: CheckpointCacheKey,
                   own_error: &mut Option<nn::Error>| {
        cache.resolve_one(key, || match open_checkpoint_uncached(root, base, drafter) {
            Ok(checkpoint) => Ok(checkpoint),
            Err(error) => {
                let message = error.to_string();
                *own_error = Some(error);
                Err(anyhow::anyhow!("{message}"))
            }
        })
    };

    let cached = match resolve(cache, key.clone(), &mut own_error) {
        Ok(checkpoint) => checkpoint,
        Err(error) => {
            return Err(own_error.unwrap_or_else(|| nn::Error::Checkpoint {
                path: root.to_path_buf(),
                problem: format!("{error:#}"),
            }));
        }
    };
    if cached.is_current()
        && let Some(fresh) = cached.fresh()
    {
        return Ok(fresh);
    }
    // A shard changed on disk without altering the root/index files: evict and reopen cleanly.
    cache.evict(std::slice::from_ref(&key));
    own_error = None;
    let reopened = match resolve(cache, key, &mut own_error) {
        Ok(checkpoint) => checkpoint,
        Err(error) => {
            return Err(own_error.unwrap_or_else(|| nn::Error::Checkpoint {
                path: root.to_path_buf(),
                problem: format!("{error:#}"),
            }));
        }
    };
    reopened.fresh().ok_or_else(|| nn::Error::Checkpoint {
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
pub(crate) fn architecture(checkpoint: &Path) -> nn::Result<String> {
    proto::checkpoint::architecture(checkpoint).map_err(unstated)
}

/// A checkpoint the shared rule classifies no format or architecture of, as the model library
/// states a refusal of it.
fn unstated(error: proto::checkpoint::Error) -> nn::Error {
    use proto::checkpoint::Error;

    match error {
        Error::Io { path, source } => nn::Error::Io { path, source },
        Error::Unstated { path } => nn::Error::Checkpoint {
            path,
            problem: "it holds neither config.json nor modular_model_index.json".to_owned(),
        },
        Error::Malformed { path, problem } => nn::Error::Checkpoint { path, problem },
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
) -> nn::Result<bool> {
    let registers = |module: &Module| -> nn::Result<bool> {
        Ok(module
            .registrations(Budget::MODEL)
            .map_err(refused)?
            .resolve(MODEL, architecture)
            .is_some())
    };
    if let Some(module) = module
        && registers(module)?
    {
        return Ok(true);
    }
    registers(builtins)
}

/// The blocks the model the deployment's `module` or the built-in packages' module `builtins`
/// registers for the architecture of `checkpoint` declares (`evoserve::model::Model::blocks`):
/// what the rank path places a deployment's worker groups by. The model reads the checkpoint's
/// files alone to answer; no weight is read and no rank's place is lent.
///
/// # Errors
///
/// No model registered for the architecture, or a model whose declaration fails.
pub(crate) fn blocks(
    (builtins, module): (&Module, Option<&Module>),
    checkpoint: &nn::Checkpoint,
) -> nn::Result<Vec<evoserve::model::Block>> {
    let architecture = architecture(checkpoint.root())?;
    if !serves_architecture(builtins, module, &architecture)? {
        return Err(refused(format!(
            "no model is registered for {architecture}"
        )));
    }
    let opened = Arc::new(nn::Checkpoint::config_only(checkpoint.root()));
    let (objects, _host) = ShapeHost::new(opened).into_objects();
    let mut registry =
        Registry::with_builtins(builtins, module, objects, Budget::MODEL).map_err(refused)?;
    let lent = lend_checkpoint(&mut registry, &architecture)?;

    registry
        .call(MODEL, &architecture, BLOCKS, &lent)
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
    _checkpoint: &nn::Checkpoint,
    architecture: &str,
) -> nn::Result<bool> {
    serves_architecture(builtins, module, architecture)
}

/// Where a model loads from and onto: its checkpoint, the mesh of its ranks, each block's mesh
/// with the weights no block reads, and the order of its experts.
type Placement<'a> = (
    &'a Arc<nn::Checkpoint>,
    DeviceMesh,
    (&'a BTreeMap<String, DeviceMesh>, &'a [String]),
    &'a ExpertOrder,
);

/// How a model's verifications accept its drafts under `speculative` (`Checkpoint::acceptance`):
/// the deployment's rule and draft sample method, and the synthetic rule's rate at each depth.
pub(crate) fn acceptance(
    speculative: &proto::config::SpeculativeConfig,
) -> evoserve::progress::Acceptance {
    use evoserve::progress::{Drafting, Rule};
    use proto::config::{DraftSampleMethod, RejectionSampleMethod};

    evoserve::progress::Acceptance {
        rule: match speculative.rejection_sample_method {
            RejectionSampleMethod::Standard => Rule::Standard,
            RejectionSampleMethod::Synthetic => Rule::Synthetic,
            RejectionSampleMethod::Block => Rule::Block,
        },
        drafting: match speculative.draft_sample_method {
            DraftSampleMethod::Greedy => Drafting::Argmax,
            DraftSampleMethod::Probabilistic => Drafting::Sampled,
        },
        rates: speculative.synthetic_conditional_rates(),
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct ShapeCacheKey {
    builtins: [u8; 32],
    module: Option<[u8; 32]>,
    checkpoint: [u8; 32],
    architecture: String,
    placement: Vec<u8>,
    unread: Vec<String>,
    order: ExpertOrder,
    load_format: String,
    drafts: u32,
    acceptance_rule: usize,
    acceptance_drafting: u8,
    acceptance_bits: Vec<u32>,
}

#[derive(Clone)]
struct ProbedShapes {
    width: usize,
    dtype: DType,
    vocabulary: usize,
    backings: Vec<ContextLayout>,
    history: Option<TokenHistory>,
    routed: Option<ExpertShape>,
    routed_blocks: BTreeMap<String, u32>,
    model_from_deployment: bool,
}

fn shape_cache() -> &'static StageCache<ShapeCacheKey, ProbedShapes> {
    static CACHE: OnceLock<StageCache<ShapeCacheKey, ProbedShapes>> = OnceLock::new();
    CACHE.get_or_init(StageCache::new)
}

#[expect(
    clippy::too_many_arguments,
    reason = "probing shapes passes the exact model, placement, and speculation inputs of load_with_format"
)]
fn probe_shapes(
    builtins: &Module,
    module: Option<&Module>,
    architecture: &str,
    checkpoint: &Arc<nn::Checkpoint>,
    mesh: DeviceMesh,
    blocks: &BTreeMap<String, DeviceMesh>,
    unread: &[String],
    order: &ExpertOrder,
    load_format: &str,
    drafts: u32,
    acceptance: &evoserve::progress::Acceptance,
) -> nn::Result<ProbedShapes> {
    // The shapes are read over the checkpoint the caller opened, composed with the base it
    // continues where it is an export of one.
    let opened = Arc::clone(checkpoint);
    let shape_host = ShapeHost::new(Arc::clone(&opened))
        .with_format(load_format)
        .with_drafts(drafts)
        .with_acceptance(acceptance.clone())
        .ordered(order.clone());
    let shape_host = match blocks.is_empty() {
        true => shape_host,
        false => shape_host.placed_in(blocks.clone(), unread.to_vec()),
    };
    let (shape_objects, shape_host) = shape_host.into_objects();
    let mut shapes =
        Registry::with_builtins(builtins, module, shape_objects, Budget::MODEL).map_err(refused)?;
    if !shapes.resolves(MODEL, architecture) {
        return Err(refused(format!(
            "no model is registered for {architecture}"
        )));
    }
    // A model of blocks computes functions of its blocks (a media pipeline's encode, denoise
    // and decode), none of which is a text `forward` of hidden states and logits: its contexts
    // are its declaration's, and no forward borrows pages of them. A whole model is probed by
    // its forward of one token, which states its hidden rows, its vocabulary and its pages.
    let placed_in_blocks = !blocks.is_empty();
    let contexts = if placed_in_blocks {
        declared_contexts(&mut shapes, architecture, mesh)?
    } else {
        forward_one_token(&mut shapes, &shape_host, architecture, mesh)?
    };
    let model_from_deployment = shapes.resolves_in_deployment(MODEL, architecture);
    // Release the meta-device `Store` and its linear memory before instantiating the CUDA rank
    // `Store` and reading checkpoint weights.
    drop(shapes);
    let summary = lock(&shape_host).summary();
    drop(shape_host);

    // A model of blocks keeps no hidden rows and computes no logits: width and vocabulary 0.
    let (width, dtype) = match summary.hidden {
        Some(hidden) => hidden,
        None if placed_in_blocks => (0, DType::F32),
        None => return Err(refused("its forward outputs no hidden state")),
    };
    let vocabulary = match summary.vocabulary {
        Some(vocabulary) => vocabulary,
        None if placed_in_blocks => 0,
        None => {
            return Err(refused("its forward computes no logits over a vocabulary"));
        }
    };
    let backings = layout(&summary.paged, &summary.rows, &contexts)?;
    let history = summary.history.map(|(width, fill)| TokenHistory {
        width: width as u32,
        fill: fill as u32,
    });
    let routed = summary.routed;
    let routed_blocks = summary.routed_blocks;

    // An expert order names routed blocks of the model alone.
    if let Some(stray) = order
        .keys()
        .find(|block| !routed_blocks.contains_key(*block))
    {
        return Err(refused(format!(
            "{stray} is not a routed expert layer of {architecture}"
        )));
    }

    Ok(ProbedShapes {
        width,
        dtype,
        vocabulary,
        backings,
        history,
        routed,
        routed_blocks,
        model_from_deployment,
    })
}

/// The model the deployment's `module` or the built-in packages' module `builtins` registers
/// for `architecture`, opened over `checkpoint` at the rank's place `mesh` and read through
/// `loader` in `load_format`; `bracketed` names the module functions the generation's probes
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
    (builtins, module): (&Module, Option<&Module>),
    architecture: &str,
    (checkpoint, mesh, (blocks, unread), order): Placement<'_>,
    loader: &WeightLoader<'_>,
    bracketed: &[String],
    load_format: &str,
    (drafts, acceptance): (u32, &evoserve::progress::Acceptance),
) -> nn::Result<Arc<crate::package::PackageModel>> {
    if !serves_architecture(builtins, module, architecture)? {
        return Err(refused(format!(
            "no model is registered for {architecture}"
        )));
    }
    let placed_in_blocks = !blocks.is_empty();
    let placement = service::msgpack::encode(&(mesh, blocks))
        .map_err(|error| refused(format!("encoding placement key: {error}")))?;
    let shape_key = ShapeCacheKey {
        builtins: builtins.bytes_digest(),
        module: module.map(Module::bytes_digest),
        checkpoint: checkpoint.fingerprint(),
        architecture: architecture.to_owned(),
        placement,
        unread: unread.to_vec(),
        order: order.clone(),
        load_format: load_format.to_owned(),
        drafts,
        acceptance_rule: acceptance.rule.code(),
        acceptance_drafting: match acceptance.drafting {
            evoserve::progress::Drafting::Argmax => 0,
            evoserve::progress::Drafting::Sampled => 1,
        },
        acceptance_bits: acceptance.rates.iter().copied().map(f32::to_bits).collect(),
    };
    let cache = shape_cache();
    if cache.len() >= MAX_CACHED_SHAPES {
        cache.clear_ready();
    }
    let probed = cache
        .resolve_one(shape_key, || {
            probe_shapes(
                builtins,
                module,
                architecture,
                checkpoint,
                mesh,
                blocks,
                unread,
                order,
                load_format,
                drafts,
                acceptance,
            )
            .map_err(|error| anyhow::anyhow!("{error}"))
        })
        .map_err(|error| refused(format!("{error:#}")))?;

    let ProbedShapes {
        width,
        dtype,
        vocabulary,
        backings,
        history,
        routed,
        routed_blocks,
        model_from_deployment,
    } = probed.as_ref().clone();

    // A model of the deployment module serves in its probed copy when probes attach to its
    // functions; a deployment module that only overrides kernels still loads so cross-instance
    // `Kernel` calls reach it.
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
    let tensor_host = TensorHost::new(files.clone())
        .with_drafts(drafts)
        .with_acceptance(acceptance.clone())
        .bracketing(bracketed.clone())
        .placed(mesh, order.clone());
    let tensor_host = match blocks.is_empty() {
        true => tensor_host,
        false => tensor_host.placed_in(blocks.clone()),
    };
    let (tensor_objects, tensor_host) = tensor_host.into_objects();
    let mut registry =
        Registry::with_builtins(builtins, served.as_ref(), tensor_objects, Budget::MODEL)
            .map_err(refused)?;
    if !registry.resolves(MODEL, architecture) {
        return Err(refused(format!(
            "no model is registered for {architecture}"
        )));
    }

    let (model, finalized, open_keys) =
        TensorHost::with_loader(&tensor_host, &mut registry, loader, |registry| {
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
            let model = registry.call::<_, u64>(MODEL, architecture, OPEN, &(checkpoint, mesh));
            let finalized = match &model {
                Ok(_) => lock(&tensor_host).finalize_open(),
                Err(_) => Ok(()),
            };
            drop(entered);
            drop(_fallback_guard);
            let open_keys: crate::modules::kernels::Keys = fallback_ctx
                .as_ref()
                .map(|ctx| {
                    ctx.take_launches()
                        .into_iter()
                        .map(|(operator, key, ..)| (operator, key))
                        .collect()
                })
                .unwrap_or_default();
            Ok::<_, nn::Error>((model, finalized, open_keys))
        })?;
    // Every tensor created during `open` is published read-only from here on.
    registry.downgrade_owned(Objects::TENSOR_INTERFACE);

    finalized.map_err(refused)?;
    let model = model.map_err(refused)?;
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

/// The rank's place in the mesh a model package is opened at (`Model::open`), from the rank's
/// split: its tensor, pipeline and sequence splits, and its window of the routed experts,
/// which is the tensor group's own when that group holds whole experts
/// (`TextSplit::tensor_experts`) and the expert group's otherwise; `union` states that the
/// rank is a member of an expert union, whose routed layers exchange their routes.
pub(crate) fn mesh(text_split: &TextSplit, union: bool) -> DeviceMesh {
    let split = |split: nn::Split| Split {
        parts: split.size(),
        index: split.rank(),
    };
    let tensor = split(text_split.tensor);

    DeviceMesh {
        tensor,
        pipeline: split(text_split.pipeline),
        sequence: split(text_split.sequence.split),
        gather: Split::WHOLE,
        projection: projection(text_split.sequence.projection),
        experts: match text_split.tensor_experts && tensor.parts > 1 {
            true => tensor,
            false => split(text_split.experts),
        },
        exchange: union,
    }
}

/// The interface's statement of how a sequence split's members reach their heads.
pub(crate) fn projection(projection: nn::family::Projection) -> evoserve::mesh::Projection {
    match projection {
        nn::family::Projection::Gather => evoserve::mesh::Projection::Gather,
        nn::family::Projection::Exchange => evoserve::mesh::Projection::Exchange,
    }
}

/// Opens the model of blocks in `registry` at the rank's place `mesh` (whole: it reads its place
/// in each block from its checkpoint) over extents, and returns the contexts it declares.
fn declared_contexts(
    registry: &mut Registry,
    architecture: &str,
    mesh: DeviceMesh,
) -> nn::Result<Vec<(String, Context)>> {
    let checkpoint = lend_checkpoint(registry, architecture)?;
    let model: u64 = registry
        .call(MODEL, architecture, OPEN, &(checkpoint, mesh))
        .map_err(refused)?;
    registry.downgrade_owned(Objects::TENSOR_INTERFACE);
    registry
        .call(MODEL, architecture, STATE, &model)
        .map_err(refused)
}

/// Opens the model in `instance` at the rank `mesh` places, over extents, and runs its forward
/// of one token: the contexts it declares, as the rank holds them.
fn forward_one_token(
    registry: &mut Registry,
    host: &Arc<Mutex<ShapeHost>>,
    architecture: &str,
    mesh: DeviceMesh,
) -> nn::Result<Vec<(String, Context)>> {
    let checkpoint = lend_checkpoint(registry, architecture)?;
    let model: u64 = registry
        .call(MODEL, architecture, OPEN, &(checkpoint, mesh))
        .map_err(refused)?;
    registry.downgrade_owned(Objects::TENSOR_INTERFACE);
    let contexts: Vec<(String, Context)> = registry
        .call(MODEL, architecture, STATE, &model)
        .map_err(refused)?;

    let (inputs, lent) = lock(host).prepare_pass(
        registry.objects_for(MODEL, architecture).handles_mut(),
        &contexts,
    );
    let computed: Result<Outputs, _> = registry.call(
        MODEL,
        architecture,
        FORWARD,
        &(
            model,
            "forward",
            0u32,
            inputs,
            lent,
            NO_REQUESTS,
            NO_WORKSPACE,
        ),
    );
    match computed {
        Ok(outputs) => {
            // The hidden state is read before `compute_logits` takes it: the model's call
            // releases the handle it is lent.
            let hidden = outputs.last_hidden().map(evoserve::tensor::Tensor::handle);
            lock(host).record_outputs(registry.objects().handles(), hidden, None);
            let logits = hidden.and_then(|hidden_h| {
                registry
                    .call::<_, u32>(MODEL, architecture, COMPUTE_LOGITS, &(model, hidden_h))
                    .ok()
            });
            lock(host).record_outputs(registry.objects().handles(), None, logits);
            lock(host).finish_pass(registry.objects_mut().handles_mut());
        }
        Err(error) => {
            lock(host).finish_pass(registry.objects_mut().handles_mut());
            return Err(refused(error));
        }
    }

    Ok(contexts)
}

/// What the base lays out for the contexts a model declares, in the order it declares them,
/// from each declaration and from which of the model's functions borrowed an appended context's
/// fields in a forward of one token and a draft of one token: `paged` names each appended
/// context a kernel borrowed fields of (`evoserve::context::pages`) with the functions that did,
/// and `rows` the hidden rows the forward copied into a context, each by the context's name.
///
/// - An appended context whose fields the forward's kernels borrow is kept in the pool's pages,
///   laid out from the fields the model declared for each of its layers (`Context::append`). The
///   model's draft cache (`Context::draft`) is kept in pages whether or not the probe drafted:
///   only a forward that drafts writes it, and every count of drafts lays out one layout. A
///   context that holds the model's own encoding (`Context::encoded`) keeps its fields' declared
///   element types.
/// - An appended context the forward copies its hidden rows into is the rows the runner keeps
///   of a step, which the next draft reads: a position is one row of them.
/// - An overwritten context is a state a request keeps, written in place by every step, whose
///   snapshots the base keeps at block boundaries as checkpoints. Its layers and their fields (a
///   convolution's window, a delta rule's matrices) are the ones the model declared
///   (`Context::overwrite`).
/// - An appended context keyed by content is the encoder outputs of the request's images, one
///   row of the model's width, `row` bytes, a position; a model has at most one.
///
/// A declared appended context no function of the probe borrows or copies into (a secondary
/// modality's context in a multi-context model) is kept as step rows.
fn layout(
    paged: &Paged,
    rows: &BTreeMap<String, (Vec<usize>, DType)>,
    contexts: &[(String, Context)],
) -> nn::Result<Vec<ContextLayout>> {
    let mut layouts: Vec<ContextLayout> = Vec::with_capacity(contexts.len());
    for (name, context) in contexts {
        if layouts.iter().any(|other| other.name == *name) {
            return Err(refused(format!(
                "it declares two contexts named `{name}`: the base keeps a request's contexts \
                 by name"
            )));
        }
        // Only the keys a prefix chains name inputs after a position: an entry of any other
        // context that depends on the input after it would be published under a key that does
        // not cover it.
        let keyed_by_prefix = context.appends() && !context.keyed_by_content();
        if context.after_positions() > 0 && !keyed_by_prefix {
            return Err(refused(format!(
                "its context `{name}` depends on the input after its positions, which only an \
                 appended context of attention planes does"
            )));
        }
        // A draft cache is kept in pages whether or not the probe drafted: a model whose
        // checkpoint carries a drafter declares it whatever the drafts, so an epoch that does not
        // speculate lays it out for a kernel generation that starts to.
        let draft = context.is_draft();
        if draft && !keyed_by_prefix {
            return Err(refused(format!(
                "its context `{name}` is a draft cache, which only an appended context keyed by \
                 a request's prefix is"
            )));
        }
        let bytes = context.bytes();
        let window = context.kept().unwrap_or(0);
        let entry = if context.keyed_by_content() {
            if !context.appends() || bytes == 0 {
                return Err(refused(format!(
                    "its context `{name}` keyed by content must be an appended context with \
                     non-zero field bytes"
                )));
            }
            ContextLayout::content(name.clone(), bytes as u64, host::declared_fields(context))
        } else if !context.appends() {
            ContextLayout::overwritten(name.clone(), bytes as u64, overwritten(name, context)?)
                .shards(shards(context))
        } else if paged.contains(name) || draft {
            let positions = |count: usize| {
                u32::try_from(count).map_err(|_| {
                    refused(format!(
                        "its context `{name}` states more positions around a step than a u32 \
                         counts"
                    ))
                })
            };
            ContextLayout::appended_planes(
                name.clone(),
                (window, bytes as u64),
                pages(name, context)?,
                host::declared_fields(context),
            )
            .ahead(positions(context.ahead_positions())?)
            .after(positions(context.after_positions())?)
            .encoded(context.is_encoded())
            .draft(draft)
            .strides(
                context
                    .strides()
                    .iter()
                    .map(|&every| positions(every))
                    .collect::<nn::Result<_>>()?,
            )
            .shards(shards(context))
        } else if let Some((shape, dtype)) = rows.get(name) {
            let width = shape.last().copied().unwrap_or(0);
            let row = width * dtype.size_in_bytes().unwrap_or(0);
            if row != bytes {
                return Err(refused(format!(
                    "its appended context `{name}` holds {bytes} bytes a position and its \
                     forward keeps rows of {row} bytes in it"
                )));
            }
            ContextLayout::ephemeral_rows(name.clone(), bytes as u64)
        } else {
            ContextLayout::ephemeral_rows(name.clone(), bytes as u64)
        };
        layouts.push(entry);
    }

    Ok(layouts)
}

/// How each field of `context` is split over the tensor-parallel group, as the model declared it
/// (`Context::shard`), in the fields' order.
fn shards(context: &Context) -> Vec<Option<evoserve::context::Shard>> {
    (0..context.fields().len())
        .map(|field| context.shard_of(field).cloned())
        .collect()
}

/// The layers of the appended context `name` the arena keeps in pages, as the model declared
/// them, each keeping the context's fields (`Context::append`). The arena lays every field out by
/// its declaration alone, whatever their number, shapes and element types
/// (`crate::memory::pool::layout`), and a kernel borrows each by its name
/// (`evoserve::context::pages`), so the base reads no role into a field: an attention layer's
/// keys and values, an indexer's keys and a model's own encoded planes are all fields of a page.
/// What no page can keep is refused: a context of no layer or no field, or a field whose entry
/// holds no element.
fn pages(name: &str, context: &Context) -> nn::Result<u32> {
    let fields = context.fields();
    let refuse = |reason: String| {
        refused(format!(
            "its appended context `{name}` declares {} layers of {fields:?}: {reason}",
            context.layers()
        ))
    };
    if context.layers() == 0 || fields.is_empty() {
        return Err(refuse(
            "a context of pages keeps a layer of fields".to_owned(),
        ));
    }
    if let Some((field, ..)) = fields
        .iter()
        .find(|(_, _, dims)| dims.iter().product::<usize>() == 0)
    {
        return Err(refuse(format!(
            "its field `{field}` keeps no element at a position"
        )));
    }

    u32::try_from(context.layers())
        .map_err(|_| refuse("it states more layers than a u32 counts".to_owned()))
}

/// The layers an overwritten context `name` is laid out as: the fields the model declared for
/// each of its layers, in order.
fn overwritten(name: &str, context: &Context) -> nn::Result<Vec<Vec<StateField>>> {
    let bytes = context.bytes();
    let fields = host::declared_fields(context);
    let layer = context::layer_bytes(&fields).map_err(refused)? as usize;
    if layer == 0 || !bytes.is_multiple_of(layer) {
        return Err(refused(format!(
            "its context `{name}` declares {bytes} bytes, no whole number of layers of {layer}"
        )));
    }
    Ok(vec![fields; bytes / layer])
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

/// The tokens a step proposes for its rows' next steps (`evoserve::model::Proposal`).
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
/// The model's instance is soft state: a trap ends it, and the base
/// loads the same package again in a new instance and opens the model there over the tensors
/// the first `open` read, which the host keeps, so nothing is read again and the requests'
/// contexts, which the base holds, stay as they are (§8.4).
pub struct PackageModel {
    /// The model's registry, whose calls run one at a time, and the opened model's handle in it.
    /// The model that replaces it in an update computes its compared calls' references in it
    /// ([`replaces`]).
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
    acceptance: evoserve::progress::Acceptance,
    /// What backs each context the model declares, by name, in its order.
    backings: Vec<ContextLayout>,
    /// The image processor of a model that encodes images (one that declares a context keyed by
    /// Kernel keys recorded during a meta `Model::open` (e.g. `load/dummy`'s `fill` kernel) so
    /// the rank compiles them ahead of its device load.
    open_keys: crate::modules::kernels::Keys,
}

/// What one call of the model's function computes over: the batch, its token ids, the rows
/// whose logits it computes and its sampling parameters, the appended contexts its attention
/// layers read with the expert group's exchange of a model whose experts it exchanges, and the
/// buffers of the overwritten contexts of a model that declares any.
type Over<'a> = (
    &'a TokenBatch,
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
    pub media: Option<Arc<evoserve::request::Media>>,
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
/// [`TensorHost::end_lending`] on normal return, early `?` error, or unwind.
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
    pub(crate) fn open_keys(&self) -> &crate::modules::kernels::Keys {
        &self.open_keys
    }

    fn call(
        &self,
        function: &str,
        over: Over<'_>,
        sampling: Option<&Sampling>,
    ) -> nn::Result<StepOutput> {
        self.guarded(|model, loaded| model.attempt(loaded, function, over, sampling))
    }

    /// `attempt` in the serving registry; when a deployment model traps, unregisters it so a
    /// covered `evoserve-builtins` model takes over (or reloads a fresh deployment registry over
    /// the cached device tensors when nothing was covered beneath), and retries when no kernel
    /// had launched yet.
    fn guarded<T>(
        &self,
        mut attempt: impl FnMut(&Self, &mut LoadedState) -> nn::Result<T>,
    ) -> nn::Result<T> {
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
    pub fn encode_content(&self, payload: &Tensor, fields: &[(String, Tensor)]) -> nn::Result<()> {
        self.guarded(|model, loaded| {
            let handle = loaded.model;
            let (contexts, requests) = lock(&loaded.host).prepare_encode_content(
                loaded
                    .registry
                    .objects_for(MODEL, &model.architecture)
                    .handles_mut(),
                &model.backings,
                payload,
                fields,
            );

            let computed: Result<Outputs, _> = loaded.registry.call(
                MODEL,
                &model.architecture,
                FORWARD,
                &(
                    handle,
                    ENCODE,
                    0u32,
                    evoserve::model::BatchHandles::default(),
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
        media: &Arc<evoserve::request::Media>,
    ) -> nn::Result<Vec<evoserve::model::Workspace>> {
        self.guarded(|model, loaded| {
            let handle = loaded.model;
            let record = host::Record {
                media: Some(Arc::clone(media)),
                ..host::Record::default()
            };
            let [request] = lock(&loaded.host).begin_media_call(record);
            loaded
                .registry
                .call::<_, Vec<evoserve::model::Workspace>>(
                    MODEL,
                    &model.architecture,
                    WORKSPACE,
                    &(handle, request),
                )
                .map_err(refused)
        })
    }

    /// What the model's `next` names for the media request `media`, one call in order: its
    /// plan, whose calls are its positions, each its function and the unit it states
    /// (`evoserve::model::Forward::unit`).
    ///
    /// # Errors
    ///
    /// The model's refusal, or a plan longer than `u32::MAX` calls.
    pub fn plan(
        &self,
        media: &Arc<evoserve::request::Media>,
    ) -> nn::Result<Vec<evoserve::model::Forward>> {
        self.guarded(|model, loaded| {
            let handle = loaded.model;
            let mut plan = Vec::new();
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
                    .call::<_, Option<evoserve::model::Forward>>(
                        MODEL,
                        &model.architecture,
                        NEXT,
                        &(handle, request),
                    )
                    .map_err(refused);
                lock(&loaded.host).end_media_call();
                match next? {
                    Some(forward) => plan.push(forward),
                    None => return Ok(plan),
                }
                if plan.len() > u32::MAX as usize {
                    return Err(refused("a media request of more than u32::MAX calls"));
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
    pub fn call_media(&self, call: &MediaCall) -> nn::Result<Vec<(String, u32, u32)>> {
        self.guarded(|model, loaded| {
            let handle = loaded.model;
            let record = host::Record {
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
                    .objects_for(MODEL, &model.architecture)
                    .handles_mut();
                let mut lent = |tensor: &Option<Tensor>, access| match tensor {
                    Some(tensor) => host.lend(handles, tensor.clone(), access),
                    None => 0,
                };
                let inputs: evoserve::model::BatchHandles = [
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
                MODEL,
                &model.architecture,
                FORWARD,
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

    /// Recovers after a deployment model trap by reloading a fresh instance of `self.module` over
    /// the cached device weights from `open` without rereading any checkpoint files.
    fn reload(&self, loaded: &mut LoadedState) -> nn::Result<()> {
        let (builtins, module) = (&self.builtins, self.module.as_ref());
        let (objects, host) = lock(&loaded.host)
            .reopened_from(
                self.files.clone(),
                self.bracketed.clone(),
                self.mesh,
                self.order.clone(),
            )
            .into_objects();
        let mut registry =
            Registry::with_builtins(builtins, module, objects, Budget::MODEL).map_err(refused)?;
        // A kernel the trapped registry took down after its fault stays down in the one that
        // replaces it.
        for (interface, key) in loaded.registry.taken_down().to_vec() {
            registry.take_down(&interface, &key);
        }
        // Isolate `Model::open` from any enclosing `examine` / `capture` context so reopening
        // over cached tensors never records `open`'s weight-loading operator calls into the
        // caller's launch table or touches a capture stream.
        let open_ctx = ops::Context::meta(None);
        open_ctx.set_kernels(Arc::new(crate::modules::kernels::generation(0)));
        let open_guard = open_ctx.enter();
        let entered = ops::packages::enter(self.packages());
        let model = TensorHost::with_lending(&host, &mut registry, |registry| {
            let checkpoint = lend_checkpoint(registry, &self.architecture)?;
            registry
                .call::<_, u64>(MODEL, &self.architecture, OPEN, &(checkpoint, self.mesh))
                .map_err(refused)
        });
        drop(entered);
        drop(open_guard);
        registry.downgrade_owned(Objects::TENSOR_INTERFACE);
        let model = model?;
        *loaded = LoadedState {
            registry,
            host,
            model,
        };
        Ok(())
    }

    /// Creates an independent `PackageModel` owning a fresh Wasm instance opened over this
    /// model's already-cached device weights (zero checkpoint I/O), enabling parallel CUDA graph
    /// capture across threads on the same device without contending on a single Wasm store mutex.
    pub fn clone_instance(&self) -> nn::Result<Arc<Self>> {
        let ((objects, host), taken_down) = {
            let loaded = lock(&self.instance.0);
            let host = lock(&loaded.host);
            let cloned = host
                .cloned_from(
                    self.files.clone(),
                    self.bracketed.clone(),
                    self.mesh,
                    self.order.clone(),
                )
                .into_objects();
            (cloned, loaded.registry.taken_down().to_vec())
        };
        let mut registry =
            Registry::with_builtins(&self.builtins, self.module.as_ref(), objects, Budget::MODEL)
                .map_err(refused)?;
        // The clone serves what this instance serves: what its registry took down stays down.
        for (interface, key) in taken_down {
            registry.take_down(&interface, &key);
        }
        let open_ctx = ops::Context::meta(None);
        open_ctx.set_kernels(Arc::new(crate::modules::kernels::generation(0)));
        let open_guard = open_ctx.enter();
        let entered = ops::packages::enter(self.packages());
        let model = TensorHost::with_lending(&host, &mut registry, |registry| {
            let checkpoint = lend_checkpoint(registry, &self.architecture)?;
            registry
                .call::<_, u64>(MODEL, &self.architecture, OPEN, &(checkpoint, self.mesh))
                .map_err(refused)
        });
        drop(entered);
        drop(open_guard);
        registry.downgrade_owned(Objects::TENSOR_INTERFACE);
        let model = model?;
        Ok(Arc::new(Self {
            instance: Arc::new(Loaded(Mutex::new(LoadedState {
                registry,
                host,
                model,
            }))),
            kernels: Arc::clone(&self.kernels),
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
    ) -> nn::Result<StepOutput> {
        let model = loaded.model;
        let (inputs, contexts) = {
            let mut host = lock(&loaded.host);
            let handles = loaded
                .registry
                .objects_for(MODEL, &self.architecture)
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
            let inputs: evoserve::model::BatchHandles = [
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
            let marker = || TensorHost::present(batch.seq_lens.device()).map_err(refused);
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
            // SAFETY: the batch, the contexts, the buffers and the sampling record outlive the call
            // below, after which the lending ends.
            unsafe {
                host.lend_step(batch, (appended, exchange), (state, overwritten), record);
            }
            host.lend_rows(kept);
            (inputs, contexts)
        };

        let computed: Result<Outputs, _> = loaded.registry.call(
            MODEL,
            &self.architecture,
            FORWARD,
            &(
                model,
                function,
                0u32,
                inputs,
                contexts,
                NO_REQUESTS,
                NO_WORKSPACE,
            ),
        );
        computed.map_err(refused).and_then(|outputs| {
            let mut host = lock(&loaded.host);
            let handles = loaded.registry.objects_mut().handles_mut();
            let returned = outputs.last_hidden().map(evoserve::tensor::Tensor::handle);
            if let Some(copied) = host.kept_rows()
                && Some(copied) != returned
            {
                return Err(refused(format!(
                    "its {function} keeps other rows than the hidden states it returns"
                )));
            }

            let take = |host: &mut TensorHost,
                        handles: &mut Handles<ObjectEntry>,
                        tensor: Option<&evoserve::tensor::Tensor>,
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
                    Ok::<_, nn::Error>(Proposed {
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
    }

    /// Computes logits from final normalized hidden rows via `Model::compute_logits`.
    pub fn compute_logits(&self, hidden: &Tensor) -> nn::Result<Tensor> {
        self.guarded(|model, loaded| {
            let handle = loaded.model;
            let lent = lock(&loaded.host).prepare_logits(
                loaded
                    .registry
                    .objects_for(MODEL, &model.architecture)
                    .handles_mut(),
                hidden,
            );

            let computed: Result<u32, _> =
                loaded
                    .registry
                    .call(MODEL, &model.architecture, COMPUTE_LOGITS, &(handle, lent));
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
        batch: &TokenBatch,
        inputs: (&Tensor, &Tensor, &Tensor),
        (pages, state, exchange): (&[Blocks], Option<&View>, Option<&ExpertExchange>),
        sampling: Option<&Sampling>,
    ) -> nn::Result<StepOutput> {
        self.call(
            function,
            (batch, inputs, (pages, exchange), state),
            sampling,
        )
    }

    /// Partitions the forwards that follow along `axes`, in the order their collectives address
    /// them (`TensorHost::position`): the axes of the block of the function they compute, which
    /// the runner binds before each forward of it; `None` for a forward of one axis.
    pub(crate) fn partition(&self, axes: Option<Vec<evoserve::mesh::Axis>>) {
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

    pub fn stream_width(&self) -> u32 {
        self.hidden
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
        self.acceptance.drafting == evoserve::progress::Drafting::Sampled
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
}

#[cfg(test)]
mod tests {
    use super::*;

    use evoserve::tensor::DType as Element;

    /// The keys and values of `layers` attention layers of `kv_heads` heads of 128 BF16 elements,
    /// as a model declares their appended context.
    fn attention(layers: usize, kv_heads: usize) -> Context {
        let entry = [kv_heads, 128];
        Context::append(
            layers,
            &[
                ("key", Element::Bf16, &entry),
                ("value", Element::Bf16, &entry),
            ],
        )
    }

    /// One BF16 row of `width` a position, as a model declares a context of rows.
    fn rows_of(width: usize) -> Context {
        Context::append(1, &[("features", Element::Bf16, &[width])])
    }

    /// The contexts whose fields a probe's forward borrowed, by name.
    fn paged(lent: &[&str]) -> Paged {
        lent.iter().map(|&name| name.to_owned()).collect()
    }

    /// The width of a row of the model: 2048 BF16 elements.
    const WIDTH: usize = 2048;

    /// A gated delta network's state as a model declares it for `layers` layers: a window of three
    /// inputs of 64 BF16 channels, and four FP32 matrices of 16 × 16.
    fn gated_delta(layers: usize) -> Context {
        Context::overwrite(
            layers,
            &[
                ("conv", evoserve::tensor::DType::Bf16, &[3, 64]),
                ("recurrent", evoserve::tensor::DType::F32, &[4, 16, 16]),
            ],
        )
    }

    /// The declarations `contexts`, each by name.
    fn named(contexts: Vec<(&str, Context)>) -> Vec<(String, Context)> {
        contexts
            .into_iter()
            .map(|(name, context)| (name.to_owned(), context))
            .collect()
    }

    /// A hybrid model's declaration, the attention layers' keys and values appended and the
    /// gated delta layers' state overwritten, lays out the cache of the attention layers and a
    /// state of the declared layers, each with the fields the model declared, in order.
    #[test]
    fn an_overwritten_context_is_laid_out_as_its_declared_fields() {
        let contexts = named(vec![("kv", attention(4, 8)), ("gdn", gated_delta(3))]);
        let backings = layout(&paged(&["kv"]), &BTreeMap::new(), &contexts).unwrap();

        let [kv, gdn] = &backings[..] else {
            panic!("{backings:?}");
        };
        assert!(kv.is_paged());
        assert_eq!(kv.layers(), 4);
        assert!(gdn.is_overwrite());
        assert_eq!(gdn.fields.len(), 3);
        for fields in &gdn.fields {
            let laid: Vec<(&str, DType, &[usize])> = fields
                .iter()
                .map(|field| (field.name.as_str(), field.dtype, field.dims.as_slice()))
                .collect();
            assert_eq!(
                laid,
                [
                    ("conv", DType::BF16, &[3, 64][..]),
                    ("recurrent", DType::F32, &[4, 16, 16][..]),
                ]
            );
        }
    }

    /// An overwritten context that declares no field keeps no state the base can lay out, and
    /// refuses the model.
    #[test]
    fn an_overwritten_context_of_no_fields_refuses_the_model() {
        let contexts = named(vec![
            ("kv", attention(4, 8)),
            ("gdn", Context::overwrite(3, &[])),
        ]);
        let refusal = layout(&paged(&["kv"]), &BTreeMap::new(), &contexts)
            .err()
            .map(|error| error.to_string())
            .unwrap_or_default();
        assert!(refusal.contains("`gdn`"), "{refusal}");
    }

    /// A model with an embedded drafter declares a secondary appended KV context beside its main
    /// KV context and overwritten state; both appended contexts are laid out uniformly as paged
    /// planes.
    #[test]
    fn a_secondary_appended_context_is_laid_out_beside_the_main_cache() {
        let contexts = named(vec![
            ("kv", attention(4, 8)),
            ("gdn", gated_delta(3)),
            ("mtp", attention(1, 8)),
        ]);
        let lent = paged(&["kv", "mtp"]);
        let backings = layout(&lent, &BTreeMap::new(), &contexts).unwrap();

        assert!(backings[0].is_paged() && backings[2].is_paged());
        assert_eq!((backings[0].layers(), backings[2].layers()), (4, 1));
        assert!(backings[1].is_overwrite());
    }

    /// A draft cache is laid out in pages of its declared planes whether or not the probe
    /// drafted, as a model that carries a drafter declares it without speculating; the same
    /// layout as when the probe's draft borrowed it. So is one whose entries depend on no input
    /// after their positions (DeepSeek-V4.1's DSpark context) as well as one whose entries embed
    /// the next token (Qwen3.6's MTP layer).
    #[test]
    fn a_draft_cache_is_laid_out_in_pages_whether_or_not_the_probe_drafted() {
        for draft in [attention(1, 8).draft(), attention(1, 8).after(1).draft()] {
            let contexts = named(vec![
                ("kv", attention(4, 8)),
                ("gdn", gated_delta(3)),
                ("mtp", draft),
            ]);
            let undrafted = layout(&paged(&["kv"]), &BTreeMap::new(), &contexts).unwrap();
            let drafted = layout(&paged(&["kv", "mtp"]), &BTreeMap::new(), &contexts).unwrap();

            assert!(undrafted[2].is_paged());
            assert_eq!(undrafted[2].layers(), 1);
            assert_eq!(undrafted, drafted);
        }
    }

    /// A model that takes images declares its encoder's output, appended fields keyed
    /// by content, beside its cache: the base keeps it as the rank's encoder outputs, which a
    /// prefill computes into its content staging.
    #[test]
    fn a_context_keyed_by_content_is_the_encoder_outputs() {
        let contexts = named(vec![
            ("kv", attention(4, 8)),
            ("image", rows_of(WIDTH).content()),
        ]);
        let backings = layout(&paged(&["kv"]), &BTreeMap::new(), &contexts).unwrap();

        assert!(backings[0].is_paged());
        assert_eq!(backings[1].name, "image");
        assert!(backings[1].is_content());
    }

    /// Pages are laid out from the declared fields, whatever their number, shapes and types: an
    /// indexer's keys every `ratio` positions beside the keys and values, or one layer of a
    /// model's own encoded planes beside the marks of its positions. A context of no field or of
    /// an empty entry, and an empty content context, are refused; sliding windows and several
    /// appended and content contexts are laid out.
    #[test]
    fn pages_are_laid_out_from_the_declared_fields_and_refuse_what_the_pool_cannot_keep() {
        let refused = |contexts: Vec<(&str, Context)>| match layout(
            &paged(&["kv"]),
            &BTreeMap::new(),
            &named(contexts),
        ) {
            Ok(_) => panic!("the declaration was laid out"),
            Err(error) => error.to_string(),
        };
        let laid = |context: Context| {
            let mut backings = layout(
                &paged(&["kv"]),
                &BTreeMap::new(),
                &named(vec![("kv", context)]),
            )
            .unwrap();
            backings.remove(0)
        };
        let declared = |layout: &ContextLayout| -> Vec<Vec<(String, DType, Vec<usize>)>> {
            layout
                .fields
                .iter()
                .map(|fields| {
                    fields
                        .iter()
                        .map(|field| (field.name.clone(), field.dtype, field.dims.clone()))
                        .collect()
                })
                .collect()
        };

        // A layer of no field, and a field of no element, are no page of the pool.
        assert!(refused(vec![("kv", Context::append(2, &[]))]).contains("a layer of fields"));
        let empty = Context::append(
            2,
            &[
                ("key", Element::Bf16, &[8, 128]),
                ("value", Element::Bf16, &[8, 0]),
            ],
        );
        assert!(refused(vec![("kv", empty)]).contains("`value` keeps no element"));
        assert!(
            refused(vec![
                ("kv", attention(4, 8)),
                ("image", Context::append(1, &[]).content())
            ])
            .contains("keyed by content")
        );

        // An indexer's keys, one of 64 elements every four positions, beside the planes.
        let indexed = laid(
            Context::append(
                4,
                &[
                    ("key", Element::Bf16, &[8, 128]),
                    ("value", Element::Bf16, &[8, 128]),
                    ("index_keys", Element::Bf16, &[64]),
                ],
            )
            .every("index_keys", 4),
        );
        assert!(indexed.is_paged());
        assert_eq!(indexed.layers(), 4);
        assert_eq!(indexed.strides, [1, 1, 4]);
        assert_eq!(
            indexed.decl.bytes_per_position,
            4 * (2 * 8 * 128 * 2 + 64 * 2 / 4)
        );

        // One layer of a position's marks and sixteen encoded planes of 1216 elements, every
        // field of which a page of the layer keeps, in the declared order.
        let mut fields = vec![
            ("key".to_owned(), Element::Bf16, vec![1, 16]),
            ("value".to_owned(), Element::Bf16, vec![1, 16]),
        ];
        fields.extend((0..16).map(|plane| (format!("plane{plane}"), Element::Bf16, vec![1216])));
        let borrowed: Vec<(&str, Element, &[usize])> = fields
            .iter()
            .map(|(name, dtype, dims)| (name.as_str(), *dtype, dims.as_slice()))
            .collect();
        let planes = laid(Context::append(1, &borrowed));
        assert!(planes.is_paged());
        assert_eq!(planes.layers(), 1);
        assert_eq!(planes.strides, [1; 18]);
        assert_eq!(
            declared(&planes),
            [fields
                .iter()
                .map(|(name, _, dims)| (name.clone(), DType::BF16, dims.clone()))
                .collect::<Vec<_>>()]
        );
        assert_eq!(
            planes.decl.bytes_per_position,
            (2 * 16 + 16 * 1216) as u64 * 2
        );

        // Sliding window, several appended contexts and several content contexts.
        let multi = layout(
            &paged(&["a", "b"]),
            &BTreeMap::new(),
            &named(vec![
                ("a", attention(4, 8)),
                ("b", attention(4, 8).window(64)),
                ("image", rows_of(WIDTH).content()),
                ("audio", rows_of(WIDTH).content()),
            ]),
        )
        .unwrap();
        assert_eq!(multi.len(), 4);
        assert_eq!(multi[0].decl.window, 0);
        assert_eq!(multi[1].decl.window, 64);
        assert!(multi[2].is_content() && multi[3].is_content());
    }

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
        assert_eq!(first.fingerprint(), second.fingerprint());
        assert_eq!(first.read("w").unwrap(), vec![1, 2, 3, 4]);
        // Independent read tracking across cached views.
        assert!(second.reading().0.is_empty());

        // Replacing the shard invalidates the cache and reads the new bytes.
        write_shard(&[9, 8, 7, 6, 5, 4]);
        let third = open_checkpoint(dir.path(), None, None).unwrap();
        assert_ne!(third.fingerprint(), first.fingerprint());
        assert_eq!(third.read("w").unwrap(), vec![9, 8, 7, 6, 5, 4]);
    }
}
