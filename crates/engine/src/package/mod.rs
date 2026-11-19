//! A model package served on a rank: the `Model` registered for the checkpoint's architecture,
//! opened in an instance of the deployment's module or among the base's built-in packages, as
//! the causal runner's model (`specs/design.md` §3.4, §4.2).
//!
//! The base resolves the architecture the checkpoint states (`architectures[0]`) in the
//! registry of its built-in model packages ([`MODELS`], linked natively) and the deployment's
//! module, registered after them: the module's model covers a built-in one of the same
//! architecture ([`Implementation`]). A registered model is opened twice:
//!
//! - over extents alone ([`host::ShapeHost`]), whose forward of one token states what the base
//!   allocates before it computes anything: each attention layer's keys and values, the
//!   hidden width, the element type and the vocabulary;
//! - on the rank ([`host::TensorHost`]), its weights read through the rank's loader, where its
//!   forward runs once per captured bucket and is replayed from then on.
//!
//! A step is the model's own forward, whole: token ids in, each row's token out, the base's
//! `sample` kernel being the runner's selection ([`nn::CausalLm::step`]).
//!
//! A model that declares a context keyed by content takes images: the context is its encoder's
//! output, which the base lays out as the rank's encoder outputs, keyed by the image's digest
//! and kept on the device and in the host encoder pool (`crate::runner::vision`). The rank sizes
//! an image and lays its pixels out by the image processor the checkpoint's family binds to its
//! processor files, the rules request processing sized the image's block by
//! ([`processing::ImageProcessor`]), and the model's function `encode` computes the rows
//! ([`PackageModel::encode`]). A prefill lends the context as the rows its image tokens take and
//! their marks, with each token's rotary coordinates as its positions (`uniserve::context`).

mod compute;
mod host;
mod operators;
#[cfg(test)]
mod profile;
pub(crate) mod video;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use nn::family::{
    CacheShape, ExpertOrder, ExpertShape, IndexKeys, StateField, StateRows, StateShape, TextModel,
    TextPlacement, TokenHistory,
};
use nn::{
    CausalLm, ExpertExchange, KvCache, PatchFormat, PixelNorm, RecurrentState, TokenBatch, Vision,
    WeightLoader,
};
use processing::ImageProcessor;
use registry::{Budget, Builtin, Host, Instance, Module, Registry};
use service::lock;
use tensor::{DType, Tensor};
use uniserve::context::Context;
use uniserve::mesh::{DeviceMesh, Projection, Split};
use uniserve::model::Outputs;
use uniserve::request::{Request, RequestId};

use host::{ExchangedLayer, Keys, Overwritten, Record, Select, ShapeHost, TensorHost};

/// The interface a model is registered under.
const MODEL: &str = "Model";

/// The methods of the interface `Model` in their declaration order (`uniserve::register`).
const OPEN: u32 = 0;
const STATE: u32 = 1;
const NEXT: u32 = 2;
const FORWARD: u32 = 3;

/// The requests a causal step lends its model's forward: none, its rows being in its tensors.
const NO_REQUESTS: &[Request] = &[];

/// The function of a model that computes an image's rows of its context keyed by content.
const ENCODE: &str = "encode";

/// The field of an encode's request record that states the image's patch grid,
/// `"time,rows,columns"`.
const GRID: &str = "grid";

/// A rank that holds every part of every tensor.
const WHOLE: DeviceMesh = DeviceMesh::WHOLE;

/// A model's instance and the opened model's handle in it, whose calls run one at a time.
pub(crate) type Loaded = Mutex<(Implementation<TensorHost>, u64)>;

/// States that `prepared`, the model an update prepares, replaces `serving`: each call of a
/// function the update changed, which a paired forward of `prepared` computes by both sides,
/// takes as its reference the kernel `serving`'s module registers covering the call, computed in
/// `serving`'s instance over the same tensors, and the base's kernel where that module registers
/// none (`specs/design.md` §5.4). Either model being of no package, the references are the base's.
pub(crate) fn replaces(prepared: &Arc<dyn TextModel>, serving: &Arc<dyn TextModel>) {
    let Some(prepared) = package(&**prepared) else {
        return;
    };
    let replaced =
        package(&**serving).map_or_else(Weak::new, |serving| Arc::downgrade(&serving.instance));

    lock(&prepared.instance).0.host_mut().replaced = replaced;
}

/// The module of the deployment `model` serves in, which the rank's runner is resolved in too
/// (`crate::runner::policy`); `None` for a deployment of no module.
pub(crate) fn module_of(model: &Arc<dyn TextModel>) -> Option<Module> {
    package(&**model).and_then(|model| model.deployment.clone())
}

/// `model` as the model of a deployment module it is; `None` for a model of the engine's own.
fn package(model: &dyn TextModel) -> Option<&PackageModel> {
    let model: &dyn std::any::Any = model;
    model.downcast_ref::<PackageModel>()
}

/// The model packages the base links natively and registers before a deployment's module: the
/// models of every architecture the base serves of itself (`specs/design.md` §3.4).
const MODELS: &[Builtin] = &[qwen3::register, qwen36_mtp::register, qwen4_exp::register];

/// Where a model's implementation runs: in an instance of the deployment's module, under its
/// fuel and isolated from the base by its traps, or natively, a built-in package's, with the
/// registry's host answering its calls to the base.
pub(crate) enum Implementation<H: Host> {
    Module(Instance<H>),
    Builtin(Registry<H>),
}

impl<H: Host> Implementation<H> {
    /// The implementation of `architecture`'s model: the module's when it registers one, the
    /// built-in packages' otherwise, each over a host `host` makes; `None` when neither
    /// registers a model for it.
    ///
    /// # Errors
    ///
    /// A module whose instance fails or whose `main` fails.
    fn of(
        module: Option<&Module>,
        architecture: &str,
        mut host: impl FnMut() -> H,
    ) -> nn::Result<Option<Self>> {
        if let Some(module) = module {
            let instance = Instance::new(module, host(), Budget::MODEL).map_err(refused)?;
            if instance.table().resolve(MODEL, architecture).is_some() {
                return Ok(Some(Self::Module(instance)));
            }
        }

        let builtin = Registry::new(MODELS, None, host, Budget::MODEL).map_err(refused)?;
        Ok(builtin
            .resolves(MODEL, architecture)
            .then_some(Self::Builtin(builtin)))
    }

    /// Method `method` of the model registered at `architecture` on `arguments`.
    fn call<A: serde::Serialize, R: serde::de::DeserializeOwned>(
        &mut self,
        architecture: &str,
        method: u32,
        arguments: &A,
    ) -> registry::Result<R> {
        match self {
            Self::Module(instance) => instance.call(MODEL, architecture, method, arguments),
            Self::Builtin(registry) => registry.call(MODEL, architecture, method, arguments),
        }
    }

    /// The host that answers the model's calls to the base.
    fn host(&self) -> &H {
        match self {
            Self::Module(instance) => instance.host(),
            Self::Builtin(registry) => registry.host(),
        }
    }

    /// The host that answers the model's calls to the base.
    fn host_mut(&mut self) -> &mut H {
        match self {
            Self::Module(instance) => instance.host_mut(),
            Self::Builtin(registry) => registry.host_mut(),
        }
    }

    /// The trap that ended the module's instance; never for a built-in package, which runs in
    /// the base.
    fn ended(&self) -> Option<&str> {
        match self {
            Self::Module(instance) => instance.ended(),
            Self::Builtin(_) => None,
        }
    }
}

/// A model as the scheduler's thread asks it what each request computes next (`Model::next`,
/// `specs/design.md` §4.3 step 2): the model registered for the checkpoint's architecture, the
/// module's or a built-in package's, opened over the checkpoint's extents alone, so the thread
/// holds no weight.
pub(crate) struct Next {
    instance: Implementation<ShapeHost>,
    architecture: String,
    /// The opened model's handle in the instance.
    model: u64,
}

impl std::fmt::Debug for Next {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Next")
            .field("architecture", &self.architecture)
            .finish_non_exhaustive()
    }
}

/// What a model's `next` reads of a request: its prompt's tokens, the tokens it generated and
/// those the base has not computed yet (the rest of the prompt, or the token just sampled and
/// the drafts that follow it), and the fields its client sent.
#[derive(Clone, Debug, Default)]
pub(crate) struct Waiting {
    pub(crate) prompt: u32,
    pub(crate) generated: u32,
    pub(crate) uncomputed: u32,
    pub(crate) extra: HashMap<String, String>,
}

impl Next {
    /// The model `module` registers for the architecture of the checkpoint at `checkpoint`, or the
    /// built-in package's for it, opened over the checkpoint's extents; `None` when neither
    /// registers a model for it.
    ///
    /// # Errors
    ///
    /// A checkpoint whose headers do not read, a module whose instance fails, or an `open` that
    /// fails.
    pub(crate) fn open(module: Option<&Module>, checkpoint: &Path) -> nn::Result<Option<Self>> {
        let opened = Arc::new(nn::Checkpoint::open(checkpoint)?);
        let architecture = architecture(&opened)?;
        let host = || ShapeHost::new(Arc::clone(&opened));
        let Some(mut instance) = Implementation::of(module, &architecture, host)? else {
            return Ok(None);
        };

        let model = instance
            .call::<_, u64>(&architecture, OPEN, &(1u32, WHOLE))
            .map_err(refused)?;
        Ok(Some(Self {
            instance,
            architecture,
            model,
        }))
    }

    /// What the request `waiting` states computes next: the function and the tokens that wait
    /// for it; `None` when the model ends the request.
    ///
    /// # Errors
    ///
    /// A `next` that traps or fails.
    pub(crate) fn next(&mut self, waiting: Waiting) -> nn::Result<Option<uniserve::model::Call>> {
        self.instance.host_mut().record = Some(Record {
            extra: waiting.extra,
            generated: u64::from(waiting.generated),
            pending: u64::from(waiting.uncomputed),
            prompt: u64::from(waiting.prompt),
        });
        // The view names the record as request 0 of the call.
        let view = Request::new(RequestId(0), None);
        let call = self
            .instance
            .call(&self.architecture, NEXT, &(self.model, view));
        self.instance.host_mut().record = None;

        call.map_err(refused)
    }
}

/// The error of a call into the module, as the model library states a refusal.
fn refused(error: impl std::fmt::Display) -> nn::Error {
    nn::Error::Unsupported(format!("the deployment's model package: {error}"))
}

/// The deployment's module built from the root package `package`, compiled once per process for
/// each digest of its source, so an edit in the same directory builds and loads again.
///
/// The base builds the crate itself (`specs/design.md` §3.1): cargo builds its binary for
/// wasm32 into the base's cache, which keeps every crate's build and so rebuilds only what
/// changed.
///
/// # Errors
///
/// A crate that does not build, or a module that does not compile.
pub(crate) fn module(package: &proto::config::Package) -> nn::Result<Module> {
    static MODULES: OnceLock<Mutex<HashMap<proto::config::Package, Module>>> = OnceLock::new();

    let mut modules = lock(MODULES.get_or_init(Mutex::default));
    if let Some(module) = modules.get(package) {
        return Ok(module.clone());
    }
    let cache = service::cache_directory()
        .map_err(|source| nn::Error::Io {
            path: PathBuf::from("$XDG_CACHE_HOME"),
            source,
        })?
        .join("packages");
    let module = Module::build(Path::new(&package.directory), &cache).map_err(refused)?;
    modules.insert(package.clone(), module.clone());
    Ok(module)
}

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
    let mut loader = WeightLoader::new(checkpoint, weights, None);
    loader.declare(&nn::quantization::Declaration::read(checkpoint)?)?;
    Ok(loader)
}

/// The architecture the checkpoint states (`specs/design.md` §3.4): the first of
/// `architectures` in its `config.json`, or the class a diffusers pipeline's index names
/// (`_class_name` of `model_index.json`, or of `modular_model_index.json` for a modular
/// pipeline).
///
/// # Errors
///
/// A checkpoint that holds none of these files, a file that cannot be read, or one that states
/// no architecture.
pub(crate) fn architecture(checkpoint: &nn::Checkpoint) -> nn::Result<String> {
    let stated = [
        ("config.json", "/architectures/0"),
        ("model_index.json", "/_class_name"),
        ("modular_model_index.json", "/_class_name"),
    ];
    let (path, pointer) = stated
        .iter()
        .map(|(file, pointer)| (checkpoint.root().join(file), *pointer))
        .find(|(path, _)| path.is_file())
        .ok_or_else(|| nn::Error::Checkpoint {
            path: checkpoint.root().to_path_buf(),
            problem: "it holds no config.json and no pipeline index".to_owned(),
        })?;
    let text = std::fs::read(&path).map_err(|source| nn::Error::Io {
        path: path.clone(),
        source,
    })?;
    let config: serde_json::Value =
        serde_json::from_slice(&text).map_err(|error| nn::Error::Checkpoint {
            path: path.clone(),
            problem: error.to_string(),
        })?;

    config
        .pointer(pointer)
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| nn::Error::Checkpoint {
            path,
            problem: "it states no architecture".to_owned(),
        })
}

/// Whether the deployment's `module` or a built-in model package registers a model for
/// `architecture`.
///
/// # Errors
///
/// A module whose `main` fails.
pub(crate) fn serves(
    module: Option<&Module>,
    checkpoint: &nn::Checkpoint,
    architecture: &str,
) -> nn::Result<bool> {
    // Registration reads no weight, so the instance's host opens nothing: a pipeline's root,
    // whose components hold the shards, is asked the same way as a transformers checkpoint.
    let root = checkpoint.root().to_path_buf();
    let host = || TensorHost::new(root.clone());
    Ok(Implementation::of(module, architecture, host)?.is_some())
}

/// The paths `package`'s module registers kernels at (the interface `Kernel`), its `main`
/// having run in an instance over no checkpoint; none for no package. An update to another
/// package changes the functions at every path its module registers.
///
/// # Errors
///
/// A crate that does not build, or a module whose `main` fails.
pub(crate) fn kernels(package: Option<&proto::config::Package>) -> nn::Result<BTreeSet<String>> {
    let Some(package) = package else {
        return Ok(BTreeSet::new());
    };
    let module = module(package)?;
    let host = TensorHost::new(PathBuf::new());
    let instance = Instance::new(&module, host, Budget::MODEL).map_err(refused)?;
    Ok(instance
        .table()
        .all("Kernel")
        .map(|(path, _)| path.to_owned())
        .collect())
}

/// The model `module` registers for `architecture`, opened on this rank over `loader`'s
/// weights; `family` is the checkpoint's family as request processing serves it, whose image
/// processor sizes the images of a model that declares a context keyed by content.
///
/// The model is first opened over extents alone, whose forward of one token states what the
/// base lays out before it computes: each attention layer's keys and values, the hidden width,
/// the element type and the vocabulary ([`ShapeHost`]). The base lays out one appended context
/// of every layer's keys and values.
///
/// The model serves in an instance of a probed copy of the module when the deployment's probes
/// attach to some of its functions, `bracketed`, in the order the copy numbers them: each call of
/// one inside a captured forward then carries the base's probe points
/// (`crate::probes::module_functions`).
///
/// # Errors
///
/// A module that registers no model for the architecture, an instance that fails, a split of
/// the model (a package's model is served whole on one rank), a forward that states another
/// cache than that context, or a context keyed by content of a checkpoint whose family binds no
/// image processor to it.
pub(crate) fn load(
    module: Option<&Module>,
    (architecture, family): (&str, &processing::Family),
    (checkpoint, mesh, order): (&nn::Checkpoint, DeviceMesh, &ExpertOrder),
    loader: &WeightLoader<'_>,
    bracketed: &[String],
) -> nn::Result<Arc<dyn TextModel>> {
    // The host over extents reads the checkpoint's headers.
    let opened = Arc::new(nn::Checkpoint::open(checkpoint.root())?);
    let shape_host = || ShapeHost::new(Arc::clone(&opened)).ordered(order.clone());
    let mut shapes = Implementation::of(module, architecture, shape_host)?
        .ok_or_else(|| refused(format!("no model is registered for {architecture}")))?;
    let contexts = forward_one_token(&mut shapes, architecture, mesh)?;
    let host = shapes.host();

    let (table, dtype) = host
        .embedding
        .clone()
        .ok_or_else(|| refused("its forward embeds no tokens"))?;
    let vocabulary = host
        .vocabulary
        .ok_or_else(|| refused("its forward computes no logits over a vocabulary"))?;
    let backings = layout(
        (&host.keys, &host.draft_keys, &host.index_keys),
        &host.states,
        &host.rows,
        (&contexts, row_bytes(&table, dtype)?),
    )?;
    let history = host.history.map(|(width, fill)| TokenHistory {
        width: width as u32,
        fill: fill as u32,
    });
    let experts = host.experts.clone();
    let (routed, exchanged) = (host.routed, host.exchanged.clone());
    let routed_blocks = host.routed_blocks.clone();

    // An expert order names routed blocks of the model alone.
    if let Some(stray) = order.keys().find(|block| !routed_blocks.contains_key(*block)) {
        return Err(refused(format!(
            "{stray} is not a routed expert layer of {architecture}"
        )));
    }

    // A model that encodes images sizes and lays them out by its family's image processor.
    let encodes = backings
        .iter()
        .any(|(_, backing)| *backing == Backing::Content);
    let images = match encodes {
        true => Some(Images::bind(family, checkpoint, dtype)?),
        false => None,
    };

    // A model of the module serves in its probed copy when probes attach to its functions; a
    // built-in package's functions carry no probe points of the deployment's.
    let served = match (&shapes, module) {
        (Implementation::Module(_), Some(module)) if !bracketed.is_empty() => {
            Some(module.probed(bracketed).map_err(refused)?)
        }
        (Implementation::Module(_), module) => module.cloned(),
        (Implementation::Builtin(_), _) => None,
    };
    let bracketed = match served {
        Some(_) => bracketed.to_vec(),
        None => Vec::new(),
    };
    let tensor_host = || {
        TensorHost::new(checkpoint.root().to_path_buf())
            .bracketing(bracketed.clone())
            .placed(mesh, order.clone())
    };
    let mut instance = Implementation::of(served.as_ref(), architecture, tensor_host)?
        .ok_or_else(|| refused(format!("no model is registered for {architecture}")))?;

    // SAFETY: the loader outlives the `open` below, after which the lending ends.
    unsafe { instance.host_mut().lend_loader(loader) };
    let model = instance.call::<_, u64>(architecture, OPEN, &(1u32, mesh));
    // Each routed block's experts are held in the slots its order states, the checkpoint's order
    // when the deployment states none.
    let held = instance.host_mut().hold_experts(&experts);
    instance.host_mut().end_lending();
    held.map_err(refused)?;

    let model = model.map_err(refused)?;
    tracing::info!(
        %architecture,
        ?mesh,
        contexts = ?backings,
        "the deployment's model package serves the checkpoint's architecture"
    );

    let cache = backings
        .iter()
        .find_map(|(_, backing)| match backing {
            Backing::Pages(cache) => Some(*cache),
            _ => None,
        })
        .ok_or_else(|| refused("it declares no context of every layer's keys and values"))?;
    let draft = backings.iter().find_map(|(_, backing)| match backing {
        Backing::DraftPages(cache) => Some(*cache),
        _ => None,
    });
    let states = backings
        .iter()
        .flat_map(|(_, backing)| match backing {
            Backing::State(runs) => runs.clone(),
            _ => Vec::new(),
        })
        .collect();

    // The rules encode through the model that holds them.
    Ok(Arc::new_cyclic(|this| PackageModel {
        instance: Arc::new(Mutex::new((instance, model))),
        retired: Mutex::new(Vec::new()),
        module: served,
        deployment: module.cloned(),
        bracketed,
        root: checkpoint.root().to_path_buf(),
        architecture: architecture.to_owned(),
        mesh,
        order: order.clone(),
        routed: routed.map(|routed| ExpertShape {
            // An expert's whole width: the rank holds its block of it under the mesh.
            intermediate: routed.intermediate * mesh.expert_tensor().parts,
            ..routed
        }),
        exchanged,
        routed_blocks,
        hidden: table.get(1).copied().unwrap_or(0) as u32,
        vocabulary: vocabulary as u32,
        dtype,
        cache,
        draft,
        states,
        history,
        backings,
        images: images.map(|rules| Images {
            model: Weak::clone(this),
            ..rules
        }),
    }))
}

/// The rank's place in the mesh a model package is opened at (`Model::open`), from the rank's
/// placement: its tensor, pipeline and sequence splits, and its window of the routed experts,
/// which is the tensor group's own when that group holds whole experts
/// (`TextPlacement::tensor_experts`) and the expert group's otherwise; `union` states that the
/// rank is a member of an expert union, whose routed layers exchange their routes.
pub(crate) fn mesh(placement: &TextPlacement, union: bool) -> DeviceMesh {
    let split = |split: nn::Split| Split {
        parts: split.size(),
        index: split.rank(),
    };
    let tensor = split(placement.tensor);

    DeviceMesh {
        tensor,
        pipeline: split(placement.pipeline),
        sequence: split(placement.sequence.split),
        projection: match placement.sequence.projection {
            nn::family::Projection::Gather => Projection::Gather,
            nn::family::Projection::Exchange => Projection::Exchange,
        },
        experts: match placement.tensor_experts && tensor.parts > 1 {
            true => tensor,
            false => split(placement.experts),
        },
        exchange: union,
    }
}

/// The bytes of one row of the model's width, the embedding table `table` (`[vocabulary,
/// hidden]`) of `dtype` elements: what a position of its encoder's output holds.
fn row_bytes(table: &[usize], dtype: DType) -> nn::Result<usize> {
    let element = dtype
        .size_in_bytes()
        .ok_or_else(|| refused("its embeddings are of an element type of no whole bytes"))?;
    Ok(table.get(1).copied().unwrap_or(0) * element)
}

/// The image processor of a model that encodes images: how the rank sizes an image, lays its
/// pixels out and places its rows ([`processing::ImageProcessor`]), and the rotary axes of a
/// row's coordinates.
struct Images {
    processor: Box<dyn ImageProcessor>,
    /// The rotary axes of a row's coordinates.
    axes: u32,
    /// The processor's patch rows, in the model's activation type.
    format: PatchFormat,
    /// The model whose `encode` computes an image's rows, which holds these rules.
    model: Weak<PackageModel>,
}

impl Images {
    /// The image processor `family` binds to `checkpoint`'s processor files, as request
    /// processing binds it to size the images' blocks. The worker binds it with no option: a
    /// deployment's processor options are request processing's.
    ///
    /// # Errors
    ///
    /// A family that takes no images, processor files the checkpoint lacks or the family
    /// refuses.
    fn bind(
        family: &processing::Family,
        checkpoint: &nn::Checkpoint,
        dtype: DType,
    ) -> nn::Result<Self> {
        let processing::Serving::Chat(processing::ChatProfile {
            images: Some(images),
            ..
        }) = family.serving
        else {
            return Err(refused(format!(
                "it encodes images, and the family {} takes none",
                family.id
            )));
        };
        let files = images
            .processor_files()
            .iter()
            .map(|name| {
                let path = checkpoint.root().join(name);
                std::fs::read_to_string(&path).map_err(|source| nn::Error::Io { path, source })
            })
            .collect::<nn::Result<Vec<_>>>()?;
        let processor = images
            .bind(&files, &serde_json::Map::new())
            .map_err(|problem| nn::Error::Checkpoint {
                path: checkpoint.root().to_path_buf(),
                problem,
            })?;

        // The axes of the smallest block's coordinates: one merge block of one frame.
        let patches = processor.patches();
        let axes = processor
            .coordinates([1, patches.merge, patches.merge])
            .map_err(refused)?
            .len() as u32;
        let format = PatchFormat {
            side: patches.side,
            temporal: patches.temporal,
            merge: patches.merge,
            channels: patches.channels,
            norm: PixelNorm {
                mean: patches.mean,
                std: patches.std,
            },
            dtype,
        };
        Ok(Self {
            processor,
            axes,
            format,
            model: Weak::new(),
        })
    }
}

/// Opens the model in `instance` at the rank `mesh` places, over extents, and runs its forward
/// of one token and its draft of one token: the contexts it declares, as the rank holds them. A model whose forward is every function it computes
/// writes its own cache in the draft as well, and keeps no drafter's.
fn forward_one_token(
    instance: &mut Implementation<ShapeHost>,
    architecture: &str,
    mesh: DeviceMesh,
) -> nn::Result<Vec<(String, Context)>> {
    let model: u64 = instance
        .call(architecture, OPEN, &(1u32, mesh))
        .map_err(refused)?;
    let contexts: Vec<(String, Context)> = instance
        .call(architecture, STATE, &model)
        .map_err(refused)?;

    for function in ["forward", "draft"] {
        // One token: its id, its position, the offsets of one request, the one row whose token
        // is chosen and its sampling parameters; each context's two halves.
        let host = instance.host_mut();
        host.draft(function == "draft");
        let inputs = [
            host.lend(&[1], DType::U32),
            host.lend(&[1], DType::I32),
            host.lend(&[2], DType::U32),
            host.lend(&[1], DType::U32),
            host.lend(&[1], DType::F32),
        ];
        // A token holds no row of a context keyed by content, which is lent neither half.
        let lent: Vec<(String, u32, u32)> = contexts
            .iter()
            .map(|(name, context)| match context.keyed_by_content() {
                true => (name.clone(), 0, 0),
                false => {
                    let (past, present) = host.lend_context(name);
                    (name.clone(), past, present)
                }
            })
            .collect();
        let computed: Result<Outputs, _> = instance.call(
            architecture,
            FORWARD,
            &(model, function, 0u32, inputs, lent, NO_REQUESTS),
        );
        instance.host_mut().end_call();
        match (function, computed) {
            (_, Ok(_)) => {}
            ("forward", Err(error)) => return Err(refused(error)),
            // A model that computes no draft function keeps no drafter.
            (_, Err(_)) => instance.host_mut().draft_keys.clear(),
        }
    }
    instance.host_mut().draft(false);

    Ok(contexts)
}

/// What backs one context a model declares: the memory the base lays out for it and what it
/// lends a forward of it.
#[derive(Clone, Debug, PartialEq)]
enum Backing {
    /// The model's cache: the pages of every attention layer's keys and values, which the
    /// model's forward writes.
    Pages(CacheShape),
    /// The drafter's cache: the pages of the keys and values its draft function writes and the
    /// model's forward does not.
    DraftPages(CacheShape),
    /// A step's last hidden rows, which the model's forward keeps and the next draft reads:
    /// the rows the runner keeps of every step.
    Rows,
    /// A recurrent state a request keeps, its runs of layers, written in place by every step,
    /// whose snapshots the base keeps at block boundaries as checkpoints.
    State(Vec<StateShape>),
    /// The encoder outputs of a request's images: rows of the model's width, which the model's
    /// `encode` writes and a prefill places at the image's tokens. The rank keeps them as its
    /// encoder outputs, keyed by the image's digest.
    Content,
}

/// What the base lays out for the contexts a model declares (`specs/design.md` §6.2), in the
/// order it declares them, from what a forward of one token and a draft of one token wrote of
/// them: `keys` the forward's attention layers wrote, `draft_keys` the draft's, `recorded` each
/// overwritten context's layers' fields, and `rows` the hidden rows the forward copied into a
/// context, each by the context's name.
///
/// - The appended context the forward's attention layers write is the model's cache: its bytes
///   a position are what the forward of one token wrote for every layer, and a model has one.
/// - An appended context only the draft's attention layers write is the drafter's cache.
/// - An appended context the forward copies its hidden rows into is the rows the runner keeps
///   of a step, which the next draft reads: a position is one row of them.
/// - An overwritten context is a state a request keeps, written in place by every step, whose
///   snapshots the base keeps at block boundaries as checkpoints ([`nn::family::StateShape`]).
///   Its layers are the ones the forward's recurrent operators wrote, each with the fields they
///   wrote (a convolution's window, a delta rule's matrices), in runs of layers of the same
///   fields; together they are the context's declared bytes. A context the forward wrote
///   through no such operator is one field of its bytes.
/// - An appended context keyed by content is the encoder outputs of the request's images, one
///   row of the model's width, `row` bytes, a position; a model has at most one.
///
/// A window has no layout for a package yet, and refuses the model.
fn layout(
    (keys, draft_keys, index_keys): (&Keys, &Keys, &BTreeMap<String, (usize, usize)>),
    recorded: &BTreeMap<String, BTreeMap<usize, Vec<StateField>>>,
    rows: &BTreeMap<String, (Vec<usize>, DType)>,
    (contexts, row): (&[(String, Context)], usize),
) -> nn::Result<Vec<(String, Backing)>> {
    let mut backings: Vec<(String, Backing)> = Vec::with_capacity(contexts.len());
    for (name, context) in contexts {
        if backings.iter().any(|(other, _)| other == name) {
            return Err(refused(format!(
                "it declares two contexts named `{name}`: the base keeps a request's contexts \
                 by name"
            )));
        }
        if context.kept().is_some() {
            return Err(refused(format!(
                "its context `{name}` declares a window, which the base lays out for no package \
                 yet"
            )));
        }
        let bytes = context.bytes();
        let backing = if context.keyed_by_content() {
            if !context.appends() || bytes != row {
                return Err(refused(format!(
                    "its context `{name}` keyed by content holds {bytes} bytes a position: the \
                     base keeps an encoder's output as appended rows of the model's width, {row} \
                     bytes"
                )));
            }
            Backing::Content
        } else if !context.appends() {
            Backing::State(overwritten(name, bytes, recorded.get(name))?)
        } else if let Some(layers) = keys.get(name) {
            Backing::Pages(pages(name, bytes, layers, index_keys.get(name))?)
        } else if let Some(layers) = draft_keys.get(name) {
            Backing::DraftPages(pages(name, bytes, layers, index_keys.get(name))?)
        } else if let Some((shape, dtype)) = rows.get(name) {
            let width = shape.last().copied().unwrap_or(0);
            let row = width * dtype.size_in_bytes().unwrap_or(0);
            if row != bytes {
                return Err(refused(format!(
                    "its appended context `{name}` holds {bytes} bytes a position and its \
                     forward keeps rows of {row} bytes in it"
                )));
            }
            Backing::Rows
        } else {
            return Err(refused(format!(
                "its appended context `{name}` is written by neither its forward's attention, \
                 its draft's, nor its forward's rows"
            )));
        };
        backings.push((name.clone(), backing));
    }

    let encoders = backings
        .iter()
        .filter(|(_, backing)| *backing == Backing::Content)
        .count();
    if encoders > 1 {
        return Err(refused(format!(
            "it declares {encoders} contexts keyed by content: the base keeps one encoder's \
             outputs"
        )));
    }

    let caches = backings
        .iter()
        .filter(|(_, backing)| matches!(backing, Backing::Pages(_)))
        .count();
    if caches != 1 {
        return Err(refused(format!(
            "its forward writes keys and values into {caches} contexts: the base lays out one of \
             every layer's keys and values"
        )));
    }
    Ok(backings)
}

/// The cache of the appended context `name` of `bytes` a position whose attention layers write
/// the keys `layers`, by the layer's index in it, and keep beside them the index keys `index`
/// states, `(width, ratio)`: one key of `width` elements for every `ratio` positions.
fn pages(
    name: &str,
    bytes: usize,
    layers: &BTreeMap<usize, (Vec<usize>, DType)>,
    index: Option<&(usize, usize)>,
) -> nn::Result<CacheShape> {
    let count = layers.len();
    let Some((key, dtype)) = layers.values().next() else {
        return Err(refused(format!(
            "no attention layer writes its context `{name}`"
        )));
    };
    let &[_, kv_heads, head_dim] = key.as_slice() else {
        return Err(refused(format!(
            "its keys are {key:?}, not [tokens, heads, head_dim]"
        )));
    };
    if layers.values().any(|other| other.0 != *key) || layers.keys().copied().ne(0..count) {
        return Err(refused(format!(
            "the attention layers of its context `{name}` write keys of different shapes or \
             indices"
        )));
    }

    let element = dtype
        .size_in_bytes()
        .ok_or_else(|| refused("its keys are of an element type of no whole bytes"))?;
    // An index key of `width` elements stands for `ratio` positions: a position's share of it.
    let indexed = index.map_or(0, |(width, ratio)| width * element / ratio.max(&1));
    let written = count * (2 * kv_heads * head_dim * element + indexed);
    if bytes != written {
        return Err(refused(format!(
            "its appended context `{name}` holds {bytes} bytes a position and its layers write \
             {written} bytes a token"
        )));
    }
    Ok(CacheShape {
        layers: count as u32,
        kv_heads: kv_heads as u32,
        head_dim: head_dim as u32,
        index_keys: index.map(|&(width, ratio)| IndexKeys {
            width: width as u32,
            ratio: ratio as u32,
        }),
    })
}

/// The runs of layers an overwritten context `name` of `bytes` is laid out as: the layers
/// `written` states, in order, consecutive layers of the same fields one run; one field of its
/// bytes when the forward wrote it through no recurrent operator.
fn overwritten(
    name: &str,
    bytes: usize,
    written: Option<&BTreeMap<usize, Vec<StateField>>>,
) -> nn::Result<Vec<StateShape>> {
    let Some(layers) = written.filter(|layers| !layers.is_empty()) else {
        return Ok(vec![StateShape {
            layers: 1,
            fields: vec![StateField {
                name: "overwritten",
                dtype: DType::U8,
                dims: vec![bytes],
                stepwise: false,
                rows: StateRows::Whole,
            }],
        }]);
    };
    if layers.keys().copied().ne(0..layers.len()) {
        return Err(refused(format!(
            "its forward writes the layers {:?} of its context `{name}`, not every layer from \
             the first",
            layers.keys().collect::<Vec<_>>()
        )));
    }

    let mut runs: Vec<StateShape> = Vec::new();
    for fields in layers.values() {
        match runs.last_mut() {
            Some(run) if run.fields == *fields => run.layers += 1,
            _ => runs.push(StateShape {
                layers: 1,
                fields: fields.clone(),
            }),
        }
    }

    let laid: usize = runs
        .iter()
        .map(|run| {
            run.layer_bytes()
                .map(|layer| layer as usize * run.layers as usize)
        })
        .sum::<nn::Result<usize>>()?;
    if laid != bytes {
        return Err(refused(format!(
            "its context `{name}` declares {bytes} bytes and its layers write {laid}"
        )));
    }
    Ok(runs)
}

/// The names of the fields of the layers of the runs `runs`, which every layer keeps alike.
fn field_names(runs: &[StateShape]) -> Vec<&'static str> {
    runs.first()
        .map(|run| run.fields.iter().map(|field| field.name).collect())
        .unwrap_or_default()
}

/// A model package's model on a rank, as the causal runner computes with it, and its drafter
/// when it computes a draft function.
///
/// The model's instance is soft state (`specs/design.md` §2.2): a trap ends it, and the base
/// loads the same package again in a new instance and opens the model there over the tensors
/// the first `open` read, which the host keeps, so nothing is read again and the requests'
/// contexts, which the base holds, stay as they are (§8.4).
struct PackageModel {
    /// The model's instance, whose calls run one at a time, and the opened model's handle in it.
    /// The model that replaces it in an update computes its compared calls' references in it
    /// ([`replaces`]).
    instance: Arc<Loaded>,
    /// The instances traps ended, kept for the device tensors their `open` made: the graphs
    /// captured before a trap address them.
    retired: Mutex<Vec<Implementation<TensorHost>>>,
    /// The deployment's module of a model the module registers (its probed copy when probes
    /// attach to its functions, which `bracketed` names), `None` for a built-in package's, and
    /// the checkpoint's directory, to load the model again from.
    module: Option<Module>,
    /// The deployment's module, whether or not it registers the model: the module the rank's
    /// other packages (its runner) resolve in.
    deployment: Option<Module>,
    bracketed: Vec<String>,
    root: PathBuf,
    architecture: String,
    /// The rank's place in the mesh the model is opened at, and the order its routed blocks'
    /// experts are held in.
    mesh: DeviceMesh,
    order: ExpertOrder,
    /// What the model's routed blocks state of their experts, `None` for a model that routes
    /// none.
    routed: Option<ExpertShape>,
    /// The routed layers an expert group exchanges, which a step with no tokens of this rank's
    /// own runs ([`CausalLm::join_expert_step`]).
    exchanged: Vec<ExchangedLayer>,
    /// The routed blocks of the decoder stack by module path, each with its experts.
    routed_blocks: BTreeMap<String, u32>,
    hidden: u32,
    vocabulary: u32,
    dtype: DType,
    cache: CacheShape,
    /// The drafter's cache, when the model computes a draft function.
    draft: Option<CacheShape>,
    /// The recurrent state of the overwritten contexts: their runs of layers, the first
    /// context's first. A verification keeps the state after each of its tokens in the trail.
    states: Vec<StateShape>,
    /// The ids before each entry the model's forward reads, which every step lends it.
    history: Option<TokenHistory>,
    /// What backs each context the model declares, by name, in its order.
    backings: Vec<(String, Backing)>,
    /// The image processor of a model that encodes images (one that declares a context keyed by
    /// content); `None` for a model that takes none.
    images: Option<Images>,
}

/// What one call of the model's function computes over: the batch, its token ids, the rows
/// whose logits it computes and its sampling parameters, the cache its attention layers read
/// with the expert group's exchange of a model whose experts it exchanges, the recurrent state
/// of a model that keeps one, and the rows a draft continues from.
type Over<'a> = (
    &'a TokenBatch,
    (&'a Tensor, &'a Tensor, &'a Tensor),
    (&'a [KvCache], Option<&'a ExpertExchange>),
    Option<&'a RecurrentState>,
    Option<&'a Tensor>,
);

impl PackageModel {
    /// One call of the model's function `function` over `over`: the last hidden states and each
    /// logits row's token.
    ///
    /// When the package traps, its instance is loaded again ([`PackageModel::reload`]) and the
    /// call runs once more in the new one if the trapped call launched no kernel, so that it
    /// left nothing on the stream; otherwise the step fails with the trap, and the next call
    /// runs in the new instance.
    fn call(
        &self,
        function: &str,
        over: Over<'_>,
        select: &mut Select<'_>,
    ) -> nn::Result<(Tensor, Tensor)> {
        self.guarded(|model, loaded| model.attempt(loaded, function, over, select))
    }

    /// `attempt` in the serving instance, run once more in a new one when it trapped having
    /// launched no kernel ([`PackageModel::call`]).
    fn guarded<T>(
        &self,
        mut attempt: impl FnMut(&Self, &mut (Implementation<TensorHost>, u64)) -> nn::Result<T>,
    ) -> nn::Result<T> {
        let mut loaded = lock(&self.instance);
        let first = attempt(self, &mut loaded);
        let (instance, _) = &*loaded;
        let Some(trap) = instance.ended().map(str::to_owned) else {
            return first;
        };
        let launched = instance.host().launched;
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
        attempt(self, &mut loaded)
    }

    /// The model's `encode` of one image of `grid`: its patch rows `pixels` in, its rows written
    /// into `out`, the encoder output the rank keeps for the image. The context keyed by content
    /// is lent as those two halves, every other context as neither, and the grid in the record
    /// of the call's one request ([`GRID`]).
    fn encode(&self, grid: [u32; 3], pixels: &Tensor, out: &Tensor) -> nn::Result<()> {
        self.guarded(|model, loaded| {
            let (instance, handle) = (&mut loaded.0, loaded.1);
            let host = instance.host_mut();
            host.launched = 0;

            let contexts: Vec<(String, u32, u32)> = model
                .backings
                .iter()
                .map(|(name, backing)| match backing {
                    Backing::Content => (
                        name.clone(),
                        host.lend(pixels.clone()),
                        host.lend(out.clone()),
                    ),
                    _ => (name.clone(), 0, 0),
                })
                .collect();
            let [time, rows, columns] = grid;
            host.lend_requests(vec![Record {
                extra: HashMap::from([(GRID.to_owned(), format!("{time},{rows},{columns}"))]),
                ..Record::default()
            }]);
            let requests = [Request::new(RequestId(0), None)];

            let computed: Result<Outputs, _> = instance.call(
                &model.architecture,
                FORWARD,
                &(handle, ENCODE, 0u32, [0u32; 5], contexts, &requests[..]),
            );
            let host = instance.host_mut();
            // The base holds whatever the function returned, and releases it.
            let ended = computed.map_err(refused).and_then(|outputs| {
                let returned = outputs.chosen().into_iter().chain(outputs.last_hidden());
                for tensor in returned.chain(outputs.outputs().map(|(_, tensor)| tensor)) {
                    host.take(tensor.handle()).map_err(refused)?;
                }
                Ok(())
            });
            host.end_lending();
            ended
        })
    }

    /// Loads the model's package again in a new instance after a trap ended the serving one,
    /// and opens the model there over what the earlier host read.
    fn reload(&self, loaded: &mut (Implementation<TensorHost>, u64)) -> nn::Result<()> {
        let module = self
            .module
            .as_ref()
            .ok_or_else(|| refused("a built-in package's model is not loaded again"))?;
        let opened = loaded.0.host_mut().take_opened();
        let mut host = TensorHost::reopened(self.root.clone(), opened)
            .bracketing(self.bracketed.clone())
            .placed(self.mesh, self.order.clone());
        // The reloaded instance replaces what the trapped one replaced.
        host.replaced = Weak::clone(&loaded.0.host().replaced);
        let mut instance =
            Implementation::Module(Instance::new(module, host, Budget::MODEL).map_err(refused)?);
        let model = instance
            .call::<_, u64>(&self.architecture, OPEN, &(1u32, self.mesh))
            .map_err(refused);
        instance.host_mut().end_lending();
        let (ended, _) = std::mem::replace(loaded, (instance, model?));
        lock(&self.retired).push(ended);
        Ok(())
    }

    /// One call of `function` in the instance `loaded`.
    fn attempt(
        &self,
        loaded: &mut (Implementation<TensorHost>, u64),
        function: &str,
        (batch, (ids, logits, sampling), (cache, exchange), state, rows): Over<'_>,
        select: &mut Select<'_>,
    ) -> nn::Result<(Tensor, Tensor)> {
        let (instance, model) = (&mut loaded.0, loaded.1);
        let host = instance.host_mut();
        // A prefill with image rows states each token's rotary coordinates as its positions.
        let positions = batch.rope_positions.as_ref().unwrap_or(&batch.positions);
        let inputs = [
            host.lend(ids.clone()),
            host.lend(positions.clone()),
            host.lend(batch.query_offsets.clone()),
            host.lend(logits.clone()),
            host.lend(sampling.clone()),
        ];

        // Each declared context's two halves. An appended context of keys and values is
        // addressed through the batch's page tables and slot mapping, which the base's attention
        // kernel reads over the cache lent to the call; an overwritten context is its rows'
        // slots and the live state they index, written in place, whose snapshots the base keeps
        // and restores around the step; a context of rows is the rows a draft continues from,
        // and what a forward keeps in it is the step's last hidden states, which the runner
        // keeps; a context keyed by content is a prefill's image rows and their marks, and
        // neither half for a step without them.
        let mut first = 0;
        let mut overwritten = Vec::new();
        let mut kept = None;
        let mut contexts: Vec<(String, u32, u32)> = Vec::with_capacity(self.backings.len());
        for (name, backing) in &self.backings {
            let inert = || (batch.seq_lens.clone(), batch.slot_mapping.clone());
            let (past, present) = match backing {
                Backing::Content => {
                    let lent = match &batch.image_rows {
                        Some(rows) => (
                            host.lend(rows.features.clone()),
                            host.lend(rows.marks.clone()),
                        ),
                        None => (0, 0),
                    };
                    contexts.push((name.clone(), lent.0, lent.1));
                    continue;
                }
                Backing::Pages(_) | Backing::DraftPages(_) => inert(),
                Backing::Rows => match rows {
                    Some(rows) => (rows.clone(), rows.clone()),
                    None => inert(),
                },
                Backing::State(runs) => {
                    let layer = first;
                    first += runs.iter().map(|run| run.layers as usize).sum::<usize>();
                    match state {
                        Some(state) => {
                            let live = state
                                .live
                                .get(layer)
                                .and_then(|fields| fields.first())
                                .cloned()
                                .ok_or_else(|| {
                                    refused(format!(
                                        "no live state is lent for its context `{name}`"
                                    ))
                                })?;
                            let present = host.lend(live);
                            overwritten.push(Overwritten {
                                present,
                                first: layer,
                                fields: field_names(runs),
                            });
                            contexts.push((name.clone(), host.lend(state.slots.clone()), present));
                            continue;
                        }
                        None => inert(),
                    }
                }
            };
            let present = host.lend(present);
            if *backing == Backing::Rows {
                kept = Some(present);
            }
            contexts.push((name.clone(), host.lend(past), present));
        }

        // SAFETY: the batch, the cache, the state and the selection outlive the call below,
        // after which the lending ends.
        unsafe { host.lend_step(batch, (cache, exchange), (state, overwritten), select) };
        host.lend_rows(kept);
        let computed: Result<Outputs, _> = instance.call(
            &self.architecture,
            FORWARD,
            &(model, function, 0u32, inputs, contexts, NO_REQUESTS),
        );
        let host = instance.host_mut();
        let outputs = computed.map_err(refused).and_then(|outputs| {
            // A forward keeps in its context of rows the hidden states it returns, and nothing
            // else: those are what the runner keeps of the step.
            let returned = outputs.last_hidden().map(uniserve::tensor::Tensor::handle);
            if let Some(copied) = host.kept_rows()
                && Some(copied) != returned
            {
                return Err(refused(format!(
                    "its {function} keeps other rows than the hidden states it returns"
                )));
            }

            // The base holds every output from here on: the ones it reads, and the ones it
            // releases.
            let take = |host: &mut TensorHost, tensor: Option<&uniserve::tensor::Tensor>, what| {
                tensor
                    .ok_or_else(|| refused(format!("its {function} stated no {what}")))
                    .and_then(|tensor| host.take(tensor.handle()).map_err(refused))
            };
            let chosen = take(host, outputs.chosen(), "tokens")?;
            let hidden = take(host, outputs.last_hidden(), "hidden states")?;
            for (_, tensor) in outputs.outputs() {
                host.take(tensor.handle()).map_err(refused)?;
            }
            Ok((hidden, chosen))
        });
        host.end_lending();

        outputs
    }

    /// The refusal of a method the runner calls of a model that computes its layers apart.
    fn whole(&self) -> nn::Error {
        refused(format!(
            "{} computes a step whole in its forward",
            self.architecture
        ))
    }
}

impl CausalLm for PackageModel {
    fn embed_input_ids(&self, _ids: &Tensor) -> nn::Result<Tensor> {
        Err(self.whole())
    }

    fn forward(
        &self,
        _batch: &TokenBatch,
        _cache: &[KvCache],
        _state: Option<&RecurrentState>,
        _exchange: Option<&ExpertExchange>,
        _hidden: &Tensor,
    ) -> nn::Result<Tensor> {
        Err(self.whole())
    }

    fn compute_logits(&self, _hidden: &Tensor) -> nn::Result<Tensor> {
        Err(self.whole())
    }

    fn step(
        &self,
        batch: &TokenBatch,
        inputs: (&Tensor, &Tensor, &Tensor),
        (cache, state, exchange): (&[KvCache], Option<&RecurrentState>, Option<&ExpertExchange>),
        select: &mut dyn FnMut(&Tensor) -> nn::Result<Tensor>,
    ) -> Option<nn::Result<(Tensor, Tensor)>> {
        Some(self.call(
            "forward",
            (batch, inputs, (cache, exchange), state, None),
            select,
        ))
    }

    /// The routed layers the model's forward exchanges, each with no tokens of this rank's own,
    /// in the forward's order: what the forward's `expert_exchange` calls compute of them.
    fn join_expert_step(&self, exchange: &ExpertExchange) -> nn::Result<()> {
        if self.exchanged.is_empty() {
            return Err(nn::Error::Unsupported(format!(
                "{} exchanges no routed layer at this rank's place in the mesh, so it has no \
                 expert step to join",
                self.architecture
            )));
        }
        let loaded = lock(&self.instance);
        loaded.0.host().join(&self.exchanged, exchange)
    }
}

/// The model's draft function as the speculating runner's drafter: one draft step over the
/// drafter's cache and the rows it continues from, its proposals chosen by the runner's
/// selection.
impl nn::Drafter for PackageModel {
    fn cache(&self) -> CacheShape {
        self.draft.unwrap_or(self.cache)
    }

    fn forward(
        &self,
        _batch: &TokenBatch,
        _cache: &KvCache,
        _state: Option<&RecurrentState>,
        _embedded: &Tensor,
        _hidden: &Tensor,
    ) -> nn::Result<Tensor> {
        Err(self.whole())
    }

    /// The draft function's layers attend over its cache alone and keep no state.
    fn state_layers(&self) -> Vec<StateShape> {
        Vec::new()
    }

    fn step(
        &self,
        batch: &TokenBatch,
        (ids, hidden, logits): (&Tensor, &Tensor, &Tensor),
        cache: &KvCache,
        select: &mut dyn FnMut(&Tensor) -> nn::Result<Tensor>,
    ) -> Option<nn::Result<(Tensor, Tensor)>> {
        // A draft chooses by the selection alone: the ids stand for its sampling parameters,
        // which it reads none of.
        let over = (
            batch,
            (ids, logits, ids),
            (std::slice::from_ref(cache), None),
            None,
            Some(hidden),
        );
        Some(self.call("draft", over, select))
    }
}

impl TextModel for PackageModel {
    fn hidden(&self) -> u32 {
        self.hidden
    }

    fn vocabulary(&self) -> u32 {
        self.vocabulary
    }

    fn dtype(&self) -> DType {
        self.dtype
    }

    fn cache(&self) -> CacheShape {
        self.cache
    }

    fn state_layers(&self) -> Vec<StateShape> {
        self.states.clone()
    }

    fn experts(&self) -> Option<ExpertShape> {
        self.routed
    }

    fn expert_layers(&self) -> BTreeMap<String, u32> {
        self.routed_blocks.clone()
    }

    fn drafter(&self) -> Option<&dyn nn::Drafter> {
        self.draft.map(|_| self as &dyn nn::Drafter)
    }

    fn token_history(&self) -> Option<TokenHistory> {
        self.history
    }

    fn vision(&self) -> Option<&dyn Vision> {
        self.images.as_ref().map(|rules| rules as &dyn Vision)
    }
}

/// The images of a model that encodes images, as the rank sizes and places them: the family's
/// image processor's rules, and the model's `encode` ([`PackageModel::encode`]).
impl Vision for Images {
    fn image_grid(&self, height: u32, width: u32) -> nn::Result<[u32; 3]> {
        self.processor.grid(width, height).map_err(refused)
    }

    fn patch_format(&self) -> PatchFormat {
        self.format
    }

    fn image_rows(&self, grid: [u32; 3]) -> nn::Result<u32> {
        if grid[0] != 1 {
            return Err(refused(format!(
                "an image is one time step, not the grid {grid:?}"
            )));
        }
        let coordinates = self.processor.coordinates(grid).map_err(refused)?;

        Ok(coordinates.first().map_or(0, Vec::len) as u32)
    }

    fn max_image_rows(&self) -> u32 {
        self.processor.max_tokens()
    }

    /// One time step, its sides the most nearly equal whole merge blocks that make `rows` rows.
    fn bucket_grid(&self, rows: u32) -> nn::Result<[u32; 3]> {
        let merge = self.format.merge;
        let short = (1..=rows.isqrt())
            .rev()
            .find(|side| rows.is_multiple_of(*side));
        match short {
            Some(short) => Ok([1, short * merge, rows / short * merge]),
            None => Err(refused(format!("no image grid encodes to {rows} rows"))),
        }
    }

    fn position_axes(&self) -> u32 {
        self.axes
    }

    fn image_positions(&self, grid: [u32; 3], start: u32) -> nn::Result<Tensor> {
        let start = i32::try_from(start)
            .map_err(|_| refused(format!("an image block at position {start}")))?;
        let axes = self.processor.coordinates(grid).map_err(refused)?;
        let rows = axes.first().map_or(0, Vec::len);
        let values: Vec<i32> = axes.iter().flatten().map(|value| value + start).collect();

        Ok(Tensor::from_vec(
            values,
            (axes.len(), rows),
            &tensor::Device::Cpu,
        )?)
    }

    fn encode_image(&self, grid: [u32; 3], pixels: &Tensor, out: &Tensor) -> nn::Result<()> {
        let model = self
            .model
            .upgrade()
            .ok_or_else(|| refused("an image is encoded after its model was released"))?;
        let rows = self.image_rows(grid)? as usize;
        if out.dims() != [rows, model.hidden as usize] {
            return Err(refused(format!(
                "an image of {rows} rows written into {:?}",
                out.dims()
            )));
        }
        model.encode(grid, pixels, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The keys of `layers` attention layers of `kv_heads` heads of 128 BF16 elements written
    /// into the context `context`, as a forward of one token writes them.
    fn keys(context: &str, layers: usize, kv_heads: usize) -> Keys {
        let written = (0..layers)
            .map(|layer| (layer, (vec![1, kv_heads, 128], DType::BF16)))
            .collect();
        Keys::from([(context.to_owned(), written)])
    }

    /// The bytes a position of the attention layers' keys and values takes.
    const KV: usize = 4 * 2 * 8 * 128 * 2;

    /// The bytes of one row of the model's width: 2048 BF16 elements.
    const ROW: usize = 2048 * 2;

    /// What a forward of one token writes of a gated delta network's state in each of `layers`
    /// layers: a window of three inputs of 64 BF16 channels, and four FP32 matrices of 16 × 16.
    fn gated_delta(layers: usize) -> BTreeMap<String, BTreeMap<usize, Vec<StateField>>> {
        let fields = vec![
            StateField {
                name: host::WINDOW,
                dtype: DType::BF16,
                dims: vec![3, 64],
                stepwise: false,
                rows: StateRows::Window { history: 3 },
            },
            StateField {
                name: host::MATRICES,
                dtype: DType::F32,
                dims: vec![4, 16, 16],
                stepwise: false,
                rows: StateRows::Whole,
            },
        ];
        let written = (0..layers).map(|layer| (layer, fields.clone())).collect();
        BTreeMap::from([("gdn".to_owned(), written)])
    }

    /// The bytes one layer of [`gated_delta`] keeps.
    const GATED_DELTA: usize = 3 * 64 * 2 + 4 * 16 * 16 * 4;

    /// The declarations `contexts`, each by name.
    fn named(contexts: Vec<(&str, Context)>) -> Vec<(String, Context)> {
        contexts
            .into_iter()
            .map(|(name, context)| (name.to_owned(), context))
            .collect()
    }

    /// A hybrid model's declaration, the attention layers' keys and values appended and the
    /// gated delta layers' state overwritten, lays out the cache of the attention layers and a
    /// state of the layers the forward wrote, each with the fields it wrote, in one run.
    #[test]
    fn an_overwritten_context_is_laid_out_as_the_layers_its_forward_wrote() {
        let contexts = named(vec![
            ("kv", Context::append(KV)),
            ("gdn", Context::overwrite(3 * GATED_DELTA)),
        ]);
        let backings = layout(
            (&keys("kv", 4, 8), &Keys::new(), &BTreeMap::new()),
            &gated_delta(3),
            &BTreeMap::new(),
            (&contexts, ROW),
        )
        .unwrap();

        let [(_, Backing::Pages(cache)), (_, Backing::State(runs))] = &backings[..] else {
            panic!("{backings:?}");
        };
        assert_eq!((cache.layers, cache.kv_heads, cache.head_dim), (4, 8, 128));
        let [run] = &runs[..] else {
            panic!("{runs:?}");
        };
        assert_eq!(run.layers, 3);
        let names: Vec<&str> = run.fields.iter().map(|field| field.name).collect();
        assert_eq!(names, [host::WINDOW, host::MATRICES]);
        assert_eq!(run.layer_bytes().unwrap() as usize, GATED_DELTA);
    }

    /// An overwritten context whose declared bytes are not what its layers write refuses the
    /// model; one the forward wrote through no recurrent operator is one field of its bytes.
    #[test]
    fn an_overwritten_context_is_its_layers_bytes_or_one_field() {
        let contexts = named(vec![
            ("kv", Context::append(KV)),
            ("gdn", Context::overwrite(3 * GATED_DELTA + 1)),
        ]);
        let refusal = layout(
            (&keys("kv", 4, 8), &Keys::new(), &BTreeMap::new()),
            &gated_delta(3),
            &BTreeMap::new(),
            (&contexts, ROW),
        )
        .err()
        .map(|error| error.to_string())
        .unwrap_or_default();
        assert!(refusal.contains("declares"), "{refusal}");

        let contexts = named(vec![
            ("kv", Context::append(KV)),
            ("gdn", Context::overwrite(4096)),
        ]);
        let backings = layout(
            (&keys("kv", 4, 8), &Keys::new(), &BTreeMap::new()),
            &BTreeMap::new(),
            &BTreeMap::new(),
            (&contexts, ROW),
        )
        .unwrap();
        let [_, (_, Backing::State(runs))] = &backings[..] else {
            panic!("{backings:?}");
        };
        let [state] = &runs[..] else {
            panic!("{runs:?}");
        };
        assert_eq!(state.layers, 1);
        assert_eq!(state.layer_bytes().unwrap(), 4096);
    }

    /// A model with a drafter declares the drafter's keys and values, which only its draft
    /// writes, and the rows its forward keeps for the draft: they are the drafter's cache and
    /// the rows the runner keeps, beside the model's cache.
    #[test]
    fn a_drafter_s_contexts_are_its_cache_and_the_kept_rows() {
        const HIDDEN: usize = 2048;
        let contexts = named(vec![
            ("kv", Context::append(KV)),
            ("gdn", Context::overwrite(3 * GATED_DELTA)),
            ("hidden", Context::append(HIDDEN * 2)),
            ("draft", Context::append(2 * 8 * 128 * 2)),
        ]);
        let rows = BTreeMap::from([("hidden".to_owned(), (vec![1, HIDDEN], DType::BF16))]);
        let backings = layout(
            (&keys("kv", 4, 8), &keys("draft", 1, 8), &BTreeMap::new()),
            &gated_delta(3),
            &rows,
            (&contexts, ROW),
        )
        .unwrap();

        let kinds: Vec<&Backing> = backings.iter().map(|(_, backing)| backing).collect();
        assert!(matches!(kinds[0], Backing::Pages(cache) if cache.layers == 4));
        assert!(matches!(kinds[1], Backing::State(_)));
        assert_eq!(kinds[2], &Backing::Rows);
        assert!(matches!(kinds[3], Backing::DraftPages(cache) if cache.layers == 1));
    }

    /// A model that takes images declares its encoder's output, appended rows of its width keyed
    /// by content, beside its cache: the base keeps it as the rank's encoder outputs.
    #[test]
    fn a_context_keyed_by_content_is_the_encoder_outputs() {
        let contexts = named(vec![
            ("kv", Context::append(KV)),
            ("image", Context::append(ROW).content()),
        ]);
        let backings = layout(
            (&keys("kv", 4, 8), &Keys::new(), &BTreeMap::new()),
            &BTreeMap::new(),
            &BTreeMap::new(),
            (&contexts, ROW),
        )
        .unwrap();

        assert!(matches!(backings[0].1, Backing::Pages(_)));
        assert_eq!(backings[1], ("image".to_owned(), Backing::Content));
    }

    /// An appended context whose bytes are not what the layers write, a second one the forward
    /// writes, one nothing writes, a window, and a context keyed by content that is not rows of
    /// the model's width or is a second one refuse the model, each naming why.
    #[test]
    fn a_declaration_the_base_lays_out_no_cache_for_refuses_the_model() {
        let refused = |contexts: Vec<(&str, Context)>, written: Keys| match layout(
            (&written, &Keys::new(), &BTreeMap::new()),
            &BTreeMap::new(),
            &BTreeMap::new(),
            (&named(contexts), ROW),
        ) {
            Ok(_) => panic!("the declaration was laid out"),
            Err(error) => error.to_string(),
        };

        assert!(
            refused(vec![("kv", Context::append(KV + 2))], keys("kv", 4, 8))
                .contains("bytes a position")
        );
        let mut both = keys("a", 4, 8);
        both.extend(keys("b", 4, 8));
        assert!(
            refused(
                vec![("a", Context::append(KV)), ("b", Context::append(KV))],
                both
            )
            .contains("2 contexts")
        );
        assert!(
            refused(
                vec![("kv", Context::append(KV)), ("other", Context::append(KV))],
                keys("kv", 4, 8)
            )
            .contains("written by neither")
        );
        assert!(
            refused(
                vec![("kv", Context::append(KV).window(64))],
                keys("kv", 4, 8)
            )
            .contains("window")
        );
        assert!(
            refused(
                vec![
                    ("kv", Context::append(KV)),
                    ("image", Context::append(ROW + 2).content())
                ],
                keys("kv", 4, 8)
            )
            .contains("rows of the model's width")
        );
        assert!(
            refused(
                vec![
                    ("kv", Context::append(KV)),
                    ("image", Context::overwrite(ROW).content())
                ],
                keys("kv", 4, 8)
            )
            .contains("rows of the model's width")
        );
        assert!(
            refused(
                vec![
                    ("kv", Context::append(KV)),
                    ("image", Context::append(ROW).content()),
                    ("audio", Context::append(ROW).content())
                ],
                keys("kv", 4, 8)
            )
            .contains("one encoder's outputs")
        );
    }
}
