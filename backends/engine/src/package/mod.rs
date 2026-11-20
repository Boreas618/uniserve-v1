//! A model package served on a rank: the `Model` registered for the checkpoint's architecture,
//! opened in a unified wasm [`registry::Registry`] layering the deployment's module over
//! `uniserve-builtins`, as the causal runner's model (the architecture documentation, §4.2;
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
//! `sample` kernel being the runner's selection ([`crate::runner::model::CausalLm::step`]).
//!
//! A model that declares a context keyed by content takes images: the context is its encoder's
//! output, which the base lays out as the rank's encoder outputs, keyed by the image's digest
//! and kept on the device and in the host encoder pool (`crate::runner::vision`). The rank sizes
//! an image and lays its pixels out by the image processor the checkpoint's family binds to its
//! processor files, the rules request processing sized the image's block by
//! ([`processing::ImageProcessor`]), and the model's function `encode` computes the rows
//! ([`PackageModel::encode`]). A prefill lends the context as the rows its image tokens take and
//! their marks, with each token's rotary coordinates as its positions (`uniserve::context`).

#[cfg(test)]
mod c5_tests;
mod compute;
mod host;
pub(crate) mod pipeline;
#[cfg(test)]
mod profile;
mod rules;
mod video;
pub(crate) mod video_api;

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::{Arc, Mutex};

use nn::family::{ExpertOrder, ExpertShape, TextPlacement, TokenHistory};
use nn::{ExpertExchange, TokenBatch, WeightLoader};
use registry::{Access, Argument, Budget, Handle, Handles, Module, ObjectEntry, Objects, Registry};
use service::lock;
use tensor::{DType, Tensor};
use uniserve::context::Context;
use uniserve::mesh::{DeviceMesh, Split};
use uniserve::model::Outputs;
use uniserve::request::Request;

use crate::memory::context::{self, AttentionPlanes, ContextLayout, IndexKeys, StateField};
use crate::memory::pool::Blocks;
use crate::runner::model::{Images, StateViews};
use host::{ExchangedLayer, Files, Keys, Overwritten, Replaced, Select, ShapeHost, TensorHost};

/// The interface a model is registered under.
const MODEL: &str = "Model";

/// The methods of the interface `Model` in their declaration order (`uniserve::register`).
const OPEN: u32 = 0;
const STATE: u32 = 1;
const NEXT: u32 = 2;
const FORWARD: u32 = 3;
const COMPUTE_LOGITS: u32 = 4;

/// The requests a causal step lends its model's forward: none, its rows being in its tensors.
const NO_REQUESTS: &[Request] = &[];

/// The function of a model that computes an image's rows of its context keyed by content.
const ENCODE: &str = "encode";

/// A rank that holds every part of every tensor.
const WHOLE: DeviceMesh = DeviceMesh::WHOLE;

/// The live state inside [`Loaded`]: one unified [`Registry`] (`uniserve-builtins` + optional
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
            loaded.registry.objects_mut().handles_mut(),
        )?;
        *launched += 1;
        let made = loaded
            .registry
            .call::<_, Vec<u32>>("Kernel", key, host::LAUNCH_ARGUMENTS, &listed)
            .map_err(|error| error.to_string());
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
/// `uniserve-builtins` or the deployment's module, opened over the checkpoint's extents alone, so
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
    /// The model `module` or `uniserve-builtins` registers for the architecture of `checkpoint`,
    /// opened over the checkpoint's extents; `None` when neither registers a model for it.
    pub(crate) fn open(
        module: Option<&Module>,
        checkpoint: Arc<nn::Checkpoint>,
    ) -> nn::Result<Option<Self>> {
        let architecture = architecture(checkpoint.root())?;
        if !serves_architecture(module, &architecture)? {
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
        let (objects, host, checkpoint_handle) = ShapeHost::new(Arc::clone(&checkpoint))
            .with_format(load_format)
            .into_objects();
        let mut registry =
            Registry::with_builtins(module, objects, Budget::MODEL).map_err(refused)?;
        if !registry.resolves(MODEL, &architecture) {
            return Ok(None);
        }

        let model = registry
            .call::<_, u64>(MODEL, &architecture, OPEN, &(checkpoint_handle, WHOLE))
            .map_err(refused)?;
        registry.downgrade_owned(Objects::TENSOR_INTERFACE);
        let view = Request::new(uniserve::request::RequestId(0), None);
        let next_input = uniserve::abi::encode(&(model, view)).map_err(refused)?;
        Ok(Some(Self {
            registry,
            host,
            architecture,
            next_input,
        }))
    }

    /// What the request `waiting` states computes next: the function and the tokens that wait
    /// for it; `None` when the model ends the request.
    pub(crate) fn next(&mut self, waiting: Waiting) -> nn::Result<Option<uniserve::model::Call>> {
        lock(&self.host).begin_next(
            waiting.prompt,
            waiting.generated,
            waiting.uncomputed,
            waiting.extra,
        );
        let raw = self
            .registry
            .invoke(MODEL, &self.architecture, NEXT, &self.next_input);
        lock(&self.host).end_next(self.registry.objects_mut().handles_mut());
        let output = raw.map_err(refused)?;
        uniserve::abi::decode(&output).map_err(refused)
    }
}

/// The error of a call into the module, as the model library states a refusal.
fn refused(error: impl std::fmt::Display) -> nn::Error {
    nn::Error::Unsupported(format!("the deployment's model package: {error}"))
}

pub(crate) use crate::modules::{kernels, module};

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

/// The architecture the checkpoint states: the first of
/// `architectures` in its `config.json`, or the class a diffusers pipeline's index names
/// (`_class_name` of `model_index.json`, or of `modular_model_index.json` for a modular
/// pipeline).
///
/// # Errors
///
/// A checkpoint that holds none of these files, a file that cannot be read, or one that states
/// no architecture.
pub(crate) fn architecture(checkpoint: &Path) -> nn::Result<String> {
    let stated = [
        ("config.json", "/architectures/0"),
        ("model_index.json", "/_class_name"),
        ("modular_model_index.json", "/_class_name"),
    ];
    let (path, pointer) = stated
        .iter()
        .map(|(file, pointer)| (checkpoint.join(file), *pointer))
        .find(|(path, _)| path.is_file())
        .ok_or_else(|| nn::Error::Checkpoint {
            path: checkpoint.to_path_buf(),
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

/// Checks whether `module` or `uniserve-builtins` registers a model for `architecture` using
/// cached per-`Module` registration tables (instantiating each module at most once per process
/// instead of spinning up a fresh `Registry` `Store` on every query).
fn serves_architecture(module: Option<&Module>, architecture: &str) -> nn::Result<bool> {
    if let Some(module) = module
        && module
            .registrations(Budget::MODEL)
            .map_err(refused)?
            .resolve(MODEL, architecture)
            .is_some()
    {
        return Ok(true);
    }
    Ok(registry::builtins()
        .map_err(refused)?
        .registrations(Budget::MODEL)
        .map_err(refused)?
        .resolve(MODEL, architecture)
        .is_some())
}

/// Whether the deployment's `module` or a built-in model package registers a model for
/// `architecture`.
///
/// # Errors
///
/// A module whose `main` fails.
pub(crate) fn serves(
    module: Option<&Module>,
    _checkpoint: &nn::Checkpoint,
    architecture: &str,
) -> nn::Result<bool> {
    serves_architecture(module, architecture)
}

#[cfg(test)]
pub(crate) fn load(
    module: Option<&Module>,
    (architecture, family): (&str, &processing::Family),
    (checkpoint, mesh, order): (&nn::Checkpoint, DeviceMesh, &ExpertOrder),
    loader: &WeightLoader<'_>,
    bracketed: &[String],
) -> nn::Result<Arc<crate::package::PackageModel>> {
    load_with_format(
        module,
        (architecture, family),
        (checkpoint, mesh, order),
        loader,
        bracketed,
        "safetensors",
    )
}

pub(crate) fn load_with_format(
    module: Option<&Module>,
    (architecture, family): (&str, &processing::Family),
    (checkpoint, mesh, order): (&nn::Checkpoint, DeviceMesh, &ExpertOrder),
    loader: &WeightLoader<'_>,
    bracketed: &[String],
    load_format: &str,
) -> nn::Result<Arc<crate::package::PackageModel>> {
    if !serves_architecture(module, architecture)? {
        return Err(refused(format!(
            "no model is registered for {architecture}"
        )));
    }
    let opened = if load_format == "dummy" {
        Arc::new(nn::Checkpoint::config_only(checkpoint.root()))
    } else {
        Arc::new(nn::Checkpoint::open(checkpoint.root())?)
    };
    let (shape_objects, shape_host, shape_checkpoint) = ShapeHost::new(Arc::clone(&opened))
        .with_format(load_format)
        .ordered(order.clone())
        .into_objects();
    let mut shapes =
        Registry::with_builtins(module, shape_objects, Budget::MODEL).map_err(refused)?;
    if !shapes.resolves(MODEL, architecture) {
        return Err(refused(format!(
            "no model is registered for {architecture}"
        )));
    }
    let contexts = forward_one_token(
        &mut shapes,
        &shape_host,
        shape_checkpoint,
        architecture,
        mesh,
    )?;
    let model_from_deployment = shapes.resolves_in_deployment(MODEL, architecture);
    // Release the meta-device `Store` and its linear memory before instantiating the CUDA rank
    // `Store` and reading checkpoint weights.
    drop(shapes);
    let summary = lock(&shape_host).summary();
    drop(shape_host);

    let (table, dtype) = summary
        .embedding
        .ok_or_else(|| refused("its forward embeds no tokens"))?;
    let vocabulary = summary
        .vocabulary
        .ok_or_else(|| refused("its forward computes no logits over a vocabulary"))?;
    let backings = layout(
        (&summary.keys, &summary.draft_keys, &summary.index_keys),
        &summary.states,
        &summary.rows,
        (&contexts, row_bytes(&table, dtype)?),
    )?;
    let history = summary.history.map(|(width, fill)| TokenHistory {
        width: width as u32,
        fill: fill as u32,
    });
    let experts = summary.experts;
    let (routed, exchanged) = (summary.routed, summary.exchanged);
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

    // A model that encodes images sizes and lays them out by its family's image processor.
    let encodes = context::has_content(&backings);
    let images = match encodes {
        // A dummy deployment with only `config.json` may omit image processor sidecars.
        true if load_format == "dummy" => images(family, checkpoint, dtype).ok(),
        true => Some(images(family, checkpoint, dtype)?),
        false => None,
    };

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
    let files = Files::of(checkpoint).with_format(load_format);
    let (tensor_objects, tensor_host, tensor_checkpoint) = TensorHost::new(files.clone())
        .bracketing(bracketed.clone())
        .placed(mesh, order.clone())
        .into_objects();
    let mut registry =
        Registry::with_builtins(served.as_ref(), tensor_objects, Budget::MODEL).map_err(refused)?;
    if !registry.resolves(MODEL, architecture) {
        return Err(refused(format!(
            "no model is registered for {architecture}"
        )));
    }

    // SAFETY: the loader outlives the `open` below, after which the lending ends.
    unsafe { lock(&tensor_host).lend_loader(loader) };
    // A weight loader such as `load/dummy` may compile and launch device kernels during `open`.
    // When no execution context is installed on this thread (for example on a meta/host open),
    // install a meta context for the duration of `Model::open` and record every kernel it asks
    // for so the rank compiles them ahead of its device load.
    let fallback_ctx = ops::compute::device().is_err().then(|| {
        crate::modules::kernels::ensure_base();
        let ctx = ops::Context::meta(None);
        ctx.set_kernels(Arc::new(crate::modules::kernels::generation(0)));
        ctx.record_launches();
        ctx
    });
    let _fallback_guard = fallback_ctx.as_ref().map(ops::Context::enter);
    let model = registry.call::<_, u64>(MODEL, architecture, OPEN, &(tensor_checkpoint, mesh));
    drop(_fallback_guard);
    let open_keys: crate::modules::kernels::Keys = fallback_ctx
        .as_ref()
        .map(|ctx| {
            ctx.take_launches()
                .into_iter()
                .map(|(operator, key, _, _)| (operator, key))
                .collect()
        })
        .unwrap_or_default();
    // Materialize surviving uncast checkpoint weights before lending ends, then hold expert maps.
    let materialized = if model.is_ok() {
        lock(&tensor_host).materialize_stored(registry.objects_mut().handles_mut())
    } else {
        Ok(())
    };
    // Each routed block's experts are held in the slots its order states, the checkpoint's order
    // when the deployment states none.
    let held = lock(&tensor_host).hold_experts(&experts, &routed_blocks);
    lock(&tensor_host).end_lending(registry.objects_mut().handles_mut());
    // Every tensor created during `open` is published read-only from here on.
    registry.downgrade_owned(Objects::TENSOR_INTERFACE);
    materialized.map_err(refused)?;
    held.map_err(refused)?;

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
            } else if layout.planes.is_some() {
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

    if context::pages(&backings).is_none() {
        return Err(refused(
            "it declares no context of every layer's keys and values",
        ));
    }
    let drafts = context::draft_pages(&backings).is_some();

    Ok(Arc::new(PackageModel {
        instance: Arc::new(Loaded::new(registry, tensor_host, model)),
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
        exchanged,
        routed_blocks,
        hidden: table.get(1).copied().unwrap_or(0) as u32,
        vocabulary: vocabulary as u32,
        dtype,
        drafts,
        history,
        backings,
        images,
        open_keys,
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
        gather: Split::WHOLE,
        projection: projection(placement.sequence.projection),
        experts: match placement.tensor_experts && tensor.parts > 1 {
            true => tensor,
            false => split(placement.experts),
        },
        exchange: union,
    }
}

/// The interface's statement of how a sequence split's members reach their heads.
pub(crate) fn projection(projection: nn::family::Projection) -> uniserve::mesh::Projection {
    match projection {
        nn::family::Projection::Gather => uniserve::mesh::Projection::Gather,
        nn::family::Projection::Exchange => uniserve::mesh::Projection::Exchange,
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

/// The images of a model that encodes images: the image processor `family` binds to
/// `checkpoint`'s processor files, as request processing binds it to size the images' blocks,
/// read as patch rows of `dtype`. The worker binds it with no option: a deployment's processor
/// options are request processing's.
///
/// # Errors
///
/// A family that takes no images, processor files the checkpoint lacks or the family refuses.
fn images(
    family: &processing::Family,
    checkpoint: &nn::Checkpoint,
    dtype: DType,
) -> nn::Result<Images> {
    let processor: Box<dyn processing::ImageProcessor> =
        if let processing::Serving::Chat(processing::ChatProfile {
            images: Some(images),
            ..
        }) = family.serving
        {
            let files = images
                .processor_files()
                .iter()
                .map(|name| {
                    let path = checkpoint.root().join(name);
                    std::fs::read_to_string(&path).map_err(|source| nn::Error::Io { path, source })
                })
                .collect::<nn::Result<Vec<_>>>()?;
            images
                .bind(&files, &serde_json::Map::new())
                .map_err(|problem| nn::Error::Checkpoint {
                    path: checkpoint.root().to_path_buf(),
                    problem,
                })?
        } else if family.id == "package"
            && processing::qwen_vl::ProcessorConfig::FILES
                .iter()
                .all(|name| checkpoint.root().join(name).is_file())
        {
            let [image_name, video_name] = processing::qwen_vl::ProcessorConfig::FILES;
            let read = |name: &str| {
                let path = checkpoint.root().join(name);
                std::fs::read_to_string(&path).map_err(|source| nn::Error::Io { path, source })
            };
            let image_text = read(image_name)?;
            let video_text = read(video_name)?;
            let rules = processing::qwen_vl::ImageRules::parse(&image_text, &video_text).map_err(
                |problem| nn::Error::Checkpoint {
                    path: checkpoint.root().to_path_buf(),
                    problem,
                },
            )?;
            Box::new(rules)
        } else {
            return Err(refused(format!(
                "it encodes images, and the family {} takes none",
                family.id
            )));
        };

    Images::new(processor, dtype).map_err(refused)
}

/// Opens the model in `instance` at the rank `mesh` places, over extents, and runs its forward
/// of one token and its draft of one token: the contexts it declares, as the rank holds them. A model whose forward is every function it computes
/// writes its own cache in the draft as well, and keeps no drafter's.
fn forward_one_token(
    registry: &mut Registry,
    host: &Arc<Mutex<ShapeHost>>,
    checkpoint: Handle,
    architecture: &str,
    mesh: DeviceMesh,
) -> nn::Result<Vec<(String, Context)>> {
    let model: u64 = registry
        .call(MODEL, architecture, OPEN, &(checkpoint, mesh))
        .map_err(refused)?;
    registry.downgrade_owned(Objects::TENSOR_INTERFACE);
    let contexts: Vec<(String, Context)> = registry
        .call(MODEL, architecture, STATE, &model)
        .map_err(refused)?;

    for function in ["forward", "draft"] {
        let (inputs, lent) = lock(host).prepare_pass(
            registry.objects_mut().handles_mut(),
            function == "draft",
            &contexts,
        );
        let computed: Result<Outputs, _> = registry.call(
            MODEL,
            architecture,
            FORWARD,
            &(model, function, 0u32, inputs, lent, NO_REQUESTS),
        );
        match (function, computed) {
            ("forward", Ok(outputs)) => {
                let hidden = outputs.last_hidden().map(uniserve::tensor::Tensor::handle);
                let logits = hidden.and_then(|hidden_h| {
                    registry
                        .call::<_, u32>(MODEL, architecture, COMPUTE_LOGITS, &(model, hidden_h))
                        .ok()
                });
                lock(host).record_head_observation(registry.objects().handles(), hidden, logits);
                lock(host).finish_pass(registry.objects_mut().handles_mut(), false);
            }
            (_, Ok(_)) => lock(host).finish_pass(registry.objects_mut().handles_mut(), false),
            ("forward", Err(error)) => {
                lock(host).finish_pass(registry.objects_mut().handles_mut(), false);
                return Err(refused(error));
            }
            // A model that computes no draft function keeps no drafter.
            (_, Err(_)) => lock(host).finish_pass(registry.objects_mut().handles_mut(), true),
        }
    }

    Ok(contexts)
}

/// What the base lays out for the contexts a model declares, in the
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
///   snapshots the base keeps at block boundaries as checkpoints. Its layers are the ones the
///   forward's recurrent operators wrote, each with the fields they wrote (a convolution's
///   window, a delta rule's matrices); together they are the context's declared bytes. A context the forward wrote
///   through no such operator is one field of its bytes.
/// - An appended context keyed by content is the encoder outputs of the request's images, one
///   row of the model's width, `row` bytes, a position; a model has at most one.
///
/// Derives declaration-driven [`ContextLayout`]s from `Model::state` and the profile run:
/// supports sliding-window contexts (`context.kept()`), multiple appended
/// contexts, multiple overwritten contexts (including video diffusion state), and multiple
/// content-keyed contexts with zero fixed backing enum.
fn layout(
    (keys, draft_keys, index_keys): (&Keys, &Keys, &BTreeMap<String, (usize, usize)>),
    recorded: &BTreeMap<String, BTreeMap<usize, Vec<StateField>>>,
    rows: &BTreeMap<String, (Vec<usize>, DType)>,
    (contexts, row): (&[(String, Context)], usize),
) -> nn::Result<Vec<ContextLayout>> {
    let mut layouts: Vec<ContextLayout> = Vec::with_capacity(contexts.len());
    for (name, context) in contexts {
        if layouts.iter().any(|other| other.name == *name) {
            return Err(refused(format!(
                "it declares two contexts named `{name}`: the base keeps a request's contexts \
                 by name"
            )));
        }
        let bytes = context.bytes();
        let window = context.kept().unwrap_or(0);
        let entry = if context.keyed_by_content() {
            if !context.appends() || bytes != row {
                return Err(refused(format!(
                    "its context `{name}` keyed by content holds {bytes} bytes a position: the \
                     base keeps an encoder's output as appended rows of the model's width, {row} \
                     bytes"
                )));
            }
            ContextLayout::content(name.clone(), bytes as u64)
        } else if !context.appends() {
            ContextLayout::overwritten(
                name.clone(),
                bytes as u64,
                overwritten(name, bytes, recorded.get(name))?,
            )
        } else if let Some(layers) = keys.get(name) {
            let (layers, kv_heads, head_dim, index_keys) =
                pages(name, bytes, layers, index_keys.get(name))?;
            ContextLayout::appended_planes(
                name.clone(),
                window,
                bytes as u64,
                AttentionPlanes {
                    layers,
                    kv_heads,
                    head_dim,
                    index_keys,
                },
                None,
            )
        } else if let Some(layers) = draft_keys.get(name) {
            let (layers, kv_heads, head_dim, index_keys) =
                pages(name, bytes, layers, index_keys.get(name))?;
            ContextLayout::appended_planes(
                name.clone(),
                window,
                bytes as u64,
                AttentionPlanes {
                    layers,
                    kv_heads,
                    head_dim,
                    index_keys,
                },
                Some("draft".to_owned()),
            )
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
            // A declared appended context not touched in the one-token text probe (e.g. a
            // secondary modality context in a multi-context model) is kept as an ephemeral layout.
            ContextLayout::ephemeral_rows(name.clone(), bytes as u64)
        };
        layouts.push(entry);
    }

    Ok(layouts)
}

/// The appended context `name` of `bytes` a position whose attention layers write the keys
/// `layers`, by the layer's index in it, and keep beside them the index keys `index` states,
/// `(width, ratio)`: one key of `width` elements for every `ratio` positions. `(layers,
/// kv_heads, head_dim, index_keys)` as [`Backing::Pages`] holds them.
fn pages(
    name: &str,
    bytes: usize,
    layers: &BTreeMap<usize, (Vec<usize>, DType)>,
    index: Option<&(usize, usize)>,
) -> nn::Result<context::KeyValues> {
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
    Ok((
        count as u32,
        kv_heads as u32,
        head_dim as u32,
        index.map(|&(width, ratio)| IndexKeys {
            width: width as u32,
            ratio: ratio as u32,
        }),
    ))
}

/// The layers an overwritten context `name` of `bytes` is laid out as: the layers `written`
/// states, in order, each with its fields; one layer of one field of its bytes when the forward
/// wrote it through no recurrent operator.
fn overwritten(
    name: &str,
    bytes: usize,
    written: Option<&BTreeMap<usize, Vec<StateField>>>,
) -> nn::Result<Vec<Vec<StateField>>> {
    let Some(layers) = written.filter(|layers| !layers.is_empty()) else {
        return Ok(vec![vec![StateField {
            name: "overwritten",
            dtype: DType::U8,
            dims: vec![bytes],
        }]]);
    };
    if layers.keys().copied().ne(0..layers.len()) {
        return Err(refused(format!(
            "its forward writes the layers {:?} of its context `{name}`, not every layer from \
             the first",
            layers.keys().collect::<Vec<_>>()
        )));
    }

    let layers: Vec<Vec<StateField>> = layers.values().cloned().collect();
    let laid: u64 = layers
        .iter()
        .map(|fields| context::layer_bytes(fields))
        .sum::<crate::error::Result<u64>>()
        .map_err(refused)?;
    if laid != bytes as u64 {
        return Err(refused(format!(
            "its context `{name}` declares {bytes} bytes and its layers write {laid}"
        )));
    }
    Ok(layers)
}

/// The names of the fields of the layers `layers`, which every layer of an overwritten context
/// a kernel addresses by name keeps alike.
fn field_names(layers: &[Vec<StateField>]) -> Vec<&'static str> {
    layers
        .first()
        .map(|fields| fields.iter().map(|field| field.name).collect())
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

/// A model package's model on a rank, as the causal runner computes with it, and its drafter
/// when it computes a draft function.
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
    /// The deployment's module (its probed copy when probes attach to its functions, which
    /// `bracketed` names), `None` when running `uniserve-builtins` alone.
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
    /// The routed layers an expert group exchanges, which a step with no tokens of this rank's
    /// own runs ([`CausalLm::join_expert_step`]).
    exchanged: Vec<ExchangedLayer>,
    /// The routed blocks of the decoder stack by module path, each with its experts.
    routed_blocks: BTreeMap<String, u32>,
    hidden: u32,
    vocabulary: u32,
    dtype: DType,
    /// Whether the model computes a draft function, over a context of its own
    /// ([`Backing::DraftPages`]).
    drafts: bool,
    /// The ids before each entry the model's forward reads, which every step lends it.
    history: Option<TokenHistory>,
    /// What backs each context the model declares, by name, in its order.
    backings: Vec<ContextLayout>,
    /// The image processor of a model that encodes images (one that declares a context keyed by
    /// content); `None` for a model that takes none.
    images: Option<Images>,
    /// Kernel keys recorded during a meta `Model::open` (e.g. `load/dummy`'s `fill` kernel) so
    /// the rank compiles them ahead of its device load.
    open_keys: crate::modules::kernels::Keys,
}

/// What one call of the model's function computes over: the batch, its token ids, the rows
/// whose logits it computes and its sampling parameters, the appended context its attention
/// layers read with the expert group's exchange of a model whose experts it exchanges, the
/// buffers of the overwritten contexts of a model that declares any, and the rows a draft
/// continues from.
type Over<'a> = (
    &'a TokenBatch,
    (&'a Tensor, &'a Tensor, &'a Tensor),
    (&'a Blocks, Option<&'a ExpertExchange>),
    Option<&'a StateViews>,
    Option<&'a Tensor>,
);

impl PackageModel {
    /// Kernel keys launched during a meta `Model::open` (such as `load/dummy`'s fill kernel).
    pub(crate) fn open_keys(&self) -> &crate::modules::kernels::Keys {
        &self.open_keys
    }

    fn call(
        &self,
        function: &str,
        over: Over<'_>,
        select: &mut Select<'_>,
    ) -> nn::Result<(Tensor, Tensor)> {
        self.guarded(|model, loaded| model.attempt(loaded, function, over, select))
    }

    /// `attempt` in the serving registry; when a deployment model traps, unregisters it so a
    /// covered `uniserve-builtins` model takes over (or reloads a fresh deployment registry over
    /// the cached device tensors when nothing was covered beneath), and retries when no kernel
    /// had launched yet.
    fn guarded<T>(
        &self,
        mut attempt: impl FnMut(&Self, &mut LoadedState) -> nn::Result<T>,
    ) -> nn::Result<T> {
        let mut loaded = lock(&self.instance.0);
        let first = attempt(self, &mut loaded);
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
        attempt(self, &mut loaded)
    }

    fn encode(&self, grid: [u32; 3], pixels: &Tensor, out: &Tensor) -> nn::Result<()> {
        self.guarded(|model, loaded| {
            let handle = loaded.model;
            let (contexts, requests) = lock(&loaded.host).prepare_encode(
                loaded.registry.objects_mut().handles_mut(),
                &model.backings,
                grid,
                pixels,
                out,
            );

            let computed: Result<Outputs, _> = loaded.registry.call(
                MODEL,
                &model.architecture,
                FORWARD,
                &(handle, ENCODE, 0u32, [0u32; 5], contexts, &requests[..]),
            );
            let ended = computed.map_err(refused).and_then(|outputs| {
                let mut host = lock(&loaded.host);
                let handles = loaded.registry.objects_mut().handles_mut();
                let returned = outputs.chosen().into_iter().chain(outputs.last_hidden());
                for tensor in returned.chain(outputs.outputs().map(|(_, tensor)| tensor)) {
                    host.take(handles, tensor.handle()).map_err(refused)?;
                }
                Ok(())
            });
            lock(&loaded.host).end_lending(loaded.registry.objects_mut().handles_mut());
            ended
        })
    }

    /// Recovers after a deployment model trap by reloading a fresh instance of `self.module` over
    /// the cached device weights from `open` without rereading any checkpoint files.
    fn reload(&self, loaded: &mut LoadedState) -> nn::Result<()> {
        let module = self.module.as_ref();
        let (objects, host, checkpoint) = lock(&loaded.host)
            .reopened_from(
                self.files.clone(),
                self.bracketed.clone(),
                self.mesh,
                self.order.clone(),
            )
            .into_objects();
        let mut registry =
            Registry::with_builtins(module, objects, Budget::MODEL).map_err(refused)?;
        // Isolate `Model::open` from any enclosing `examine` / `capture` context so reopening
        // over cached tensors never records `open`'s weight-loading operator calls into the
        // caller's launch table or touches a capture stream.
        let open_ctx = ops::Context::meta(None);
        open_ctx.set_kernels(Arc::new(crate::modules::kernels::generation(0)));
        let open_guard = open_ctx.enter();
        let model = registry
            .call::<_, u64>(MODEL, &self.architecture, OPEN, &(checkpoint, self.mesh))
            .map_err(refused);
        drop(open_guard);
        let materialized = if model.is_ok() {
            lock(&host).materialize_stored(registry.objects_mut().handles_mut())
        } else {
            Ok(())
        };
        lock(&host).end_lending(registry.objects_mut().handles_mut());
        registry.downgrade_owned(Objects::TENSOR_INTERFACE);
        materialized.map_err(refused)?;
        let model = model?;
        *loaded = LoadedState {
            registry,
            host,
            model,
        };
        Ok(())
    }

    /// One call of `function` in the registry `loaded`.
    fn attempt(
        &self,
        loaded: &mut LoadedState,
        function: &str,
        (batch, (ids, logits, sampling), (pages, exchange), state, rows): Over<'_>,
        select: &mut Select<'_>,
    ) -> nn::Result<(Tensor, Tensor)> {
        let model = loaded.model;
        let (inputs, contexts) = {
            let mut host = lock(&loaded.host);
            let handles = loaded.registry.objects_mut().handles_mut();
            let positions = batch.rope_positions.as_ref().unwrap_or(&batch.positions);
            let inputs = [
                host.lend(handles, ids.clone(), Access::Read),
                host.lend(handles, positions.clone(), Access::Read),
                host.lend(handles, batch.query_offsets.clone(), Access::Read),
                host.lend(handles, logits.clone(), Access::Read),
                host.lend(handles, sampling.clone(), Access::Read),
            ];

            let mut first = 0;
            let mut overwritten = Vec::new();
            let mut kept = None;
            let mut appended = None;
            let mut contexts: Vec<(String, u32, u32)> = Vec::with_capacity(self.backings.len());
            for ctx in &self.backings {
                let name = &ctx.name;
                let inert = || (batch.seq_lens.clone(), batch.slot_mapping.clone());
                let (past, present) = if ctx.is_content() {
                    let lent = match &batch.image_rows {
                        Some(rows) => (
                            host.lend(handles, rows.features.clone(), Access::Read),
                            host.lend(handles, rows.marks.clone(), Access::Write),
                        ),
                        None => (0, 0),
                    };
                    contexts.push((name.clone(), lent.0, lent.1));
                    continue;
                } else if ctx.planes.is_some() {
                    if !ctx.written_by(function) {
                        inert()
                    } else {
                        let past = host.lend(handles, batch.seq_lens.clone(), Access::Read);
                        let present = host.lend(handles, batch.slot_mapping.clone(), Access::Write);
                        appended = Some(present);
                        contexts.push((name.clone(), past, present));
                        continue;
                    }
                } else if ctx.ephemeral {
                    match rows {
                        Some(rows) => (rows.clone(), rows.clone()),
                        None => inert(),
                    }
                } else if ctx.is_overwrite() {
                    let layers = &ctx.fields;
                    let layer = first;
                    first += layers.len();
                    match (state, &batch.state_blocks) {
                        (Some(views), Some(slots)) => {
                            let live = views
                                .get(layer)
                                .and_then(|fields| fields.first())
                                .cloned()
                                .ok_or_else(|| {
                                    refused(format!("no state is lent for its context `{name}`"))
                                })?;
                            let present = host.lend(handles, live, Access::Write);
                            overwritten.push(Overwritten {
                                present,
                                first: layer,
                                fields: field_names(layers),
                                elements: field_elements(layers),
                            });
                            contexts.push((
                                name.clone(),
                                host.lend(handles, slots.clone(), Access::Read),
                                present,
                            ));
                            continue;
                        }
                        _ => inert(),
                    }
                } else {
                    inert()
                };
                let present = host.lend(handles, present, Access::Write);
                if ctx.ephemeral {
                    kept = Some(present);
                }
                contexts.push((
                    name.clone(),
                    host.lend(handles, past, Access::Read),
                    present,
                ));
            }

            let present = appended.ok_or_else(|| {
                refused(format!(
                    "it declares no context of the keys and values its {function} writes"
                ))
            })?;
            // SAFETY: the batch, the context, the buffers and the selection outlive the call below,
            // after which the lending ends.
            unsafe {
                host.lend_step(
                    batch,
                    ((present, pages), exchange),
                    (state, overwritten),
                    select,
                );
            }
            host.lend_rows(kept);
            (inputs, contexts)
        };

        let computed: Result<Outputs, _> = loaded.registry.call(
            MODEL,
            &self.architecture,
            FORWARD,
            &(model, function, 0u32, inputs, contexts, NO_REQUESTS),
        );
        let outputs = computed.map_err(refused).and_then(|outputs| {
            let mut host = lock(&loaded.host);
            let handles = loaded.registry.objects_mut().handles_mut();
            let returned = outputs.last_hidden().map(uniserve::tensor::Tensor::handle);
            if let Some(copied) = host.kept_rows()
                && Some(copied) != returned
            {
                return Err(refused(format!(
                    "its {function} keeps other rows than the hidden states it returns"
                )));
            }

            let take = |host: &mut TensorHost,
                        handles: &mut Handles<ObjectEntry>,
                        tensor: Option<&uniserve::tensor::Tensor>,
                        what| {
                tensor
                    .ok_or_else(|| refused(format!("its {function} stated no {what}")))
                    .and_then(|tensor| host.take(handles, tensor.handle()).map_err(refused))
            };
            let chosen = take(&mut host, handles, outputs.chosen(), "tokens")?;
            let hidden = take(&mut host, handles, outputs.last_hidden(), "hidden states")?;
            for (_, tensor) in outputs.outputs() {
                host.take(handles, tensor.handle()).map_err(refused)?;
            }
            Ok((hidden, chosen))
        });
        lock(&loaded.host).end_lending(loaded.registry.objects_mut().handles_mut());

        outputs
    }

    /// Computes logits from final normalized hidden rows via `Model::compute_logits`.
    pub fn compute_logits(&self, hidden: &Tensor) -> nn::Result<Tensor> {
        self.guarded(|model, loaded| {
            let handle = loaded.model;
            let lent = lock(&loaded.host)
                .prepare_logits(loaded.registry.objects_mut().handles_mut(), hidden);

            let computed: Result<u32, _> =
                loaded
                    .registry
                    .call(MODEL, &model.architecture, COMPUTE_LOGITS, &(handle, lent));
            let logits = computed.map_err(refused).and_then(|logits| {
                lock(&loaded.host)
                    .take(loaded.registry.objects_mut().handles_mut(), logits)
                    .map_err(refused)
            });
            lock(&loaded.host).end_lending(loaded.registry.objects_mut().handles_mut());
            logits
        })
    }

    /// Runs one step of `function` (default `"forward"`) over `batch`, contexts, and `select`.
    pub fn step(
        &self,
        batch: &TokenBatch,
        inputs: (&Tensor, &Tensor, &Tensor),
        (pages, state, exchange): (&Blocks, Option<&StateViews>, Option<&ExpertExchange>),
        select: &mut dyn FnMut(&Tensor) -> nn::Result<Tensor>,
    ) -> nn::Result<(Tensor, Tensor)> {
        self.call(
            "forward",
            (batch, inputs, (pages, exchange), state, None),
            select,
        )
    }

    /// Runs one drafter step (`"draft"`) over `batch`, `ids`, `hidden`, `logits`, and `pages`.
    pub fn draft_step(
        &self,
        batch: &TokenBatch,
        (ids, hidden, logits): (&Tensor, &Tensor, &Tensor),
        pages: &Blocks,
        select: &mut dyn FnMut(&Tensor) -> nn::Result<Tensor>,
    ) -> nn::Result<(Tensor, Tensor)> {
        let over = (batch, (ids, logits, ids), (pages, None), None, Some(hidden));
        self.call("draft", over, select)
    }

    /// Runs verification draft acceptance strictly through the registered `"accept"` kernel
    /// (`uniserve-builtins::BuiltinAccept`, `packages/accept`, or `packages/mock::Agreed`).
    pub fn accept(
        &self,
        chosen: &Tensor,
        drafts: &Tensor,
        windows: &Tensor,
        firsts: &Tensor,
    ) -> nn::Result<(Tensor, Tensor)> {
        self.accept_in_module((chosen, drafts, windows, firsts))
    }

    /// Joins an expert-parallel step for ranks serving routed experts with no local tokens.
    pub fn join_expert_step(&self, exchange: &ExpertExchange) -> nn::Result<()> {
        if self.exchanged.is_empty() {
            return Err(nn::Error::Unsupported(format!(
                "{} exchanges no routed layer at this rank's place in the mesh, so it has no \
                 expert step to join",
                self.architecture
            )));
        }
        let loaded = lock(&self.instance.0);
        let result = lock(&loaded.host).join(&self.exchanged, exchange);
        drop(loaded);
        result
    }

    /// Dispatches `"accept"` strictly through the unified package `Registry` (`Kernel<Accept>`).
    fn accept_in_module(
        &self,
        (chosen, drafts, windows, firsts): (&Tensor, &Tensor, &Tensor, &Tensor),
    ) -> nn::Result<(Tensor, Tensor)> {
        self.guarded(|_, loaded| {
            let registered = loaded.registry.covering("Kernel", ACCEPT);
            let compares = lock(&loaded.host).compares(ACCEPT);

            let rows = firsts.dims1()?;
            let agreed = Tensor::zeros(rows, DType::U32, chosen.device())?;
            let last = Tensor::zeros(rows, DType::U32, chosen.device())?;
            let (read, written) = {
                let mut host = lock(&loaded.host);
                let handles = loaded.registry.objects_mut().handles_mut();
                let read = [chosen, drafts, windows, firsts]
                    .map(|tensor| host.lend(handles, tensor.clone(), Access::Read));
                let written = [
                    host.lend(handles, agreed, Access::Write),
                    host.lend(handles, last, Access::Write),
                ];
                (read, written)
            };
            let arguments: Vec<registry::Argument> = read
                .iter()
                .map(|handle| registry::Argument::Read(*handle))
                .chain(
                    written
                        .iter()
                        .map(|handle| registry::Argument::Write(*handle)),
                )
                .collect();

            let computed = kernel_call(
                loaded,
                registered.as_deref(),
                compares,
                &arguments,
                &written,
            );
            let outputs = {
                let host = lock(&loaded.host);
                let handles = loaded.registry.objects().handles();
                written.map(|handle| host.tensor(handles, handle).cloned())
            };
            lock(&loaded.host).end_lending(loaded.registry.objects_mut().handles_mut());
            computed.map_err(refused)?;
            let [agreed, last] = outputs;
            Ok((agreed.map_err(refused)?, last.map_err(refused)?))
        })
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

    pub fn has_drafter(&self) -> bool {
        self.drafts
    }

    pub fn token_history(&self) -> Option<TokenHistory> {
        self.history
    }

    pub fn images(&self) -> Option<&Images> {
        self.images.as_ref()
    }

    pub fn encode_image(&self, grid: [u32; 3], pixels: &Tensor, out: &Tensor) -> nn::Result<()> {
        let images = self
            .images
            .as_ref()
            .ok_or_else(|| refused("it encodes no image"))?;
        let rows = images.image_rows(grid)? as usize;
        if out.dims() != [rows, self.hidden as usize] {
            return Err(refused(format!(
                "an image of {rows} rows written into {:?}",
                out.dims()
            )));
        }
        self.encode(grid, pixels, out)
    }

    pub fn module(&self) -> Option<Module> {
        self.deployment.clone()
    }

    pub fn replaces(&self, serving: &Arc<PackageModel>) {
        let replaced = Some(Arc::clone(&serving.instance) as Arc<dyn Replaced>);
        let loaded = lock(&self.instance.0);
        lock(&loaded.host).replace(replaced.as_ref());
    }
}

/// The operator a verification's acceptance is (`uniserve::speculative::Accept`).
const ACCEPT: &str = "accept";

fn kernel_call(
    loaded: &mut LoadedState,
    registered: Option<&str>,
    compares: bool,
    arguments: &[registry::Argument],
    written: &[u32],
) -> Result<(), String> {
    let key = ACCEPT;
    let path = registered.unwrap_or(ACCEPT);

    ops::begin_call(key).map_err(|error| error.to_string())?;
    let launched = (|| {
        if compares {
            let mut host = lock(&loaded.host);
            let handles = loaded.registry.objects_mut().handles_mut();
            host.lend_compare(handles, written)?;
        }
        let candidate = loaded
            .registry
            .call::<_, Vec<u32>>("Kernel", key, host::LAUNCH_ARGUMENTS, &arguments)
            .map(drop)
            .map_err(|error| error.to_string());
        if !compares {
            return candidate;
        }
        let mut host = lock(&loaded.host);
        let handles = loaded.registry.objects_mut().handles_mut();
        let restored = host.restore_compare(handles, written);
        candidate.and(restored)?;
        host.compare_call(handles, key, arguments, written)
    })();
    let ended = ops::end_call(path, ops::PACKAGE).map_err(|error| error.to_string());
    launched.and(ended)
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
            },
            StateField {
                name: host::MATRICES,
                dtype: DType::F32,
                dims: vec![4, 16, 16],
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

        let [kv, gdn] = &backings[..] else {
            panic!("{backings:?}");
        };
        let planes = kv.planes.expect("kv attention planes");
        assert_eq!(
            (planes.layers, planes.kv_heads, planes.head_dim),
            (4, 8, 128)
        );
        assert!(gdn.is_overwrite());
        assert_eq!(gdn.fields.len(), 3);
        for fields in &gdn.fields {
            let names: Vec<&str> = fields.iter().map(|field| field.name).collect();
            assert_eq!(names, [host::WINDOW, host::MATRICES]);
            assert_eq!(context::layer_bytes(fields).unwrap() as usize, GATED_DELTA);
        }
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
        let [_, gdn] = &backings[..] else {
            panic!("{backings:?}");
        };
        assert!(gdn.is_overwrite());
        let [fields] = &gdn.fields[..] else {
            panic!("{:?}", gdn.fields);
        };
        assert_eq!(context::layer_bytes(fields).unwrap(), 4096);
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

        assert_eq!(backings[0].planes.unwrap().layers, 4);
        assert!(backings[0].writer.is_none());
        assert!(backings[1].is_overwrite());
        assert!(backings[2].ephemeral);
        assert_eq!(backings[3].planes.unwrap().layers, 1);
        assert_eq!(backings[3].writer.as_deref(), Some("draft"));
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

        assert!(backings[0].planes.is_some());
        assert_eq!(backings[1].name, "image");
        assert!(backings[1].is_content());
    }

    /// Declaration-driven contexts accept sliding windows and multiple contexts (the architecture documentation
    /// C3) while refusing byte-width mismatches and non-appended content contexts.
    #[test]
    fn declaration_driven_contexts_accept_windows_and_multiple_contexts_and_refuse_mismatches() {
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

        // Sliding window + multiple appended + multiple content contexts are all supported (C3).
        let mut both = keys("a", 4, 8);
        both.extend(keys("b", 4, 8));
        let multi = layout(
            (&both, &Keys::new(), &BTreeMap::new()),
            &BTreeMap::new(),
            &BTreeMap::new(),
            (
                &named(vec![
                    ("a", Context::append(KV)),
                    ("b", Context::append(KV).window(64)),
                    ("image", Context::append(ROW).content()),
                    ("audio", Context::append(ROW).content()),
                ]),
                ROW,
            ),
        )
        .unwrap();
        assert_eq!(multi.len(), 4);
        assert_eq!(multi[0].decl.window, 0);
        assert_eq!(multi[1].decl.window, 64);
        assert!(multi[2].is_content() && multi[3].is_content());
    }
}
