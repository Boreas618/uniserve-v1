//! A model package served on a rank: the `Model` a deployment's module registers for the
//! checkpoint's architecture, opened in an instance of the module, as the causal runner's
//! model (`specs/design.md` §4.2).
//!
//! The base resolves the architecture the checkpoint states (`architectures[0]`) in the
//! module's registry; a module that registers none leaves the checkpoint to the model families
//! the engine holds. A registered model is opened twice:
//!
//! - over extents alone ([`host::ShapeHost`]), whose forward of one token states what the base
//!   allocates before it computes anything: each attention layer's keys and values, the
//!   hidden width, the element type and the vocabulary;
//! - on the rank ([`host::TensorHost`]), its weights read through the rank's loader, where its
//!   forward runs once per captured bucket and is replayed from then on.
//!
//! A step is the model's own forward, whole: token ids in, each row's token out, the base's
//! `sample` kernel being the runner's selection ([`nn::CausalLm::step`]).

mod compute;
mod host;
mod operators;
#[cfg(test)]
mod profile;
pub(crate) mod video;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use nn::family::{
    CacheShape, ExpertShape, StateField, StateRows, StateShape, TextModel, TokenHistory,
};
use nn::{CausalLm, ExpertExchange, KvCache, RecurrentState, TokenBatch, WeightLoader};
use registry::{Budget, Instance, Module};
use service::lock;
use tensor::{DType, Tensor};
use uniserve::context::Context;
use uniserve::mesh::{DeviceMesh, Split};
use uniserve::model::Outputs;

use host::{Overwritten, Select, ShapeHost, TensorHost};

/// The interface a model is registered under.
const MODEL: &str = "Model";

/// The methods of the interface `Model` in their declaration order (`uniserve::register`).
const OPEN: u32 = 0;
const STATE: u32 = 1;
const FORWARD: u32 = 3;

/// The requests a causal step lends its model's forward: none, its rows being in its tensors.
const NO_REQUESTS: &[uniserve::request::Request] = &[];

/// A rank that holds every part of every tensor.
const WHOLE: DeviceMesh = DeviceMesh {
    tensor: Split::WHOLE,
    pipeline: Split::WHOLE,
    sequence: Split::WHOLE,
    experts: Split::WHOLE,
};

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
    let file = build(Path::new(&package.directory))?;
    let bytes = std::fs::read(&file).map_err(|source| nn::Error::Io { path: file, source })?;
    let module = Module::new(&bytes).map_err(refused)?;
    modules.insert(package.clone(), module.clone());
    Ok(module)
}

/// Builds the root crate in `directory` for wasm32 and returns its module's file.
fn build(directory: &Path) -> nn::Result<PathBuf> {
    let cache = service::cache_directory()
        .map_err(|source| nn::Error::Io {
            path: PathBuf::from("$XDG_CACHE_HOME"),
            source,
        })?
        .join("packages");
    let manifest = directory.join("Cargo.toml");

    // The toolchain the crate pins (its `rust-toolchain.toml`, or the tree's it lies in), run
    // through rustup's cargo when the process's environment names none.
    let cargo = std::env::var_os("CARGO")
        .map(PathBuf::from)
        .or_else(|| {
            let home = std::env::var_os("HOME")?;
            Some(PathBuf::from(home).join(".cargo/bin/cargo"))
        })
        .filter(|cargo| cargo.exists())
        .unwrap_or_else(|| PathBuf::from("cargo"));
    let output = std::process::Command::new(cargo)
        .current_dir(directory)
        .args(["build", "--release", "--offline", "--quiet"])
        .args(["--target", "wasm32-unknown-unknown"])
        .args(["--message-format", "json-render-diagnostics"])
        .arg("--manifest-path")
        .arg(&manifest)
        .arg("--target-dir")
        .arg(&cache)
        .output()
        .map_err(|source| nn::Error::Io {
            path: manifest.clone(),
            source,
        })?;
    if !output.status.success() {
        return Err(refused(format!(
            "building {}: {}",
            directory.display(),
            String::from_utf8_lossy(&output.stderr)
        )));
    }

    // The binary's artifact: the one executable the build reports.
    output
        .stdout
        .split(|byte| *byte == b'\n')
        .filter_map(|line| serde_json::from_slice::<serde_json::Value>(line).ok())
        .filter(|message| message["reason"] == "compiler-artifact")
        .find_map(|message| message["executable"].as_str().map(PathBuf::from))
        .ok_or_else(|| {
            refused(format!(
                "{} builds no binary: a deployment's root crate is a program with a `main`",
                directory.display()
            ))
        })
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

/// Whether `module` registers a model for `architecture`.
///
/// # Errors
///
/// A module whose `main` fails.
pub(crate) fn serves(
    module: &Module,
    checkpoint: &nn::Checkpoint,
    architecture: &str,
) -> nn::Result<bool> {
    // Registration reads no weight, so the instance's host opens nothing: a pipeline's root,
    // whose components hold the shards, is asked the same way as a transformers checkpoint.
    let host = TensorHost::new(checkpoint.root().to_path_buf());
    let instance = Instance::new(module, host, Budget::MODEL).map_err(refused)?;
    Ok(instance.table().resolve(MODEL, architecture).is_some())
}

/// The paths `package`'s module registers kernels at (the interface `Kernel`), its `main`
/// having run in an instance over no checkpoint; none for no package. What an update from one
/// package to another changes of the kernels its calls resolve to is the difference of the two.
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
/// weights.
///
/// The model is first opened over extents alone, whose forward of one token states what the
/// base lays out before it computes: each attention layer's keys and values, the hidden width,
/// the element type and the vocabulary ([`ShapeHost`]). The base lays out one appended context
/// of every layer's keys and values.
///
/// # Errors
///
/// A module that registers no model for the architecture, an instance that fails, a split of
/// the model (a package's model is served whole on one rank), or a forward that states another
/// cache than that context.
pub(crate) fn load(
    module: &Module,
    architecture: &str,
    checkpoint: &nn::Checkpoint,
    loader: &WeightLoader<'_>,
) -> nn::Result<Arc<dyn TextModel>> {
    let opened = nn::Checkpoint::open(checkpoint.root())?;
    let mut shapes =
        Instance::new(module, ShapeHost::new(opened), Budget::MODEL).map_err(refused)?;
    let contexts = forward_one_token(&mut shapes, architecture)?;
    let host = shapes.host();

    let (table, dtype) = host
        .embedding
        .clone()
        .ok_or_else(|| refused("its forward embeds no tokens"))?;
    let vocabulary = host
        .vocabulary
        .ok_or_else(|| refused("its forward computes no logits over a vocabulary"))?;
    let (cache, runs) = layout(&host.keys, &host.states, &contexts)?;
    let declared = contexts
        .iter()
        .map(|(name, context)| (name.clone(), context.appends()))
        .collect();
    let experts = host.experts.clone();

    let mut instance = Instance::new(
        module,
        TensorHost::new(checkpoint.root().to_path_buf()),
        Budget::MODEL,
    )
    .map_err(refused)?;

    // SAFETY: the loader outlives the `open` below, after which the lending ends.
    unsafe { instance.host_mut().lend_loader(loader) };
    let model = instance.call::<_, u64>(MODEL, architecture, OPEN, &(1u32, WHOLE));
    // The routed blocks' experts are held in the checkpoint's order, each in its own slot.
    let held = instance.host_mut().hold_experts(&experts);
    instance.host_mut().end_lending();
    held.map_err(refused)?;

    Ok(Arc::new(PackageModel {
        instance: Mutex::new((instance, model.map_err(refused)?)),
        retired: Mutex::new(Vec::new()),
        module: module.clone(),
        root: checkpoint.root().to_path_buf(),
        architecture: architecture.to_owned(),
        hidden: table.get(1).copied().unwrap_or(0) as u32,
        vocabulary: vocabulary as u32,
        dtype,
        cache,
        states: runs.concat(),
        runs,
        declared,
    }))
}

/// Opens the model in `instance`, over extents, and runs its forward of one token: the
/// contexts it declares.
fn forward_one_token(
    instance: &mut Instance<ShapeHost>,
    architecture: &str,
) -> nn::Result<Vec<(String, Context)>> {
    let model: u64 = instance
        .call(MODEL, architecture, OPEN, &(1u32, WHOLE))
        .map_err(refused)?;
    let contexts: Vec<(String, Context)> = instance
        .call(MODEL, architecture, STATE, &model)
        .map_err(refused)?;

    // One token: its id, its position, the offsets of one request, the one row whose token is
    // chosen and its sampling parameters; each context's two halves.
    let host = instance.host_mut();
    let inputs = [
        host.lend(&[1], DType::U32),
        host.lend(&[1], DType::I32),
        host.lend(&[2], DType::U32),
        host.lend(&[1], DType::U32),
        host.lend(&[1], DType::F32),
    ];
    let lent: Vec<(String, u32, u32)> = contexts
        .iter()
        .map(|(name, _)| {
            let (past, present) = host.lend_context(name);
            (name.clone(), past, present)
        })
        .collect();
    let forward: Result<Outputs, _> = instance.call(
        MODEL,
        architecture,
        FORWARD,
        &(model, "forward", 0u32, inputs, lent, NO_REQUESTS),
    );
    instance.host_mut().end_call();
    forward.map_err(refused)?;

    Ok(contexts)
}

/// What the base lays out for the contexts a model declares (`specs/design.md` §6.2), in the
/// order it declares them: the attention cache its keys `keys` state, and a recurrent state of
/// each overwritten context, from what the forward of one token wrote of it (`recorded`, each
/// context's layers' fields by the context's name).
///
/// - The appended context of every attention layer's keys and values is the cache: its bytes a
///   position are what the forward of one token wrote for every layer, and a model declares one.
/// - An overwritten context is a state a request keeps, written in place by every step, whose
///   snapshots the base keeps at block boundaries as checkpoints ([`nn::family::StateShape`]).
///   Its layers are the ones the forward's recurrent operators wrote, each with the fields they
///   wrote (a convolution's window, a delta rule's matrices), in runs of layers of the same
///   fields; together they are the context's declared bytes. A context the forward wrote
///   through no such operator is one field of its bytes.
///
/// A window or a keying by content has no layout for a package yet, and refuses the model.
fn layout(
    keys: &BTreeMap<usize, (Vec<usize>, DType)>,
    recorded: &BTreeMap<String, BTreeMap<usize, Vec<StateField>>>,
    contexts: &[(String, Context)],
) -> nn::Result<(CacheShape, Vec<Vec<StateShape>>)> {
    let layers = keys.len();
    let Some((key, dtype)) = keys.values().next() else {
        return Err(refused("its forward attends over no keys"));
    };
    let &[_, kv_heads, head_dim] = key.as_slice() else {
        return Err(refused(format!(
            "its keys are {key:?}, not [tokens, heads, head_dim]"
        )));
    };
    if keys.values().any(|other| other.0 != *key) || keys.keys().copied().ne(0..layers) {
        return Err(refused(
            "its attention layers write keys of different shapes or indices",
        ));
    }

    let element = dtype
        .size_in_bytes()
        .ok_or_else(|| refused("its keys are of an element type of no whole bytes"))?;
    let written = layers * 2 * kv_heads * head_dim * element;
    let mut appended = 0;
    let mut states = Vec::new();
    for (name, context) in contexts {
        if context.kept().is_some() || context.keyed_by_content() {
            return Err(refused(format!(
                "its context `{name}` declares a window or a keying by content, which the base \
                 lays out for no package yet"
            )));
        }
        if !context.appends() {
            states.push(overwritten(name, context.bytes(), recorded.get(name))?);
            continue;
        }
        if context.bytes() != written {
            return Err(refused(format!(
                "its appended context `{name}` holds {} bytes a position and its layers write \
                 {written} bytes a token",
                context.bytes()
            )));
        }
        appended += 1;
    }
    if appended != 1 {
        return Err(refused(format!(
            "it declares {appended} appended contexts: the base lays out one of every layer's \
             keys and values"
        )));
    }

    let cache = CacheShape {
        layers: layers as u32,
        kv_heads: kv_heads as u32,
        head_dim: head_dim as u32,
        index_keys: None,
    };
    Ok((cache, states))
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

/// A model package's model on a rank, as the causal runner computes with it.
///
/// The model's instance is soft state (`specs/design.md` §2.2): a trap ends it, and the base
/// loads the same package again in a new instance and opens the model there over the tensors
/// the first `open` read, which the host keeps, so nothing is read again and the requests'
/// contexts, which the base holds, stay as they are (§8.4).
struct PackageModel {
    /// The model's instance, whose calls run one at a time, and the opened model's handle in it.
    instance: Mutex<(Instance<TensorHost>, u64)>,
    /// The instances traps ended, kept for the device tensors their `open` made: the graphs
    /// captured before a trap address them.
    retired: Mutex<Vec<Instance<TensorHost>>>,
    /// The deployment's module and the checkpoint's directory, to load the model again from.
    module: Module,
    root: PathBuf,
    architecture: String,
    hidden: u32,
    vocabulary: u32,
    dtype: DType,
    cache: CacheShape,
    /// The recurrent state of the overwritten contexts: their runs of layers, the first
    /// context's first.
    states: Vec<StateShape>,
    /// The runs of each overwritten context, in the order the model declares them.
    runs: Vec<Vec<StateShape>>,
    /// Each context the model declares, by name, and whether steps append to it.
    declared: Vec<(String, bool)>,
}

impl PackageModel {
    /// One forward of the model over `batch`: the last hidden states and each row's token.
    ///
    /// When the package traps, its instance is loaded again ([`PackageModel::reload`]) and the
    /// forward runs once more in the new one if the trapped call launched no kernel, so that it
    /// left nothing on the stream; otherwise the step fails with the trap, and the next call
    /// runs in the new instance.
    fn forward(
        &self,
        batch: &TokenBatch,
        ids: &Tensor,
        sampling: &Tensor,
        (cache, state): (&[KvCache], Option<&RecurrentState>),
        select: &mut Select<'_>,
    ) -> nn::Result<(Tensor, Tensor)> {
        let mut loaded = lock(&self.instance);
        let first = self.attempt(&mut loaded, (batch, ids, sampling, cache, state), select);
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
        self.attempt(&mut loaded, (batch, ids, sampling, cache, state), select)
    }

    /// Loads the model's package again in a new instance after a trap ended the serving one,
    /// and opens the model there over what the earlier host read.
    fn reload(&self, loaded: &mut (Instance<TensorHost>, u64)) -> nn::Result<()> {
        let opened = loaded.0.host_mut().take_opened();
        let mut instance = Instance::new(
            &self.module,
            TensorHost::reopened(self.root.clone(), opened),
            Budget::MODEL,
        )
        .map_err(refused)?;
        let model = instance
            .call::<_, u64>(MODEL, &self.architecture, OPEN, &(1u32, WHOLE))
            .map_err(refused);
        instance.host_mut().end_lending();
        let (ended, _) = std::mem::replace(loaded, (instance, model?));
        lock(&self.retired).push(ended);
        Ok(())
    }

    /// One forward in the instance `loaded`.
    fn attempt(
        &self,
        loaded: &mut (Instance<TensorHost>, u64),
        (batch, ids, sampling, cache, state): (
            &TokenBatch,
            &Tensor,
            &Tensor,
            &[KvCache],
            Option<&RecurrentState>,
        ),
        select: &mut Select<'_>,
    ) -> nn::Result<(Tensor, Tensor)> {
        // The live state of each overwritten context, in the order the model declares them: its
        // rows' slots and its first layer's first field, from the first of its layers among the
        // state's.
        let mut first = 0;
        let lives: Vec<(Tensor, Tensor, usize)> = self
            .runs
            .iter()
            .map(|runs| {
                let layer = first;
                first += runs.iter().map(|run| run.layers as usize).sum::<usize>();
                state
                    .and_then(|state| {
                        let live = state.live.get(layer)?.first()?.clone();
                        Some((state.slots.clone(), live, layer))
                    })
                    .ok_or_else(|| refused("no live state is lent for an overwritten context"))
            })
            .collect::<nn::Result<_>>()?;

        let (instance, model) = (&mut loaded.0, loaded.1);
        let host = instance.host_mut();
        let inputs = [
            host.lend(ids.clone()),
            host.lend(batch.positions.clone()),
            host.lend(batch.query_offsets.clone()),
            host.lend(batch.logits_rows.clone()),
            host.lend(sampling.clone()),
        ];
        // Each declared context's two halves. The appended context's keys and values are
        // addressed through the batch's page tables and slot mapping, which the base's attention
        // kernel reads; an overwritten context is its rows' slots and the live state they index,
        // written in place, whose snapshots the base keeps and restores around the step.
        let mut lives = lives.into_iter().zip(&self.runs);
        let mut overwritten = Vec::new();
        let contexts: Vec<(String, u32, u32)> = self
            .declared
            .iter()
            .map(|(name, appends)| match appends {
                true => {
                    let (past, present) = (batch.seq_lens.clone(), batch.slot_mapping.clone());
                    (name.clone(), host.lend(past), host.lend(present))
                }
                false => {
                    let ((past, present, first), runs) = lives.next().unwrap_or_else(|| {
                        unreachable!("a live state is taken for every overwritten context")
                    });
                    let present = host.lend(present);
                    overwritten.push(Overwritten {
                        present,
                        first,
                        fields: runs
                            .first()
                            .map(|run| run.fields.iter().map(|field| field.name).collect())
                            .unwrap_or_default(),
                    });
                    (name.clone(), host.lend(past), present)
                }
            })
            .collect();

        // SAFETY: the batch, the cache, the state and the selection outlive the forward below,
        // after which the lending ends.
        unsafe { host.lend_step(batch, cache, (state, overwritten), select) };
        let forward: Result<Outputs, _> = instance.call(
            MODEL,
            &self.architecture,
            FORWARD,
            &(model, "forward", 0u32, inputs, contexts, NO_REQUESTS),
        );
        let host = instance.host_mut();
        let outputs = forward.map_err(refused).and_then(|outputs| {
            // The base holds every output from here on: the ones it reads, and the ones it
            // releases.
            let take = |host: &mut TensorHost, tensor: Option<&uniserve::tensor::Tensor>, what| {
                tensor
                    .ok_or_else(|| refused(format!("its forward stated no {what}")))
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
        (ids, sampling): (&Tensor, &Tensor),
        (cache, state): (&[KvCache], Option<&RecurrentState>),
        select: &mut dyn FnMut(&Tensor) -> nn::Result<Tensor>,
    ) -> Option<nn::Result<(Tensor, Tensor)>> {
        Some(self.forward(batch, ids, sampling, (cache, state), select))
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
        None
    }

    fn drafter(&self) -> Option<&dyn nn::Drafter> {
        None
    }

    fn token_history(&self) -> Option<TokenHistory> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The keys of `layers` attention layers of `kv_heads` heads of 128 BF16 elements, as a
    /// forward of one token writes them.
    fn keys(layers: usize, kv_heads: usize) -> BTreeMap<usize, (Vec<usize>, DType)> {
        (0..layers)
            .map(|layer| (layer, (vec![1, kv_heads, 128], DType::BF16)))
            .collect()
    }

    /// The bytes a position of the attention layers' keys and values takes.
    const KV: usize = 4 * 2 * 8 * 128 * 2;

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

    /// A hybrid model's declaration, the attention layers' keys and values appended and the
    /// gated delta layers' state overwritten, lays out the cache of the attention layers and a
    /// state of the layers the forward wrote, each with the fields it wrote, in one run.
    #[test]
    fn an_overwritten_context_is_laid_out_as_the_layers_its_forward_wrote() {
        let contexts = vec![
            ("kv".to_owned(), Context::append(KV)),
            ("gdn".to_owned(), Context::overwrite(3 * GATED_DELTA)),
        ];
        let (cache, runs) = layout(&keys(4, 8), &gated_delta(3), &contexts).unwrap();

        assert_eq!((cache.layers, cache.kv_heads, cache.head_dim), (4, 8, 128));
        let [runs] = &runs[..] else {
            panic!("{runs:?}");
        };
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
        let contexts = vec![
            ("kv".to_owned(), Context::append(KV)),
            ("gdn".to_owned(), Context::overwrite(3 * GATED_DELTA + 1)),
        ];
        let refusal = layout(&keys(4, 8), &gated_delta(3), &contexts)
            .err()
            .map(|error| error.to_string())
            .unwrap_or_default();
        assert!(refusal.contains("declares"), "{refusal}");

        let contexts = vec![
            ("kv".to_owned(), Context::append(KV)),
            ("gdn".to_owned(), Context::overwrite(4096)),
        ];
        let (_, runs) = layout(&keys(4, 8), &BTreeMap::new(), &contexts).unwrap();
        let [state] = &runs.concat()[..] else {
            panic!("{runs:?}");
        };
        assert_eq!(state.layers, 1);
        assert_eq!(state.layer_bytes().unwrap(), 4096);
    }

    /// An appended context whose bytes are not what the layers write, a second one, a window and
    /// a keying by content refuse the model, each naming why.
    #[test]
    fn a_declaration_the_base_lays_out_no_cache_for_refuses_the_model() {
        let refused = |contexts: Vec<(&str, Context)>| {
            let contexts: Vec<(String, Context)> = contexts
                .into_iter()
                .map(|(name, context)| (name.to_owned(), context))
                .collect();
            match layout(&keys(4, 8), &BTreeMap::new(), &contexts) {
                Ok(_) => panic!("the declaration was laid out"),
                Err(error) => error.to_string(),
            }
        };

        assert!(refused(vec![("kv", Context::append(KV + 2))]).contains("bytes a position"));
        assert!(
            refused(vec![("a", Context::append(KV)), ("b", Context::append(KV))])
                .contains("2 appended contexts")
        );
        assert!(refused(vec![("kv", Context::append(KV).window(64))]).contains("window"));
        assert!(refused(vec![("kv", Context::append(KV).content())]).contains("content"));
    }
}
