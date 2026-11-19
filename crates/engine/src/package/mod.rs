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

use host::{Keys, Overwritten, Select, ShapeHost, TensorHost};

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
    let backings = layout(
        (&host.keys, &host.draft_keys),
        &host.states,
        &host.rows,
        &contexts,
    )?;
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

    let model = model.map_err(refused)?;
    tracing::info!(
        %architecture,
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

    Ok(Arc::new(PackageModel {
        instance: Mutex::new((instance, model)),
        retired: Mutex::new(Vec::new()),
        module: module.clone(),
        root: checkpoint.root().to_path_buf(),
        architecture: architecture.to_owned(),
        hidden: table.get(1).copied().unwrap_or(0) as u32,
        vocabulary: vocabulary as u32,
        dtype,
        cache,
        draft,
        states,
        backings,
    }))
}

/// Opens the model in `instance`, over extents, and runs its forward of one token and its draft
/// of one token: the contexts it declares. A model whose forward is every function it computes
/// writes its own cache in the draft as well, and keeps no drafter's.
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
        let lent: Vec<(String, u32, u32)> = contexts
            .iter()
            .map(|(name, _)| {
                let (past, present) = host.lend_context(name);
                (name.clone(), past, present)
            })
            .collect();
        let computed: Result<Outputs, _> = instance.call(
            MODEL,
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
///
/// A window or a keying by content has no layout for a package yet, and refuses the model.
fn layout(
    (keys, draft_keys): (&Keys, &Keys),
    recorded: &BTreeMap<String, BTreeMap<usize, Vec<StateField>>>,
    rows: &BTreeMap<String, (Vec<usize>, DType)>,
    contexts: &[(String, Context)],
) -> nn::Result<Vec<(String, Backing)>> {
    let mut backings: Vec<(String, Backing)> = Vec::with_capacity(contexts.len());
    for (name, context) in contexts {
        if backings.iter().any(|(other, _)| other == name) {
            return Err(refused(format!(
                "it declares two contexts named `{name}`: the base keeps a request's contexts \
                 by name"
            )));
        }
        if context.kept().is_some() || context.keyed_by_content() {
            return Err(refused(format!(
                "its context `{name}` declares a window or a keying by content, which the base \
                 lays out for no package yet"
            )));
        }
        let bytes = context.bytes();
        let backing = if !context.appends() {
            Backing::State(overwritten(name, bytes, recorded.get(name))?)
        } else if let Some(layers) = keys.get(name) {
            Backing::Pages(pages(name, bytes, layers)?)
        } else if let Some(layers) = draft_keys.get(name) {
            Backing::DraftPages(pages(name, bytes, layers)?)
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
/// the keys `layers`, by the layer's index in it.
fn pages(
    name: &str,
    bytes: usize,
    layers: &BTreeMap<usize, (Vec<usize>, DType)>,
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
    let written = count * 2 * kv_heads * head_dim * element;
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
        index_keys: None,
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
    /// The drafter's cache, when the model computes a draft function.
    draft: Option<CacheShape>,
    /// The recurrent state of the overwritten contexts: their runs of layers, the first
    /// context's first. A verification keeps the state after each of its tokens in the trail.
    states: Vec<StateShape>,
    /// What backs each context the model declares, by name, in its order.
    backings: Vec<(String, Backing)>,
}

/// What one call of the model's function computes over: the batch, its token ids, the rows
/// whose logits it computes and its sampling parameters, the cache its attention layers read,
/// the recurrent state of a model that keeps one, and the rows a draft continues from.
type Over<'a> = (
    &'a TokenBatch,
    (&'a Tensor, &'a Tensor, &'a Tensor),
    &'a [KvCache],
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
        let mut loaded = lock(&self.instance);
        let first = self.attempt(&mut loaded, function, over, select);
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
        self.attempt(&mut loaded, function, over, select)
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

    /// One call of `function` in the instance `loaded`.
    fn attempt(
        &self,
        loaded: &mut (Instance<TensorHost>, u64),
        function: &str,
        (batch, (ids, logits, sampling), cache, state, rows): Over<'_>,
        select: &mut Select<'_>,
    ) -> nn::Result<(Tensor, Tensor)> {
        let (instance, model) = (&mut loaded.0, loaded.1);
        let host = instance.host_mut();
        let inputs = [
            host.lend(ids.clone()),
            host.lend(batch.positions.clone()),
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
        // keeps.
        let mut first = 0;
        let mut overwritten = Vec::new();
        let mut kept = None;
        let mut contexts: Vec<(String, u32, u32)> = Vec::with_capacity(self.backings.len());
        for (name, backing) in &self.backings {
            let inert = || (batch.seq_lens.clone(), batch.slot_mapping.clone());
            let (past, present) = match backing {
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
        unsafe { host.lend_step(batch, cache, (state, overwritten), select) };
        host.lend_rows(kept);
        let computed: Result<Outputs, _> = instance.call(
            MODEL,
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
        (cache, state): (&[KvCache], Option<&RecurrentState>),
        select: &mut dyn FnMut(&Tensor) -> nn::Result<Tensor>,
    ) -> Option<nn::Result<(Tensor, Tensor)>> {
        Some(self.call("forward", (batch, inputs, cache, state, None), select))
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
            std::slice::from_ref(cache),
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
        None
    }

    fn drafter(&self) -> Option<&dyn nn::Drafter> {
        self.draft.map(|_| self as &dyn nn::Drafter)
    }

    fn token_history(&self) -> Option<TokenHistory> {
        None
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
            (&keys("kv", 4, 8), &Keys::new()),
            &gated_delta(3),
            &BTreeMap::new(),
            &contexts,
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
            (&keys("kv", 4, 8), &Keys::new()),
            &gated_delta(3),
            &BTreeMap::new(),
            &contexts,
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
            (&keys("kv", 4, 8), &Keys::new()),
            &BTreeMap::new(),
            &BTreeMap::new(),
            &contexts,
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
            (&keys("kv", 4, 8), &keys("draft", 1, 8)),
            &gated_delta(3),
            &rows,
            &contexts,
        )
        .unwrap();

        let kinds: Vec<&Backing> = backings.iter().map(|(_, backing)| backing).collect();
        assert!(matches!(kinds[0], Backing::Pages(cache) if cache.layers == 4));
        assert!(matches!(kinds[1], Backing::State(_)));
        assert_eq!(kinds[2], &Backing::Rows);
        assert!(matches!(kinds[3], Backing::DraftPages(cache) if cache.layers == 1));
    }

    /// An appended context whose bytes are not what the layers write, a second one the forward
    /// writes, one nothing writes, a window and a keying by content refuse the model, each
    /// naming why.
    #[test]
    fn a_declaration_the_base_lays_out_no_cache_for_refuses_the_model() {
        let refused = |contexts: Vec<(&str, Context)>, written: Keys| match layout(
            (&written, &Keys::new()),
            &BTreeMap::new(),
            &BTreeMap::new(),
            &named(contexts),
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
                vec![("kv", Context::append(KV).content())],
                keys("kv", 4, 8)
            )
            .contains("content")
        );
    }
}
