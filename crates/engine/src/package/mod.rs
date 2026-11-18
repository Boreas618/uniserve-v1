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

mod host;

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use nn::family::{CacheShape, ExpertShape, StateShape, TextModel, TokenHistory};
use nn::{CausalLm, ExpertExchange, KvCache, RecurrentState, TokenBatch, WeightLoader};
use registry::{Budget, Instance, Module};
use service::lock;
use tensor::{DType, Tensor};
use uniserve::context::Context;
use uniserve::mesh::{DeviceMesh, Split};
use uniserve::model::Outputs;

use host::{Select, ShapeHost, TensorHost};

/// The interface a model is registered under.
const MODEL: &str = "Model";

/// The methods of the interface `Model` in their declaration order (`uniserve::register`).
const OPEN: u32 = 0;
const STATE: u32 = 1;
const FORWARD: u32 = 3;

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

/// The deployment's module built from the root crate in `directory`, compiled once per process.
///
/// The base builds the crate itself (`specs/design.md` §3.1): cargo builds its binary for
/// wasm32 into the base's cache, which keeps every crate's build and so rebuilds only what
/// changed.
///
/// # Errors
///
/// A crate that does not build, or a module that does not compile.
pub(crate) fn module(directory: &Path) -> nn::Result<Module> {
    static MODULES: OnceLock<Mutex<HashMap<PathBuf, Module>>> = OnceLock::new();

    let mut modules = lock(MODULES.get_or_init(Mutex::default));
    if let Some(module) = modules.get(directory) {
        return Ok(module.clone());
    }
    let file = build(directory)?;
    let bytes = std::fs::read(&file).map_err(|source| nn::Error::Io { path: file, source })?;
    let module = Module::new(&bytes).map_err(refused)?;
    modules.insert(directory.to_path_buf(), module.clone());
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

/// The architecture the checkpoint states: the first of `architectures` in its `config.json`.
///
/// # Errors
///
/// A configuration that cannot be read or states none.
pub(crate) fn architecture(checkpoint: &nn::Checkpoint) -> nn::Result<String> {
    let path = checkpoint.root().join("config.json");
    let text = std::fs::read(&path).map_err(|source| nn::Error::Io {
        path: path.clone(),
        source,
    })?;
    let config: serde_json::Value =
        serde_json::from_slice(&text).map_err(|error| nn::Error::Checkpoint {
            path: path.clone(),
            problem: error.to_string(),
        })?;

    config["architectures"][0]
        .as_str()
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
    let opened = nn::Checkpoint::open(checkpoint.root())?;
    let instance = Instance::new(module, ShapeHost::new(opened), Budget::MODEL).map_err(refused)?;
    Ok(instance.table().resolve(MODEL, architecture).is_some())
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
    let cache = cache(&host.keys, &contexts)?;

    let mut instance = Instance::new(
        module,
        TensorHost::new(checkpoint.root().to_path_buf()),
        Budget::MODEL,
    )
    .map_err(refused)?;

    // SAFETY: the loader outlives the `open` below, after which the lending ends.
    unsafe { instance.host_mut().lend_loader(loader) };
    let model = instance.call::<_, u64>(MODEL, architecture, OPEN, &(1u32, WHOLE));
    instance.host_mut().end_lending();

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
            (
                name.clone(),
                host.lend(&[0], DType::U8),
                host.lend(&[0], DType::U8),
            )
        })
        .collect();
    let forward: Result<Outputs, _> = instance.call(
        MODEL,
        architecture,
        FORWARD,
        &(model, "forward", 0u32, inputs, lent),
    );
    instance.host_mut().end_call();
    forward.map_err(refused)?;

    Ok(contexts)
}

/// The cache the keys `keys` a forward wrote state, checked against the contexts the model
/// declared: one appended context of every attention layer's keys and values.
fn cache(
    keys: &BTreeMap<usize, (Vec<usize>, DType)>,
    contexts: &[(String, Context)],
) -> nn::Result<CacheShape> {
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
    match contexts {
        [(_, context)] if context.appends() && context.bytes() == written => {}
        _ => {
            return Err(refused(format!(
                "it declares {} contexts and its layers write {written} bytes a token: the base \
                 lays out one appended context of every layer's keys and values",
                contexts.len()
            )));
        }
    }

    Ok(CacheShape {
        layers: layers as u32,
        kv_heads: kv_heads as u32,
        head_dim: head_dim as u32,
        index_keys: None,
    })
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
        cache: &[KvCache],
        select: &mut Select<'_>,
    ) -> nn::Result<(Tensor, Tensor)> {
        let mut loaded = lock(&self.instance);
        let first = self.attempt(&mut loaded, (batch, ids, sampling, cache), select);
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
        self.attempt(&mut loaded, (batch, ids, sampling, cache), select)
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
        (batch, ids, sampling, cache): (&TokenBatch, &Tensor, &Tensor, &[KvCache]),
        select: &mut Select<'_>,
    ) -> nn::Result<(Tensor, Tensor)> {
        let (instance, model) = (&mut loaded.0, loaded.1);
        let host = instance.host_mut();
        let inputs = [
            host.lend(ids.clone()),
            host.lend(batch.positions.clone()),
            host.lend(batch.query_offsets.clone()),
            host.lend(batch.logits_rows.clone()),
            host.lend(sampling.clone()),
        ];
        // The keys and values the step reads and writes are addressed through the batch's
        // page tables and slot mapping, which the base's attention kernel reads.
        let contexts = vec![(
            "kv".to_owned(),
            host.lend(batch.seq_lens.clone()),
            host.lend(batch.slot_mapping.clone()),
        )];

        // SAFETY: the batch, the cache and the selection outlive the forward below, after which
        // the lending ends.
        unsafe { host.lend_step(batch, cache, select) };
        let forward: Result<Outputs, _> = instance.call(
            MODEL,
            &self.architecture,
            FORWARD,
            &(model, "forward", 0u32, inputs, contexts),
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
        ids: &Tensor,
        sampling: &Tensor,
        cache: &[KvCache],
        select: &mut dyn FnMut(&Tensor) -> nn::Result<Tensor>,
    ) -> Option<nn::Result<(Tensor, Tensor)>> {
        Some(self.forward(batch, ids, sampling, cache, select))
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
        Vec::new()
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
