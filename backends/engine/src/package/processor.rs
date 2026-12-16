//! Model package request processors (`hlse::processor`), pooled per generation (`Modules`)
//! so concurrent requests run without serialization and in-flight sessions keep their arrival
//! generation.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use hlse::interface::Interface;
use hlse::objects::{Checkpoint, Media};
use hlse::processor::{
    ChatOptions, Completion, Decoded, MessageFormats, Messages, Muxing, ProcessorLimits, Prompt,
    RenderError, Video, methods as processor_methods,
};
use hlse::request::Media as Record;
use registry::{
    Access, Budget, Extent, Handle, Handles, HostObject, Lifetime, Module, ObjectEntry,
};
use registry::{Registry, decode_borrowed, reply};
use serde::{Deserialize, Serialize};
use service::lock;

use super::host::Files;
use super::media::HostMedia;

/// The modules of a generation, as a request's session names the processor it was rendered by:
/// the directory and digest of the built-in packages and of the deployment's package
/// (`proto::config::Package::module`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(crate) struct Modules {
    builtins: (String, String),
    package: Option<(String, String)>,
}

/// The modules a predecessor engine serves, classified by whether its SDK ABI identity matches
/// this engine's (`hlse::abi::IDENTITY`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PredecessorModules {
    /// Same SDK ABI identity: pre-open during start so migrated continuation sessions hit a warm
    /// processor pool without loading on the response path.
    Compatible(Modules),
    /// Different or unknown SDK ABI identity: skip pre-opening and switch migrated continuation
    /// sessions directly to this engine's own already-loaded processor.
    Incompatible(Modules),
}

impl Modules {
    /// The modules `builtins` and `package` build.
    pub(crate) fn of(
        builtins: &proto::config::Package,
        package: Option<&proto::config::Package>,
    ) -> Self {
        let named = |package: &proto::config::Package| {
            let (directory, digest) = package.module();
            (directory.to_owned(), digest.to_owned())
        };
        Self {
            builtins: named(builtins),
            package: package.map(named),
        }
    }

    /// Classifies the modules `predecessor` serves ([`proto::request::wire::Predecessor::builtins`])
    /// against this engine's SDK ABI identity (`hlse::abi::IDENTITY`): `None` when it names no
    /// built-in packages, `Compatible` when `predecessor.abi_identity == hlse::abi::IDENTITY`, and
    /// `Incompatible` when the predecessor runs a different or unstated SDK ABI.
    pub(crate) fn classify_predecessor(
        predecessor: &proto::request::wire::Predecessor,
    ) -> Option<PredecessorModules> {
        if predecessor.builtins.is_empty() {
            return None;
        }
        let modules = Self {
            builtins: (
                predecessor.builtins.clone(),
                predecessor.builtins_digest.clone(),
            ),
            package: predecessor
                .package
                .clone()
                .map(|directory| (directory, predecessor.package_digest.clone())),
        };
        if predecessor.abi_identity == hlse::abi::IDENTITY {
            Some(PredecessorModules::Compatible(modules))
        } else {
            Some(PredecessorModules::Incompatible(modules))
        }
    }

    /// The compatible modules `predecessor` serves ([`Self::classify_predecessor`]): `Some` only
    /// when `predecessor` names built-in packages whose SDK ABI identity matches this engine's,
    /// so start pre-opens them without triggering cross-build compilation or ABI refusal.
    #[cfg(test)]
    pub(crate) fn served_by(predecessor: &proto::request::wire::Predecessor) -> Option<Self> {
        match Self::classify_predecessor(predecessor) {
            Some(PredecessorModules::Compatible(modules)) => Some(modules),
            Some(PredecessorModules::Incompatible(_)) | None => None,
        }
    }

    /// The modules, as the module cache holds them by their directory and digest.
    fn load(&self) -> weights::Result<(Module, Option<Module>)> {
        let package = |(directory, digest): &(String, String)| proto::config::Package {
            directory: directory.clone(),
            digest: digest.clone(),
            kernels: proto::config::Kernels::new(),
        };
        let builtins = super::module(&package(&self.builtins))?;
        let deployment = self
            .package
            .as_ref()
            .map(|named| super::module(&package(named)))
            .transpose()?;
        Ok((builtins, deployment))
    }
}

/// Generation pool table retaining at most the active generation (plus one draining predecessor
/// during an initial hot-restart transition) strongly, and previously active or on-demand
/// generations weakly so superseded `wasmtime::Module`s and pool metadata reclaim as soon as their
/// last in-flight request completes.
#[derive(Default)]
struct PoolRegistry {
    active: Option<(Modules, Arc<Pool>)>,
    predecessor: Option<(Modules, Arc<Pool>)>,
    retired: HashMap<Modules, Weak<Pool>>,
}

type ReapBundle = (Option<Arc<Pool>>, Option<Arc<Pool>>, Vec<Vec<Instance>>);

impl PoolRegistry {
    fn prune_dead(&mut self) {
        self.retired.retain(|_, weak| weak.strong_count() > 0);
    }

    fn lookup(&mut self, modules: &Modules) -> Option<Arc<Pool>> {
        if let Some((active_modules, active_pool)) = &self.active
            && active_modules == modules
        {
            return Some(Arc::clone(active_pool));
        }
        if let Some((pred_modules, pred_pool)) = &self.predecessor
            && pred_modules == modules
        {
            return Some(Arc::clone(pred_pool));
        }
        self.prune_dead();
        self.retired.get(modules).and_then(Weak::upgrade)
    }

    /// Replaces the active generation with `(modules, pool)` and returns all superseded strong
    /// handles and drained idle instances for off-path reaping.
    fn adopt_pool(&mut self, modules: &Modules, pool: Arc<Pool>) -> ReapBundle {
        self.prune_dead();
        let previous = self.active.replace((modules.clone(), pool));
        self.retired.remove(modules);
        let mut drained_idle: Vec<Vec<Instance>> = Vec::new();
        for weak in self.retired.values() {
            if let Some(older) = weak.upgrade() {
                drained_idle.push(std::mem::take(&mut *lock(&older.idle)));
            }
        }
        let retired_predecessor = if previous.is_some()
            || self
                .predecessor
                .as_ref()
                .is_some_and(|(pred_modules, _)| pred_modules == modules)
        {
            self.predecessor.take().map(|(pred_modules, pred_pool)| {
                drained_idle.push(std::mem::take(&mut *lock(&pred_pool.idle)));
                if pred_modules != *modules && Arc::strong_count(&pred_pool) > 1 {
                    self.retired
                        .insert(pred_modules, Arc::downgrade(&pred_pool));
                }
                pred_pool
            })
        } else {
            None
        };
        let retired_active = previous.map(|(old_modules, old_pool)| {
            drained_idle.push(std::mem::take(&mut *lock(&old_pool.idle)));
            if old_modules != *modules && Arc::strong_count(&old_pool) > 1 {
                self.retired.insert(old_modules, Arc::downgrade(&old_pool));
            }
            old_pool
        });
        (retired_active, retired_predecessor, drained_idle)
    }
}

/// The processors of one checkpoint, by the generation whose modules register them.
pub(crate) struct Processors {
    /// The checkpoint's files as the deployment's model reads them ([`Files::of`]): its own
    /// directory, each component's directory wherever its source put it (the base release's for
    /// a component an export omits), and the directory of the adapter fused into it, whose
    /// contract of the student it is reads before the checkpoint's own files.
    files: Files,
    /// The architecture the checkpoint declares, `None` for one that declares none.
    architecture: Option<String>,
    /// The checkpoint's vocabulary lent to every instance, read once as the processors open:
    /// `Some` for a video deployment, whose processor tokenizes prompts of its own
    /// (`Processor::process`) and holds a tokenizer; `None` for a chat deployment, whose handler
    /// tokenizes the text its processor renders, so that opening an instance reads no tokenizer.
    vocabulary: Option<Vocabulary>,
    /// How the deployment renders and parses chat requests, which every processor's checkpoint
    /// states (`chat_config`, as the engine configuration carries it).
    chat: Arc<ChatOptions>,
    store: Arc<crate::stats::Store>,
    egress: Arc<dyn registry::Egress>,
    /// Active generation pool (strong) and in-flight retired pools (weak).
    pools: Mutex<PoolRegistry>,
}

impl Processors {
    /// The processors of `checkpoint`, opened as their generations' requests arrive.
    /// `checkpoint` is the one the deployment's model reads (`ranks::read_checkpoint`: the
    /// base release an export continues, the drafter and the fused weight adapter composed into
    /// it), and every processor reads its files as the model reads them ([`Files::of`]), so a
    /// processor reads the contract of the student an adapter is from the adapter's directory,
    /// as the model on the ranks does. `base` is the snapshot of the base release the checkpoint
    /// continues, whose tokenizer an export omits; `None` for a checkpoint that holds every
    /// component.
    ///
    /// Each instance is lent the engine's media backend ([`HostMedia`]) as the base's `Media`
    /// object, as a charged service, so the time its calls take counts against the deadline of
    /// the call into the processor. A deployment that serves `video` also lends each instance
    /// the checkpoint's vocabulary ([`Vocabulary`]), which is read here, once. Every processor's
    /// checkpoint states the deployment's `chat` options.
    pub(crate) fn new(
        checkpoint: &weights::Checkpoint,
        base: Option<&Path>,
        video: bool,
        chat: &ChatOptions,
    ) -> Self {
        Self::with_store(
            checkpoint,
            base,
            video,
            chat,
            Arc::new(crate::stats::Store::new()),
            Arc::new(registry::Unreachable),
        )
    }

    /// Like [`Self::new`], wiring each instantiated processor registry to the slot-owned `store`
    /// and `egress`.
    pub(crate) fn with_store(
        checkpoint: &weights::Checkpoint,
        base: Option<&Path>,
        video: bool,
        chat: &ChatOptions,
        store: Arc<crate::stats::Store>,
        egress: Arc<dyn registry::Egress>,
    ) -> Self {
        let root = checkpoint.root();
        Self {
            files: Files::of(checkpoint),
            architecture: super::architecture(root).ok(),
            vocabulary: video.then(|| Vocabulary::of(root, base)).flatten(),
            chat: Arc::new(chat.clone()),
            store,
            egress,
            pools: Mutex::new(PoolRegistry::default()),
        }
    }

    /// `messages` rendered by the processor `modules` register: the prompt, or why the
    /// processor refuses the conversation.
    pub(crate) fn render(
        &self,
        modules: &Modules,
        messages: &Messages,
    ) -> Result<Result<Prompt, RenderError>, String> {
        self.pool(modules)?
            .call(processor_methods::RENDER, messages)
    }

    /// `completion` parsed by the processor `modules` register: the message it states, as
    /// JSON. When `modules` cannot be loaded in this engine (for instance, an in-flight session
    /// migrated across an epoch switch whose SDK ABI changed) and `fallback` names another
    /// generation, parses with `fallback` instead.
    pub(crate) fn parse(
        &self,
        modules: &Modules,
        fallback: Option<&Modules>,
        completion: &Completion,
    ) -> Result<Vec<u8>, String> {
        let pool = match self.pool(modules) {
            Ok(pool) => pool,
            Err(error) => match fallback.filter(|other| *other != modules) {
                Some(fallback) => self.pool(fallback).map_err(|_| error)?,
                None => return Err(error),
            },
        };
        pool.call(processor_methods::PARSE, completion)
    }

    /// The media request `video` lowered by the processor `modules` register under what the
    /// deployment `served` serves (`Processor::process`): its record, or why the processor
    /// refuses it.
    pub(crate) fn process(
        &self,
        modules: &Modules,
        video: &Video,
        served: &ProcessorLimits,
    ) -> Result<Result<Record, RenderError>, String> {
        self.pool(modules)?
            .call(processor_methods::PROCESS, &(video, served))
    }

    /// How the processor `modules` register writes `decoded`, a media request's frames and
    /// soundtrack once its last call ran, into its container (`Processor::mux`).
    pub(crate) fn mux(&self, modules: &Modules, decoded: &Decoded) -> Result<Muxing, String> {
        self.pool(modules)?.call(processor_methods::MUX, decoded)
    }

    /// What the model generates for the deployment `served`, as the processor `modules` register
    /// states it (`Processor::capabilities`): JSON; `None` for a model that generates no media,
    /// or a checkpoint no processor is registered for.
    pub(crate) fn capabilities(
        &self,
        modules: &Modules,
        served: &ProcessorLimits,
    ) -> Option<Vec<u8>> {
        self.pool(modules)
            .ok()?
            .call::<_, Vec<u8>>(processor_methods::CAPABILITIES, served)
            .ok()
    }

    /// The identifiers of the special tokens the processor `modules` register parses as
    /// delimiters (`Processor::delimiters`), each declared text named by `resolve`: the
    /// identifiers the checkpoint's tokenizer drops for it when a request skips special tokens,
    /// none for a text that is no special token. Sorted, without repeats.
    ///
    /// The processor is asked once per generation: its pool keeps what `resolve` named, since
    /// every caller resolves through the one tokenizer of the checkpoint these processors serve
    /// (`process::chat::ChatEngine`). A module built before the method answers that it declares
    /// no such method, an application error, which declares none.
    ///
    /// # Errors
    ///
    /// A processor that does not open, or an instance that faults.
    pub(crate) fn delimiters(
        &self,
        modules: &Modules,
        resolve: impl Fn(&str) -> Vec<u32>,
    ) -> Result<Arc<[u32]>, String> {
        let pool = self.pool(modules)?;
        if let Some(kept) = pool.delimiters.get() {
            return Ok(Arc::clone(kept));
        }

        let declared: Vec<String> = pool
            .outcome(processor_methods::DELIMITERS, &())?
            .map_err(|error| error.to_string())?;
        let mut kept: Vec<u32> = declared.iter().flat_map(|text| resolve(text)).collect();
        kept.sort_unstable();
        kept.dedup();

        // Two first callers resolve the same identifiers; the first one set is kept.
        Ok(Arc::clone(pool.delimiters.get_or_init(|| kept.into())))
    }

    /// Reasoning delimiters and tool-call format declared by the processor `modules` register
    /// (`Processor::formats`), cached once per generation. Older modules that do not declare the
    /// method answer with an application error (`registry::Error::Call`), which maps to `None`.
    pub(crate) fn formats(&self, modules: &Modules) -> Result<Option<MessageFormats>, String> {
        let pool = self.pool(modules)?;
        if let Some(cached) = pool.formats.get() {
            return Ok(cached.clone());
        }

        let declared: Option<MessageFormats> =
            match pool.outcome(processor_methods::FORMATS, &())? {
                Ok(formats) => formats,
                Err(registry::Error::Call(_)) => None,
                Err(fault) => return Err(fault.to_string()),
            };

        Ok(pool.formats.get_or_init(|| declared).clone())
    }

    /// The records of the largest requests the deployment `served` admits, as the processor
    /// `modules` register states them (`Processor::dummy_requests`): what a media model's profile
    /// run computes over.
    ///
    /// # Errors
    ///
    /// A checkpoint no processor is registered for, or the processor's refusal.
    pub(crate) fn dummy_requests(
        &self,
        modules: &Modules,
        served: &ProcessorLimits,
    ) -> Result<Vec<hlse::request::Media>, String> {
        self.pool(modules)?
            .call(processor_methods::DUMMY_REQUESTS, served)
    }

    /// Validates that any processor registered for this checkpoint's architecture opens cleanly
    /// in `(builtins, package)`.
    pub(crate) fn check(&self, builtins: &Module, package: Option<&Module>) -> Result<(), String> {
        let Some(pool) = self.pooled(builtins.clone(), package.cloned()) else {
            return Ok(());
        };
        let mut registry = pool.build_registry()?;
        if !registry.resolves(processor_methods::NAME, &pool.architecture) {
            return Ok(());
        }
        let checkpoint = lend_checkpoint(&mut registry, &pool.architecture)?;
        let _: u64 = registry
            .call(
                processor_methods::NAME,
                &pool.architecture,
                processor_methods::OPEN,
                &checkpoint,
            )
            .map_err(|error| format!("opening the processor of {}: {error}", pool.architecture))?;
        registry.end_call();
        Ok(())
    }

    /// Opens the processor `modules` register ahead of the first request that names it: its
    /// modules loaded into its pool (from the host's sealed module cache, compiled where this
    /// build's code of them is not cached) and one instance opened and kept idle, so that
    /// request's call opens nothing.
    ///
    /// # Errors
    ///
    /// A module that does not load, or a processor that does not open.
    pub(crate) fn open(&self, modules: &Modules) -> Result<(), String> {
        let pool = self.pool(modules)?;
        let instance = pool.open()?;
        pool.return_idle(instance);
        let displaced = {
            let mut pools = lock(&self.pools);
            let is_active = pools
                .active
                .as_ref()
                .is_some_and(|(active_modules, _)| active_modules == modules);
            if !is_active {
                pools.retired.remove(modules);
                pools
                    .predecessor
                    .replace((modules.clone(), Arc::clone(&pool)))
            } else {
                None
            }
        };
        if let Some((_, old_pred)) = displaced {
            let drained = std::mem::take(&mut *lock(&old_pred.idle));
            crate::reaper::reap((old_pred, drained));
        }
        Ok(())
    }

    /// Opens the pool of the generation `modules` names over `loaded`, its built-in packages'
    /// module and its deployment's, which the caller holds already.
    ///
    /// Replaces the active generation strongly; any superseded generation drops its idle WASM
    /// instances immediately and transitions to a [`Weak`] entry that reclaims its compiled
    /// [`Module`] handles as soon as the last in-flight request using it completes.
    pub(crate) fn adopt(&self, modules: &Modules, (builtins, package): (Module, Option<Module>)) {
        let pool = self.pooled(builtins, package);
        let Some(pool) = pool else {
            return;
        };
        let replaced = lock(&self.pools).adopt_pool(modules, pool);
        crate::reaper::reap(replaced);
    }

    /// The pool of `modules`, opened outside the pool-table lock when none is cached.
    fn pool(&self, modules: &Modules) -> Result<Arc<Pool>, String> {
        if let Some(existing) = lock(&self.pools).lookup(modules) {
            return Ok(existing);
        }

        // Load and compile WASM modules without holding `self.pools` so concurrent HTTP requests
        // targeting already-open generations never block on disk I/O or compilation.
        let (builtins, package) = modules.load().map_err(|error| error.to_string())?;
        let candidate = self
            .pooled(builtins, package)
            .ok_or_else(|| "the checkpoint declares no architecture".to_owned())?;

        let (pool, evicted) = {
            let mut pools = lock(&self.pools);
            if let Some(existing) = pools.lookup(modules) {
                (existing, Some(candidate))
            } else if pools.active.is_none() {
                pools.active = Some((modules.clone(), Arc::clone(&candidate)));
                (candidate, None)
            } else {
                pools
                    .retired
                    .insert(modules.clone(), Arc::downgrade(&candidate));
                (candidate, None)
            }
        };
        if let Some(evicted) = evicted {
            crate::reaper::reap(evicted);
        }
        Ok(pool)
    }

    fn pooled(&self, builtins: Module, package: Option<Module>) -> Option<Arc<Pool>> {
        Some(Arc::new(Pool {
            builtins,
            package,
            architecture: self.architecture.clone()?,
            files: self.files.clone(),
            vocabulary: self.vocabulary.clone(),
            chat: Arc::clone(&self.chat),
            store: Arc::clone(&self.store),
            egress: Arc::clone(&self.egress),
            idle: Mutex::new(Vec::new()),
            delimiters: OnceLock::new(),
            formats: OnceLock::new(),
        }))
    }
}

/// The instances of one generation's chat processor.
struct Pool {
    builtins: Module,
    package: Option<Module>,
    architecture: String,
    /// The checkpoint's files as the deployment's model reads them ([`Processors::new`]).
    files: Files,
    /// The vocabulary each instance is lent, shared by all of them ([`Processors::new`]).
    vocabulary: Option<Vocabulary>,
    /// The deployment's chat options each instance's checkpoint states ([`Processors::new`]).
    chat: Arc<ChatOptions>,
    store: Arc<crate::stats::Store>,
    egress: Arc<dyn registry::Egress>,
    idle: Mutex<Vec<Instance>>,
    /// The identifiers of the processor's delimiter tokens, once a caller resolved them
    /// ([`Processors::delimiters`]).
    delimiters: OnceLock<Arc<[u32]>>,
    /// Reasoning and tool-call format metadata declared by `Processor::formats`, cached once.
    formats: OnceLock<Option<MessageFormats>>,
}

struct Instance {
    registry: Registry,
    processor: u64,
}

impl Pool {
    fn call<A: Serialize, R: serde::de::DeserializeOwned>(
        &self,
        method: u32,
        arguments: &A,
    ) -> Result<R, String> {
        self.outcome(method, arguments)?
            .map_err(|error| error.to_string())
    }

    /// [`Self::call`] with the call's own outcome, whose error tells a failure the processor
    /// returned ([`registry::Error::Call`]) from a fault.
    ///
    /// # Errors
    ///
    /// An instance that does not open.
    fn outcome<A: Serialize, R: serde::de::DeserializeOwned>(
        &self,
        method: u32,
        arguments: &A,
    ) -> Result<registry::Result<R>, String> {
        let taken = lock(&self.idle).pop();
        let mut instance = match taken {
            Some(instance) => instance,
            None => self.open()?,
        };

        let called = instance.registry.call(
            processor_methods::NAME,
            &self.architecture,
            method,
            &(instance.processor, arguments),
        );
        instance.registry.end_call();
        // A failure the processor returned leaves the instance as it was; a fault ends it.
        if matches!(called, Ok(_) | Err(registry::Error::Call(_))) {
            self.return_idle(instance);
        }
        Ok(called)
    }

    /// Returns a healthy `Instance` to the idle pool up to the bounded cap, reaping excess
    /// instances off the request path so transient concurrency spikes do not retain unbounded
    /// Wasm linear memories.
    fn return_idle(&self, instance: Instance) {
        let cap = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        let overflow = {
            let mut idle = lock(&self.idle);
            if idle.len() < cap {
                idle.push(instance);
                None
            } else {
                Some(instance)
            }
        };
        if let Some(overflow) = overflow {
            crate::reaper::reap(overflow);
        }
    }

    /// Instantiates a fresh [`Registry`] populated with this checkpoint's file, chat, vocabulary,
    /// and media host services.
    fn build_registry(&self) -> Result<Registry, String> {
        let mut objects = self.store.objects(Arc::clone(&self.egress));
        // A processor that tokenizes prompts of its own (`Processor::process`) reads the
        // checkpoint's tokenizer, or its base's, parsed once for every instance and exposed on
        // the `Checkpoint` startup service alongside the per-call lent handle.
        let files = FileBackend {
            files: self.files.clone(),
            chat: Arc::clone(&self.chat),
            vocabulary: self.vocabulary.clone(),
        };
        if self.vocabulary.is_some() {
            objects.register_backend_service(files, Access::Read);
        } else {
            objects.register_backend(files);
        }
        objects.register_charged_service::<dyn Media>(Box::new(HostMedia), Access::Read);
        Registry::with_builtins(
            &self.builtins,
            self.package.as_ref(),
            objects,
            Budget::MODEL,
        )
        .map_err(|error| error.to_string())
    }

    fn open(&self) -> Result<Instance, String> {
        let mut registry = self.build_registry()?;
        if !registry.resolves(processor_methods::NAME, &self.architecture) {
            return Err(format!(
                "no processor is registered for {}",
                self.architecture
            ));
        }

        let checkpoint = lend_checkpoint(&mut registry, &self.architecture)?;
        let processor: u64 = registry
            .call(
                processor_methods::NAME,
                &self.architecture,
                processor_methods::OPEN,
                &checkpoint,
            )
            .map_err(|error| format!("opening the processor of {}: {error}", self.architecture))?;
        registry.end_call();
        Ok(Instance {
            registry,
            processor,
        })
    }
}

/// The checkpoint tokenizer's vocabulary a processor reads (`hlse::base::vocabulary_encode`):
/// the `tokenizer.json` of the checkpoint, or of its pipeline's `tokenizer` component, or of the
/// base release's where the checkpoint is an export that omits it. The parsed tokenizer (a
/// tokenizer of a large vocabulary is a file of megabytes, read in a fraction of a second) is
/// shared by every instance that is lent it.
#[derive(Clone)]
struct Vocabulary(Arc<tokenizers::Tokenizer>);

impl Vocabulary {
    /// The vocabulary of the checkpoint at `checkpoint`, over the base release `base` it
    /// continues; `None` when neither holds a readable tokenizer.
    fn of(checkpoint: &Path, base: Option<&Path>) -> Option<Self> {
        std::iter::once(checkpoint)
            .chain(base)
            .flat_map(|root| {
                ["tokenizer.json", "tokenizer/tokenizer.json"].map(|name| root.join(name))
            })
            .find(|path| path.is_file())
            .and_then(|path| tokenizers::Tokenizer::from_file(path).ok())
            .map(|tokenizer| Self(Arc::new(tokenizer)))
    }
}

impl Vocabulary {
    fn token_id(&self, token: &str) -> Option<u32> {
        self.0.token_to_id(token)
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        self.0
            .encode(text, false)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(|error| format!("tokenizing a prompt: {error}"))
    }
}

/// Lends the instance of the processor registered for `architecture` the checkpoint for the call
/// that opens it (`Processor::open`); it ends with that call's lending (`Registry::end_call`).
fn lend_checkpoint(registry: &mut Registry, architecture: &str) -> Result<Handle, String> {
    registry
        .objects_for(processor_methods::NAME, architecture)
        .lend_payload(
            <dyn Checkpoint as Interface>::NAME,
            (),
            Extent::whole(),
            Access::Read,
            Lifetime::Call,
        )
        .map_err(|fault| format!("lending the processor of {architecture} its checkpoint: {fault}"))
}

/// The checkpoint a processor is opened over: its files, the deployment's chat options, and
/// (when serving media) its tokenizer vocabulary, with no tensor weights.
struct FileBackend {
    files: Files,
    chat: Arc<ChatOptions>,
    vocabulary: Option<Vocabulary>,
}

impl HostObject for FileBackend {
    fn interface(&self) -> &'static str {
        <dyn Checkpoint as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        <dyn Checkpoint as Interface>::ACCESS
            .get(method as usize)
            .copied()
            .unwrap_or(Access::Read)
    }

    fn call(
        &mut self,
        _handles: &mut Handles<ObjectEntry>,
        _handle: Handle,
        method: u32,
        input: &[u8],
    ) -> hlse::Result<Vec<u8>> {
        match method {
            <dyn Checkpoint>::FILE => {
                let (name,): (&str,) = decode_borrowed(input)?;
                reply(self.files.read(name))
            }
            <dyn Checkpoint>::CHAT => reply::<ChatOptions>(Ok(self.chat.as_ref().clone())),
            <dyn Checkpoint>::TOKEN_ID => {
                let (token,): (&str,) = decode_borrowed(input)?;
                reply::<Option<u32>>(Ok(self
                    .vocabulary
                    .as_ref()
                    .and_then(|vocab| vocab.token_id(token))))
            }
            <dyn Checkpoint>::ENCODE => {
                let (text,): (&str,) = decode_borrowed(input)?;
                match &self.vocabulary {
                    Some(vocab) => reply(vocab.encode(text)),
                    None => {
                        reply::<Vec<u32>>(Err("this checkpoint serves no vocabulary".to_owned()))
                    }
                }
            }
            other => Err(hlse::Error::new(format!(
                "a processor's checkpoint lends its files, chat options, and vocabulary alone, not method {other} of {}",
                self.interface()
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn package(directory: &str, digest: &str) -> proto::config::Package {
        proto::config::Package {
            directory: directory.to_owned(),
            digest: digest.to_owned(),
            kernels: proto::config::Kernels::new(),
        }
    }

    /// The modules a launch's predecessor names are classified as compatible only when its SDK ABI
    /// identity matches this engine's (`hlse::abi::IDENTITY`), and incompatible when the ABI
    /// identity differs or is absent (preventing cross-build precompilation); a predecessor that
    /// names no built-in packages names none.
    #[test]
    fn a_predecessor_names_the_modules_its_sessions_name() {
        let builtins = package("/srv/hlse/packages/builtins", "b");
        let deployment = package("/srv/deployments/model", "m");
        let mut predecessor = proto::request::wire::Predecessor {
            epoch: 3,
            builtins: builtins.directory.clone(),
            builtins_digest: builtins.digest.clone(),
            package: Some(deployment.directory.clone()),
            package_digest: deployment.digest.clone(),
            abi_identity: hlse::abi::IDENTITY.to_owned(),
            ..Default::default()
        };
        assert_eq!(
            Modules::classify_predecessor(&predecessor),
            Some(PredecessorModules::Compatible(Modules::of(
                &builtins,
                Some(&deployment)
            )))
        );
        assert_eq!(
            Modules::served_by(&predecessor),
            Some(Modules::of(&builtins, Some(&deployment)))
        );

        predecessor.package = None;
        predecessor.package_digest.clear();
        assert_eq!(
            Modules::served_by(&predecessor),
            Some(Modules::of(&builtins, None))
        );

        // Different or missing SDK ABI identity is classified as incompatible and not pre-opened.
        predecessor.abi_identity = format!("{}-other", hlse::abi::IDENTITY);
        assert_eq!(
            Modules::classify_predecessor(&predecessor),
            Some(PredecessorModules::Incompatible(Modules::of(
                &builtins, None
            )))
        );
        assert_eq!(Modules::served_by(&predecessor), None);

        predecessor.abi_identity.clear();
        assert_eq!(
            Modules::classify_predecessor(&predecessor),
            Some(PredecessorModules::Incompatible(Modules::of(
                &builtins, None
            )))
        );
        assert_eq!(Modules::served_by(&predecessor), None);

        predecessor.builtins.clear();
        predecessor.builtins_digest.clear();
        assert_eq!(Modules::classify_predecessor(&predecessor), None);
        assert_eq!(Modules::served_by(&predecessor), None);
    }

    #[test]
    fn pool_registry_reclaims_superseded_generations_once_in_flight_calls_finish() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), r#"{"architectures":["M"]}"#).unwrap();
        let builtins = registry::tree_builtins().expect("build builtins");
        let processors = Processors::new(
            &weights::Checkpoint::config_only(dir.path()),
            None,
            false,
            &ChatOptions::default(),
        );

        let modules_for = |generation: usize| {
            Modules::of(
                &package("/srv/hlse/packages/builtins", &format!("b-{generation}")),
                None,
            )
        };
        let make_pool = || processors.pooled(builtins.clone(), None).unwrap();

        let mut reg = PoolRegistry::default();
        let g1 = modules_for(1);
        let p1 = make_pool();
        let p1_weak = Arc::downgrade(&p1);
        drop(reg.adopt_pool(&g1, p1));

        // Hold one in-flight handle to generation 1 while adopting generation 2.
        let in_flight_g1 = reg.lookup(&g1).expect("g1 is active");
        let g2 = modules_for(2);
        let p2 = make_pool();
        let p2_weak = Arc::downgrade(&p2);
        let evicted = reg.adopt_pool(&g2, p2);
        drop(evicted);

        // Generation 1 remains discoverable while in flight; generation 2 is now active.
        assert_eq!(p1_weak.strong_count(), 1);
        assert!(reg.lookup(&g1).is_some());
        assert_eq!(reg.retired.len(), 1);

        // Once the in-flight call finishes, generation 1 reclaims immediately.
        drop(in_flight_g1);
        assert_eq!(p1_weak.strong_count(), 0);
        reg.prune_dead();
        assert!(reg.retired.is_empty());

        // Adopting further idle generations reclaims superseded pools immediately with zero
        // unbounded retention.
        let g3 = modules_for(3);
        let evicted = reg.adopt_pool(&g3, make_pool());
        drop(evicted);
        assert_eq!(p2_weak.strong_count(), 0);
        assert!(reg.retired.is_empty());
        assert!(reg.predecessor.is_none());
        assert_eq!(reg.active.as_ref().map(|(m, _)| m), Some(&g3));
    }
}
