//! Model package request processors as the engine calls them:
//!
//! - chat `Processor` (`uniserve::processor`), pooled per generation (`Modules`) so concurrent
//!   chat requests run without serialization and in-flight sessions keep their arrival generation;
//! - multimodal `ImageProcessor` (`uniserve::image`), opened per generation for chat prompt image
//!   sizing and per worker rank for vision bucket sizing and coordinate generation;
//! - video `VideoProcessor` (`uniserve::video_processor`), opened per checkpoint and denoiser
//!   binding with a lent host `Vocabulary` object so video request validation and lowering live
//!   inside the video model package.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use registry::{Access, Budget, Handle, Handles, InterfaceBackend, Module, ObjectEntry, Objects};
use registry::{Registry, decode_borrowed, reply};
use serde::{Deserialize, Serialize};
use service::lock;
use uniserve::image::{ImageBlock, ImagePatches};
use uniserve::interface::Interface;
use uniserve::objects::{CheckpointObject, VocabularyObject};
use uniserve::processor::{Completion, Messages, Prompt, Refusal};
use uniserve::video_processor::{InputError, MediaMetadata, VideoBinding, VideoInput, VideoSpec};

use super::host::Files;

/// Interface names and method ordinals matching `sdk/uniserve`.
const PROCESSOR: &str = "Processor";
const OPEN: u32 = 0;
const RENDER: u32 = 1;
const PARSE: u32 = 2;

const IMAGE_PROCESSOR: &str = "ImageProcessor";
const IMG_OPEN: u32 = 0;
const IMG_BLOCK: u32 = 1;
const IMG_GRID: u32 = 2;
const IMG_PATCHES: u32 = 3;
const IMG_MAX_TOKENS: u32 = 4;
const IMG_COORDINATES: u32 = 5;

const VIDEO_PROCESSOR: &str = "VideoProcessor";
const VID_OPEN: u32 = 0;
const VID_CAPABILITIES: u32 = 1;
const VID_DENOISE_STEPS: u32 = 2;
const VID_CHECK: u32 = 3;
const VID_PROCESS: u32 = 4;

/// The generations whose pools stay open: the serving one and those requests in flight still
/// name, as an update leaves at most one generation on trial beside the kept one.
const POOLS: usize = 4;

/// The modules of a generation, as a request's session names the processor it was rendered by:
/// the directory and digest of the built-in packages and of the deployment's package
/// (`proto::config::Package::module`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(crate) struct Modules {
    builtins: (String, String),
    package: Option<(String, String)>,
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

    /// The modules, as the module cache holds them by their directory and digest.
    fn load(&self) -> nn::Result<(Module, Option<Module>)> {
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

/// The processors of one checkpoint, by the generation whose modules register them.
pub(crate) struct Processors {
    checkpoint: PathBuf,
    /// The architecture the checkpoint declares, `None` for one that declares none.
    architecture: Option<String>,
    /// The open pools, the most recently used first.
    pools: Mutex<VecDeque<(Modules, Arc<Pool>)>>,
}

impl Processors {
    /// The processors of the checkpoint at `checkpoint`, opened as their generations' requests
    /// arrive.
    pub(crate) fn new(checkpoint: &Path) -> Self {
        Self {
            checkpoint: checkpoint.to_path_buf(),
            architecture: super::architecture(checkpoint).ok(),
            pools: Mutex::new(VecDeque::new()),
        }
    }

    /// `messages` rendered by the processor `modules` register: the prompt, or why the
    /// processor refuses the conversation.
    pub(crate) fn render(
        &self,
        modules: &Modules,
        messages: &Messages,
    ) -> Result<Result<Prompt, Refusal>, String> {
        self.pool(modules)?.call(RENDER, messages)
    }

    /// Sizes an image of `width` x `height` pixels through the `ImageProcessor` registered by
    /// `modules` for this checkpoint's architecture; returns `Ok(None)` when no `ImageProcessor`
    /// is registered or the checkpoint declares no image processor files.
    pub(crate) fn image_block(
        &self,
        modules: &Modules,
        width: u32,
        height: u32,
    ) -> Result<Option<ImageBlock>, String> {
        self.pool(modules)?.image_block(width, height)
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
        pool.call(PARSE, completion)
    }

    /// Validates that any processor registered for this checkpoint's architecture opens cleanly
    /// in `(builtins, package)`.
    pub(crate) fn check(&self, builtins: &Module, package: Option<&Module>) -> Result<(), String> {
        let Some(pool) = self.pooled(builtins.clone(), package.cloned()) else {
            return Ok(());
        };
        let mut objects = Objects::new();
        objects.register_backend(FileBackend(Files::at(self.checkpoint.clone())));
        let checkpoint: Handle =
            objects.adopt_payload(<dyn CheckpointObject as Interface>::NAME, (), Access::Read);
        let mut registry =
            Registry::with_builtins(&pool.builtins, pool.package.as_ref(), objects, Budget::MODEL)
                .map_err(|error| error.to_string())?;
        if !registry.resolves(PROCESSOR, &pool.architecture) {
            return Ok(());
        }
        let _: u64 = registry
            .call(PROCESSOR, &pool.architecture, OPEN, &checkpoint)
            .map_err(|error| format!("opening the processor of {}: {error}", pool.architecture))?;
        registry.end_call();
        Ok(())
    }

    /// Opens the pool of the generation `modules` names over `loaded`, its built-in packages'
    /// module and its deployment's, which the caller holds already.
    pub(crate) fn adopt(&self, modules: &Modules, (builtins, package): (Module, Option<Module>)) {
        let pool = self.pooled(builtins, package);
        let Some(pool) = pool else {
            return;
        };
        let mut pools = lock(&self.pools);
        pools.retain(|(named, _)| named != modules);
        pools.push_front((modules.clone(), pool));
        pools.truncate(POOLS);
    }

    /// The pool of `modules`, opened when none is.
    fn pool(&self, modules: &Modules) -> Result<Arc<Pool>, String> {
        let mut pools = lock(&self.pools);
        if let Some(at) = pools.iter().position(|(named, _)| named == modules) {
            let entry = pools.remove(at).ok_or("a pool vanished from its list")?;
            let pool = Arc::clone(&entry.1);
            pools.push_front(entry);
            return Ok(pool);
        }

        let (builtins, package) = modules.load().map_err(|error| error.to_string())?;
        let pool = self
            .pooled(builtins, package)
            .ok_or_else(|| "the checkpoint declares no architecture".to_owned())?;
        pools.push_front((modules.clone(), Arc::clone(&pool)));
        pools.truncate(POOLS);
        Ok(pool)
    }

    fn pooled(&self, builtins: Module, package: Option<Module>) -> Option<Arc<Pool>> {
        Some(Arc::new(Pool {
            builtins,
            package,
            architecture: self.architecture.clone()?,
            checkpoint: self.checkpoint.clone(),
            idle: Mutex::new(Vec::new()),
            image: Mutex::new(None),
        }))
    }
}

/// The instances of one generation's chat and image processors.
struct Pool {
    builtins: Module,
    package: Option<Module>,
    architecture: String,
    checkpoint: PathBuf,
    idle: Mutex<Vec<Instance>>,
    /// Lazily opened `ImageProcessor` for this generation (`None` = unopened, `Some(None)` = none
    /// registered for this architecture).
    image: Mutex<Option<Option<WasmImageProcessor>>>,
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
        let taken = lock(&self.idle).pop();
        let mut instance = match taken {
            Some(instance) => instance,
            None => self.open()?,
        };

        let called = instance.registry.call(
            PROCESSOR,
            &self.architecture,
            method,
            &(instance.processor, arguments),
        );
        instance.registry.end_call();
        match called {
            Ok(result) => {
                lock(&self.idle).push(instance);
                Ok(result)
            }
            // A failure the processor returned leaves the instance as it was; a fault ends it.
            Err(error @ registry::Error::Call(_)) => {
                lock(&self.idle).push(instance);
                Err(error.to_string())
            }
            Err(error) => Err(error.to_string()),
        }
    }

    fn image_block(&self, width: u32, height: u32) -> Result<Option<ImageBlock>, String> {
        let mut guard = lock(&self.image);
        if guard.is_none() {
            let opened = WasmImageProcessor::open(
                &self.builtins,
                self.package.as_ref(),
                &self.architecture,
                &self.checkpoint,
            )?;
            *guard = Some(opened);
        }
        match guard.as_ref().and_then(Option::as_ref) {
            Some(processor) => processor.block(width, height).map(Some),
            None => Ok(None),
        }
    }

    fn open(&self) -> Result<Instance, String> {
        let mut objects = Objects::new();
        objects.register_backend(FileBackend(Files::at(self.checkpoint.clone())));
        let checkpoint: Handle =
            objects.adopt_payload(<dyn CheckpointObject as Interface>::NAME, (), Access::Read);
        let mut registry =
            Registry::with_builtins(&self.builtins, self.package.as_ref(), objects, Budget::MODEL)
                .map_err(|error| error.to_string())?;
        if !registry.resolves(PROCESSOR, &self.architecture) {
            return Err(format!(
                "no processor is registered for {}",
                self.architecture
            ));
        }

        let processor: u64 = registry
            .call(PROCESSOR, &self.architecture, OPEN, &checkpoint)
            .map_err(|error| format!("opening the processor of {}: {error}", self.architecture))?;
        registry.end_call();
        Ok(Instance {
            registry,
            processor,
        })
    }
}

/// An opened wasm `ImageProcessor` instance backed by the checkpoint's files.
pub(crate) struct WasmImageProcessor {
    architecture: String,
    instance: Mutex<Instance>,
    patches: ImagePatches,
    max_tokens: u32,
}

impl WasmImageProcessor {
    /// Opens the `ImageProcessor` registered for `architecture` in `(builtins, package)` over
    /// `checkpoint`'s files; returns `Ok(None)` when no `ImageProcessor` is registered.
    pub(crate) fn open(
        builtins: &Module,
        package: Option<&Module>,
        architecture: &str,
        checkpoint: &Path,
    ) -> Result<Option<Self>, String> {
        let mut objects = Objects::new();
        objects.register_backend(FileBackend(Files::at(checkpoint.to_path_buf())));
        let handle: Handle =
            objects.adopt_payload(<dyn CheckpointObject as Interface>::NAME, (), Access::Read);
        let mut registry = Registry::with_builtins(builtins, package, objects, Budget::MODEL)
            .map_err(|error| error.to_string())?;
        if !registry.resolves(IMAGE_PROCESSOR, architecture) {
            return Ok(None);
        }

        let processor: u64 = registry
            .call(IMAGE_PROCESSOR, architecture, IMG_OPEN, &handle)
            .map_err(|error| format!("opening the image processor of {architecture}: {error}"))?;
        registry.end_call();

        let patches: ImagePatches = registry
            .call(IMAGE_PROCESSOR, architecture, IMG_PATCHES, &processor)
            .map_err(|error| format!("reading image patches of {architecture}: {error}"))?;
        registry.end_call();

        let max_tokens: u32 = registry
            .call(IMAGE_PROCESSOR, architecture, IMG_MAX_TOKENS, &processor)
            .map_err(|error| format!("reading max image tokens of {architecture}: {error}"))?;
        registry.end_call();

        Ok(Some(Self {
            architecture: architecture.to_owned(),
            instance: Mutex::new(Instance {
                registry,
                processor,
            }),
            patches,
            max_tokens,
        }))
    }

    pub(crate) fn block(&self, width: u32, height: u32) -> Result<ImageBlock, String> {
        let mut guard = lock(&self.instance);
        let handle = guard.processor;
        let result = guard
            .registry
            .call(IMAGE_PROCESSOR, &self.architecture, IMG_BLOCK, &(handle, width, height));
        guard.registry.end_call();
        result.map_err(|error| error.to_string())
    }

    pub(crate) fn grid(&self, width: u32, height: u32) -> Result<[u32; 3], String> {
        let mut guard = lock(&self.instance);
        let handle = guard.processor;
        let result = guard
            .registry
            .call(IMAGE_PROCESSOR, &self.architecture, IMG_GRID, &(handle, width, height));
        guard.registry.end_call();
        result.map_err(|error| error.to_string())
    }

    pub(crate) fn patches(&self) -> ImagePatches {
        self.patches
    }

    pub(crate) fn max_tokens(&self) -> u32 {
        self.max_tokens
    }

    pub(crate) fn coordinates(&self, grid: [u32; 3]) -> Result<Vec<Vec<i32>>, String> {
        let mut guard = lock(&self.instance);
        let handle = guard.processor;
        let result = guard.registry.call(
            IMAGE_PROCESSOR,
            &self.architecture,
            IMG_COORDINATES,
            &(handle, grid),
        );
        guard.registry.end_call();
        result.map_err(|error| error.to_string())
    }
}

/// Host tokenizer interface lent to a wasm `VideoProcessor` via the `Vocabulary` base object.
pub(crate) trait HostVocabulary: Send + Sync {
    fn token_id(&self, token: &str) -> Option<u32>;
    fn encode(&self, text: &str) -> Result<Vec<u32>, String>;
}

struct VideoInstance {
    registry: Registry,
    processor: u64,
    vocabulary: Handle,
}

/// An opened wasm `VideoProcessor` instance backed by the checkpoint's files and host vocabulary.
pub(crate) struct WasmVideoProcessor {
    architecture: String,
    instance: Mutex<VideoInstance>,
    capabilities: serde_json::Value,
    denoise_steps: u32,
}

impl WasmVideoProcessor {
    /// Opens the `VideoProcessor` registered for `architecture` in `(builtins, package)` over
    /// `checkpoint`'s files, `binding`, and host `vocabulary`.
    pub(crate) fn open(
        builtins: &Module,
        package: Option<&Module>,
        architecture: &str,
        checkpoint: &Path,
        binding: &VideoBinding,
        vocabulary: Arc<dyn HostVocabulary>,
    ) -> Result<Self, String> {
        let mut objects = Objects::new();
        objects.register_backend(FileBackend(Files::at(checkpoint.to_path_buf())));
        objects.register_backend(VocabularyBackend(vocabulary));
        let checkpoint_handle: Handle =
            objects.adopt_payload(<dyn CheckpointObject as Interface>::NAME, (), Access::Read);
        let vocab_handle: Handle =
            objects.adopt_payload(<dyn VocabularyObject as Interface>::NAME, (), Access::Read);

        let mut registry = Registry::with_builtins(builtins, package, objects, Budget::MODEL)
            .map_err(|error| error.to_string())?;
        if !registry.resolves(VIDEO_PROCESSOR, architecture) {
            return Err(format!(
                "no video processor is registered for {architecture}"
            ));
        }

        let processor: u64 = registry
            .call(
                VIDEO_PROCESSOR,
                architecture,
                VID_OPEN,
                &(checkpoint_handle, binding),
            )
            .map_err(|error| format!("opening the video processor of {architecture}: {error}"))?;
        registry.end_call();

        let cap_bytes: Vec<u8> = registry
            .call(VIDEO_PROCESSOR, architecture, VID_CAPABILITIES, &processor)
            .map_err(|error| format!("reading video capabilities of {architecture}: {error}"))?;
        registry.end_call();
        let capabilities: serde_json::Value = serde_json::from_slice(&cap_bytes)
            .map_err(|error| format!("decoding video capabilities of {architecture}: {error}"))?;

        let denoise_steps: u32 = registry
            .call(VIDEO_PROCESSOR, architecture, VID_DENOISE_STEPS, &processor)
            .map_err(|error| format!("reading denoise steps of {architecture}: {error}"))?;
        registry.end_call();

        Ok(Self {
            architecture: architecture.to_owned(),
            instance: Mutex::new(VideoInstance {
                registry,
                processor,
                vocabulary: vocab_handle,
            }),
            capabilities,
            denoise_steps,
        })
    }

    pub(crate) fn capabilities(&self) -> &serde_json::Value {
        &self.capabilities
    }

    pub(crate) fn denoise_steps(&self) -> u32 {
        self.denoise_steps
    }

    pub(crate) fn check(&self, request: &VideoSpec) -> Result<(), InputError> {
        let mut guard = lock(&self.instance);
        let handle = guard.processor;
        let called: Result<Result<(), InputError>, _> = guard.registry.call(
            VIDEO_PROCESSOR,
            &self.architecture,
            VID_CHECK,
            &(handle, request),
        );
        guard.registry.end_call();
        match called {
            Ok(res) => res,
            Err(error) => Err(InputError::Internal(error.to_string())),
        }
    }

    pub(crate) fn process(
        &self,
        request: &VideoSpec,
        media: &[MediaMetadata],
    ) -> Result<VideoInput, InputError> {
        let mut guard = lock(&self.instance);
        let handle = guard.processor;
        let vocab = guard.vocabulary;
        let called: Result<Result<VideoInput, InputError>, _> = guard.registry.call(
            VIDEO_PROCESSOR,
            &self.architecture,
            VID_PROCESS,
            &(handle, request, media, vocab),
        );
        guard.registry.end_call();
        match called {
            Ok(res) => res,
            Err(error) => Err(InputError::Internal(error.to_string())),
        }
    }
}

/// The checkpoint a processor is opened over: its files, and no tensor.
struct FileBackend(Files);

impl InterfaceBackend for FileBackend {
    fn interface(&self) -> &'static str {
        <dyn CheckpointObject as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        <dyn CheckpointObject as Interface>::ACCESS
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
    ) -> uniserve::Result<Vec<u8>> {
        match method {
            0 => {
                let (name,): (&str,) = decode_borrowed(input)?;
                reply(self.0.read(name))
            }
            6 => registry::ok_reply(&uniserve::options::Quantization::default()),
            other => Err(uniserve::Error::new(format!(
                "a processor's checkpoint lends its files alone, not method {other} of {}",
                self.interface()
            ))),
        }
    }
}

/// Host tokenizer backend lent to wasm `VideoProcessor` instances as `Vocabulary`.
struct VocabularyBackend(Arc<dyn HostVocabulary>);

impl InterfaceBackend for VocabularyBackend {
    fn interface(&self) -> &'static str {
        <dyn VocabularyObject as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        <dyn VocabularyObject as Interface>::ACCESS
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
    ) -> uniserve::Result<Vec<u8>> {
        match method {
            0 => {
                let (token,): (&str,) = decode_borrowed(input)?;
                registry::ok_reply(&self.0.token_id(token))
            }
            1 => {
                let (text,): (&str,) = decode_borrowed(input)?;
                reply(self.0.encode(text))
            }
            other => Err(uniserve::Error::new(format!(
                "unknown method {other} of {}",
                self.interface()
            ))),
        }
    }
}
