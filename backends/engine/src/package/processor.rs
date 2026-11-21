//! A model package's request processing as the engine calls it: the `Processor` the generation's
//! modules register at the checkpoint's architecture, opened over the checkpoint's files
//! (`uniserve::processor`).
//!
//! A processor runs on the host and computes nothing on a device, so it is opened in instances of
//! its own, apart from the ranks' models and from the protocol handlers, whose host objects are
//! the checkpoint's files alone ([`FileBackend`]). Every chat request of the engine renders
//! through one, and every streamed step of a response parses through one, so the instances of a
//! generation form a pool: a call takes an idle instance, or opens another, and gives it back
//! once it returns, and the calls of concurrent requests run at once. An instance whose call
//! faults is dropped, and the next call opens a fresh one.
//!
//! A request is processed by the processor of the generation it arrived in to its end: its
//! session names that generation's modules ([`Modules`]), and the pools of the generations still
//! named by requests in flight stay open beside the serving one.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use registry::{Access, Budget, Handle, Handles, InterfaceBackend, Module, ObjectEntry, Objects};
use registry::{Registry, decode_borrowed, reply};
use serde::{Deserialize, Serialize};
use service::lock;
use uniserve::interface::Interface;
use uniserve::objects::CheckpointObject;
use uniserve::processor::{Completion, Messages, Prompt, Refusal};

use super::host::Files;

/// The interface processors are registered under.
const PROCESSOR: &str = "Processor";

/// The methods of the interface `Processor` in their declaration order
/// (`uniserve::processor::Processing`).
const OPEN: u32 = 0;
const RENDER: u32 = 1;
const PARSE: u32 = 2;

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
    ///
    /// # Errors
    ///
    /// No processor registered for the checkpoint's architecture, modules that do not load, or
    /// a processor that fails or faults.
    pub(crate) fn render(
        &self,
        modules: &Modules,
        messages: &Messages,
    ) -> Result<Result<Prompt, Refusal>, String> {
        self.pool(modules)?.call(RENDER, messages)
    }

    /// `completion` parsed by the processor `modules` register: the message it states, as
    /// JSON. When `modules` cannot be loaded in this engine (for instance, an in-flight session
    /// migrated across an epoch switch whose SDK ABI changed) and `fallback` names another
    /// generation, parses with `fallback` instead.
    ///
    /// # Errors
    ///
    /// As [`Self::render`], and a completion the processor refuses to parse.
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
}

impl Processors {
    /// A pool of `builtins` and `package` for the checkpoint's architecture; `None` for a
    /// checkpoint that declares none.
    fn pooled(&self, builtins: Module, package: Option<Module>) -> Option<Arc<Pool>> {
        Some(Arc::new(Pool {
            builtins,
            package,
            architecture: self.architecture.clone()?,
            checkpoint: self.checkpoint.clone(),
            idle: Mutex::new(Vec::new()),
        }))
    }
}

/// The instances of one generation's processor.
struct Pool {
    builtins: Module,
    package: Option<Module>,
    architecture: String,
    checkpoint: PathBuf,
    /// The instances no call holds.
    idle: Mutex<Vec<Instance>>,
}

/// An instance of the generation's modules with its processor opened.
struct Instance {
    registry: Registry,
    processor: u64,
}

impl Pool {
    /// Method `method` of the processor called on `arguments` in an idle instance, or in one
    /// opened for it.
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

        let called = instance
            .registry
            .call(PROCESSOR, &self.architecture, method, &(instance.processor, arguments));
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

    /// An instance of the modules with the processor opened over the checkpoint's files.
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
