//! What a main process loads: the built-in kernel package as the base registry and the compile
//! jobs of the modules its profile runs name ([`kernels`]), and the deployment's compiled wasm
//! module ([`module`], [`kernels`]).

pub(crate) mod kernels;

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use registry::{Budget, Host, Instance, Module};
use service::lock;

/// An empty host for inspecting a module's registration table without touching checkpoints.
struct Inspect;

impl Host for Inspect {}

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
    // This host's copy of the package's source once its daemon holds one (every node of a
    // deployment of several nodes), the leader's directory otherwise.
    let directory = service::module_source(&package.digest, Path::new(&package.directory))
        .map_err(|source| nn::Error::Io {
            path: PathBuf::from("$XDG_CACHE_HOME"),
            source,
        })?;
    let module = Module::build(&directory, &cache).map_err(refused)?;
    modules.insert(package.clone(), module.clone());
    Ok(module)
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
    let instance = Instance::new(&module, Inspect, Budget::MODEL).map_err(refused)?;
    Ok(instance
        .table()
        .all("Kernel")
        .map(|(path, _)| path.to_owned())
        .collect())
}
