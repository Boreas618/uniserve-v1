//! The wasmtime backend for package modules: compiles modules (rejecting every import but the
//! `evoserve` module's, so a module reaches the host through the base's imports alone), hosts
//! `evoserve-builtins` and the deployment module in one `Store`, enforces fuel, memory, and epoch
//! deadlines, checks every handle call in the calling instance's own `evoserve_core::Handles`
//! table, and seals the registration table when `main` returns.

mod imports;
mod store;

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Instant as Clock;

use evoserve::abi;
use evoserve_core::Registry as CoreRegistry;
use serde::Serialize;
use serde::de::DeserializeOwned;
use sha2::Digest as _;
use wasmtime::{Linker, Store};

pub use self::imports::PROBE;
pub(crate) use self::imports::shared_linker;
use self::store::exchange_respond;
pub use self::store::{Budget, Entry, Origin, Span, rearm_budget, take_crossings};
pub(crate) use self::store::{
    KERNEL, ModuleExports, StoreState, arm_budget, classify_trap, exchange, new_store, observe,
    respond,
};
use crate::objects::Objects;
use crate::{Error, Result};

/// The directory of a package cache that holds the compiled code of its modules
/// ([`Module::cached`]).
const COMPILED: &str = "compiled";

/// A deployment or built-in module, compiled once and instantiated any number of times.
#[derive(Clone)]
pub struct Module {
    module: wasmtime::Module,
    /// The bytes it compiled from, which a probed copy is rewritten from ([`Module::probed`]).
    pub(crate) bytes: Arc<[u8]>,
    /// The SHA-256 of [`Self::bytes`], computed once when the module is loaded so callers can
    /// key process-level caches by exact module identity in O(1).
    bytes_digest: [u8; 32],
    /// The package cache whose compiled code the module's code was read from or written to
    /// ([`Module::cached`]), which a probed copy of it is compiled through too; `None` for a
    /// module compiled in memory alone ([`Module::new`]).
    pub(crate) compiled: Option<Arc<Path>>,
    /// Cached sealed registration table declared by `main`, shared across all clones so metadata
    /// probes (`serves`, `kernels`) instantiate a module at most once per process.
    registrations: Arc<OnceLock<Result<CoreRegistry<()>>>>,
    /// The `kernels` directories of the path packages a build made the module from, each by its
    /// package's name ([`Module::kernel_directories`]); none for a module compiled from bytes.
    pub(crate) kernels: Arc<[(String, PathBuf)]>,
    /// The digest of the module's device slice ([`Module::slice`]): known for a module built from
    /// its source and for one whose build recorded it ([`Module::with_slice`]).
    slice: Option<Arc<str>>,
}

impl std::fmt::Debug for Module {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("Module").finish_non_exhaustive()
    }
}

impl Module {
    /// Compiles the module `bytes` once they are verified to import only from `"evoserve"` (no
    /// WASI) and to speak this base's SDK.
    ///
    /// # Errors
    ///
    /// [`Error::Load`] for invalid bytes, any import outside `"evoserve"`, or another SDK's ABI.
    pub fn new(bytes: &[u8]) -> Result<Self> {
        checked(bytes)?;
        let module = crate::compiling(|| wasmtime::Module::new(crate::engine()?, bytes))
            .map_err(|error| Error::Load(format!("the bytes do not compile: {error}")))?;

        Ok(Self::from_compiled(module, bytes, None))
    }

    /// The module `bytes` as [`Module::new`] checks and compiles it, its machine code kept in the
    /// directory of compiled code of `cache`, the base's package cache: a process that loads the
    /// same bytes under the same engine configuration reads the code another compiled instead of
    /// compiling it again, which is what a new epoch's start otherwise spends compiling its
    /// built-in packages' and its deployment's modules.
    ///
    /// The code is native code the engine runs, so it is read only as the base sealed it
    /// ([`compile::seal`]): a base process that compiled the bytes writes the code with the
    /// digest of its content, bound to its name (the digest of the bytes and the engine's
    /// compatibility hash, which changes with wasmtime's version and its configuration) and
    /// tagged under the user's sealing key, which no toolchain child (a deployment's build
    /// script, a compile job) can read or forge. The reader verifies the content of the very file
    /// wasmtime then maps. Code that does not verify (another writer's, a damaged file, code
    /// renamed from another module's name) is never deserialized: the bytes are compiled again
    /// and the code replaced. A directory that cannot be written leaves the module compiled in
    /// memory, as `new` compiles it. The bytes are checked (their imports, the SDK's ABI) before any code is
    /// read or kept.
    ///
    /// # Errors
    ///
    /// As [`Module::new`].
    pub fn cached(bytes: &[u8], cache: &Path) -> Result<Self> {
        checked(bytes)?;
        let engine = crate::engine()?;
        let name = compiled_name(engine, bytes);
        let path = cache.join(COMPILED).join(&name);
        let context = format!("wasmtime code {name}");

        let read = match compile::seal::open_file(&path, &context) {
            // SAFETY: the open file's content is code a base process of this user compiled from
            // these bytes under this engine configuration and serialized (`Module::serialize`):
            // its seal, the digest of that content bound to the bytes' digest and the engine's
            // compatibility hash and tagged under the user's sealing key, verified over this
            // file, and no base process writes a sealed file in place, so the pages wasmtime maps
            // are the ones verified.
            Ok(file) => match unsafe { wasmtime::Module::deserialize_open_file(engine, file) } {
                Ok(module) => Some(module),
                Err(error) => {
                    tracing::warn!(
                        %error,
                        "a module's sealed compiled code does not load; the module is compiled again"
                    );
                    None
                }
            },
            Err(compile::seal::Refused::Unsealed(_)) => None,
            Err(refused) => {
                tracing::warn!(
                    %refused,
                    "a module's compiled code is not the base's; the module is compiled again"
                );
                None
            }
        };
        let module = match read {
            Some(module) => module,
            None => {
                let module = crate::compiling(|| wasmtime::Module::new(engine, bytes))
                    .map_err(|error| Error::Load(format!("the bytes do not compile: {error}")))?;
                let kept = module
                    .serialize()
                    .map_err(|error| error.to_string())
                    .and_then(|code| {
                        compile::seal::write_file(&path, &code, &context)
                            .map_err(|error| error.to_string())
                    });
                if let Err(error) = kept {
                    tracing::warn!(
                        path = %path.display(),
                        %error,
                        "a module's compiled code was not kept; the next process compiles it again"
                    );
                }
                module
            }
        };

        Ok(Self::from_compiled(module, bytes, Some(Arc::from(cache))))
    }

    /// The module `module`, compiled from `bytes` that [`checked`] accepted.
    fn from_compiled(module: wasmtime::Module, bytes: &[u8], compiled: Option<Arc<Path>>) -> Self {
        Self {
            module,
            bytes: bytes.into(),
            bytes_digest: sha2::Sha256::digest(bytes).into(),
            compiled,
            registrations: Arc::new(OnceLock::new()),
            kernels: Arc::from(Vec::new()),
            slice: None,
        }
    }

    /// The SHA-256 digest of this module's WebAssembly bytes.
    pub fn bytes_digest(&self) -> [u8; 32] {
        self.bytes_digest
    }

    /// The lowercase hexadecimal SHA-256 of every executable WebAssembly section (excluding
    /// non-executing custom sections such as `name` and `producers`).
    ///
    /// Identical Rust sources compiled from different checkout or path-dependency directories
    /// produce identical executable sections once `--remap-path-prefix` strips host paths, even
    /// when Cargo's `-C metadata` hash alters mangled symbol names in the custom `name` section.
    ///
    /// # Errors
    ///
    /// [`Error::Load`] if the module's bytes do not parse as WebAssembly.
    pub fn sections_digest(&self) -> Result<String> {
        crate::build::sections_digest(&self.bytes)
    }

    /// The digest of the module's device slice: the module built with only its device-side
    /// registrations (every interface but the host-side `Schedule`, `Handler`, `Processor`,
    /// `Controller`, `KvPolicy` and `Probe`), whose code is all the code that can run while a
    /// device computes or a graph is captured. Two modules of the same slice compute alike on the
    /// devices whatever their host code does; the empty digest is the slice of a module that
    /// registers nothing device-side, and of no module. `None` for a module compiled from bytes
    /// whose build recorded no slice.
    pub fn slice(&self) -> Option<&str> {
        self.slice.as_deref()
    }

    /// This module, its device slice of digest `slice` ([`Module::slice`]), as the build of its
    /// bytes recorded it.
    #[must_use]
    pub fn with_slice(mut self, slice: &str) -> Self {
        self.slice = Some(Arc::from(slice));
        self
    }

    /// The `kernels` directories of the path packages the module was built from, each by its
    /// package's name: where the kernel sources its kernels name lie, which a process that
    /// computes with the module outside a deployment (a test, a tool) reads. A deployment's
    /// engines read the kernel sources its revision records instead. None for a module compiled
    /// from bytes ([`Module::new`]).
    pub fn kernel_directories(&self) -> &[(String, PathBuf)] {
        &self.kernels
    }

    /// The kernel sources of the path packages the module was built from
    /// ([`Module::kernel_directories`]): each file of their `kernels` directories as
    /// `(package, path in its kernels directory, bytes)`, in the directories' order.
    ///
    /// # Errors
    ///
    /// [`Error::Load`] when a directory or a file cannot be read.
    pub fn kernel_files(&self) -> Result<Vec<(String, String, Vec<u8>)>> {
        fn walk(
            root: &Path,
            directory: &Path,
            files: &mut Vec<(String, Vec<u8>)>,
        ) -> std::io::Result<()> {
            for entry in std::fs::read_dir(directory)? {
                let path = entry?.path();
                if path.is_dir() {
                    let unsourced = path
                        .file_name()
                        .and_then(|name| name.to_str())
                        .is_some_and(|name| evoserve::compute::UNSOURCED.contains(&name));
                    if !unsourced {
                        walk(root, &path, files)?;
                    }
                } else if let Ok(relative) = path.strip_prefix(root) {
                    files.push((
                        relative.to_string_lossy().into_owned(),
                        std::fs::read(&path)?,
                    ));
                }
            }
            Ok(())
        }

        let mut read = Vec::new();
        for (package, directory) in self.kernels.iter() {
            let mut files = Vec::new();
            walk(directory, directory, &mut files).map_err(|error| {
                Error::Load(format!("reading {}: {error}", directory.display()))
            })?;
            files.sort();
            read.extend(
                files
                    .into_iter()
                    .map(|(file, bytes)| (package.clone(), file, bytes)),
            );
        }
        Ok(read)
    }

    /// The bytes the module was compiled from: two modules of the same bytes compute the same.
    pub fn same_bytes(&self, other: &Self) -> bool {
        self.bytes == other.bytes
    }

    /// How many handles hold this compiled module: every clone of it, its copies with a device
    /// slice ([`Module::with_slice`]) included, counts once. A cache of modules that holds the
    /// only handle left knows nothing else uses the module, whose compiled code and registration
    /// instance it may then release.
    pub fn holders(&self) -> usize {
        Arc::strong_count(&self.registrations)
    }

    /// A module of `bytes` compiled as this one is: through its package cache's compiled code
    /// when it has one ([`Module::cached`]), in memory otherwise.
    pub(crate) fn alike(&self, bytes: &[u8]) -> Result<Self> {
        match &self.compiled {
            Some(cache) => Self::cached(bytes, cache),
            None => Self::new(bytes),
        }
    }

    /// Returns the sealed `(interface, key)` registration table declared by this module's `main`,
    /// instantiating it at most once across all clones of this compiled [`Module`].
    ///
    /// # Errors
    ///
    /// [`Error::Load`] if instantiation or `main` fails.
    pub fn registrations(&self, budget: Budget) -> Result<&CoreRegistry<()>> {
        let result = self.registrations.get_or_init(|| {
            // Reading the registrations runs `main` alone: it is lent the services of every
            // host, and what it writes or reads of the deployment's series is none.
            let objects = Objects::new(
                Arc::new(crate::Unread),
                Arc::new(crate::Discard),
                Arc::new(crate::Unreachable),
            );
            let linker = shared_linker()?;
            let mut store = new_store(objects, budget)?;
            self.run_main(&mut store, linker, Origin::Deployment, budget)?;
            let mut keys = CoreRegistry::new();
            let table = &store.data().table;
            for interface in table.interfaces() {
                for (key, _) in table.all(interface) {
                    let _ = keys.register(interface, key, ());
                }
            }
            keys.seal();
            Ok(keys)
        });
        result.as_ref().map_err(Clone::clone)
    }

    /// Instantiates this compiled module against `linker` in `store` and runs its `main` under
    /// `origin` and `budget`, recording its exports in `store`.
    pub(crate) fn run_main(
        &self,
        store: &mut Store<StoreState>,
        linker: &Linker<StoreState>,
        origin: Origin,
        budget: Budget,
    ) -> Result<ModuleExports> {
        arm_budget(store, budget)?;
        let instance = linker
            .instantiate(&mut *store, &self.module)
            .map_err(|error| Error::Load(format!("the module does not instantiate: {error}")))?;
        let (exports, main) = ModuleExports::bind(&instance, store)?;

        let shared = Some(Arc::new(exports.clone()));
        match origin {
            Origin::Builtin => store.data_mut().builtins_exports = shared,
            Origin::Deployment => store.data_mut().deployment_exports = shared,
        }
        store.data_mut().renew(origin)?;
        store.data_mut().activate(origin);
        store.data_mut().fault = None;
        store.data_mut().panic = None;

        let code = main.call(&mut *store, (0, 0)).map_err(|error| {
            match classify_trap(store.data_mut(), &error) {
                Error::Fault(fault) => Error::Load(format!("the module's main faulted: {fault}")),
                Error::Ended(reason) => Error::Load(format!("the module's main: {reason}")),
                other => other,
            }
        })?;
        if code != 0 {
            return Err(Error::Load(format!("the module's main returned {code}")));
        }
        Ok(exports)
    }
}

/// A standalone single-module instance (convenience wrapper used by tests and module inspection).
pub struct Instance {
    store: Store<StoreState>,
    exports: ModuleExports,
    budget: Budget,
    ended: Option<Error>,
}

impl Instance {
    /// Instantiates `module` with `objects`, runs its `main`, and seals its registration table.
    ///
    /// # Errors
    ///
    /// [`Error::Load`] if compilation, linking, or `main` fails.
    pub fn new(module: &Module, objects: Objects, budget: Budget) -> Result<Self> {
        let linker = shared_linker()?;
        let mut store = new_store(objects, budget)?;
        let exports = module.run_main(&mut store, linker, Origin::Deployment, budget)?;
        store.data_mut().table.seal();

        Ok(Self {
            store,
            exports,
            budget,
            ended: None,
        })
    }

    /// The sealed registration table populated by `main`.
    pub fn table(&self) -> &CoreRegistry<Entry> {
        &self.store.data().table
    }

    /// Mutable access to the registration table (for `unregister`).
    pub fn table_mut(&mut self) -> &mut CoreRegistry<Entry> {
        &mut self.store.data_mut().table
    }

    /// The instance's base objects and handle table.
    pub fn objects(&self) -> &Objects {
        &self.store.data().objects
    }

    /// Mutable access to the instance's base objects and handle table.
    pub fn objects_mut(&mut self) -> &mut Objects {
        &mut self.store.data_mut().objects
    }

    /// Hands every span closed by calls into this instance to `observer`.
    pub fn observe(&mut self, observer: impl FnMut(&Span) + Send + 'static) {
        self.store.data_mut().observer = Some(Box::new(observer));
    }

    /// Why this instance ended, if it did.
    pub fn ended(&self) -> Option<String> {
        self.ended.as_ref().map(ToString::to_string)
    }

    /// Invokes method `method` of the implementation of `interface` covering `key` on `input`.
    pub fn invoke(
        &mut self,
        interface: &str,
        key: &str,
        method: u32,
        input: &[u8],
    ) -> Result<Vec<u8>> {
        if let Some(ended) = &self.ended {
            return Err(ended.clone());
        }
        let observed = self.store.data().observer.is_some();
        let (path, entry) = self
            .store
            .data()
            .table
            .resolve_with_path(interface, key)
            .map(|(path, entry)| (observed.then(|| path.to_owned()), *entry))
            .ok_or_else(|| Error::Unresolved {
                interface: interface.to_owned(),
                key: key.to_owned(),
            })?;

        arm_budget(&mut self.store, self.budget)?;
        self.store.data_mut().activate(entry.origin);
        self.store.data_mut().fault = None;
        self.store.data_mut().panic = None;

        let start = observed.then(Clock::now);
        let result = exchange_respond(&mut self.store, &self.exports, entry, method, input);
        if let Some(start) = start {
            let span = Span {
                interface: interface.to_owned(),
                key: path.unwrap_or_default(),
                method,
                module: true,
                start,
                end: Clock::now(),
            };
            observe(self.store.data_mut(), &span);
        }

        match result {
            Ok(outcome) => outcome,
            Err(error) => {
                let classified = classify_trap(self.store.data_mut(), &error);
                self.ended = Some(classified.clone());
                Err(classified)
            }
        }
    }

    /// [`Self::invoke`] encoding `arguments` and decoding `R`.
    pub fn call<A: Serialize, R: DeserializeOwned>(
        &mut self,
        interface: &str,
        key: &str,
        method: u32,
        arguments: &A,
    ) -> Result<R> {
        let input = abi::encode(arguments).map_err(|error| Error::Call(error.to_string()))?;
        let output = self.invoke(interface, key, method, &input)?;

        abi::decode(&output).map_err(|error| {
            let reason = format!("{interface}::{method} at `{key}` responded {error}");
            let ended = Error::Ended(reason);
            self.ended = Some(ended.clone());
            ended
        })
    }
}

/// Checks the module `bytes` before anything compiles, reads or keeps code of them: they speak
/// the encodings of this base's SDK (a module speaks those of the SDK it was built against, and
/// only one of this base's SDK reads and writes what this base does), and they import only from
/// `"evoserve"`, as the bytes themselves state it.
///
/// # Errors
///
/// [`Error::Load`] for bytes that do not parse, another SDK's ABI identity, or an import
/// outside `"evoserve"`.
fn checked(bytes: &[u8]) -> Result<()> {
    let built = identity(bytes)?;
    if built.as_deref() != Some(abi::IDENTITY) {
        return Err(Error::Load(format!(
            "the module was built against the SDK of ABI identity {}, and this base speaks \
             {}: build it again from the base's SDK",
            built.as_deref().unwrap_or("none"),
            abi::IDENTITY
        )));
    }

    let malformed = |error: wasmparser::BinaryReaderError| {
        Error::Load(format!("the module does not parse: {error}"))
    };
    for payload in wasmparser::Parser::new(0).parse_all(bytes) {
        let wasmparser::Payload::ImportSection(section) = payload.map_err(malformed)? else {
            continue;
        };
        for import in section.into_imports() {
            let import = import.map_err(malformed)?;
            if import.module != abi::IMPORTS {
                return Err(Error::Load(format!(
                    "the module imports `{}::{}`, which is forbidden (only `{}` imports are \
                     allowed)",
                    import.module,
                    import.name,
                    abi::IMPORTS
                )));
            }
        }
    }
    Ok(())
}

/// The ABI identity of the SDK `bytes` was built against: its custom section
/// [`abi::IDENTITY_SECTION`] as text, `None` for a module that holds none.
///
/// # Errors
///
/// [`Error::Load`] for bytes that do not parse as a module.
fn identity(bytes: &[u8]) -> Result<Option<String>> {
    for payload in wasmparser::Parser::new(0).parse_all(bytes) {
        let payload =
            payload.map_err(|error| Error::Load(format!("the module does not parse: {error}")))?;
        if let wasmparser::Payload::CustomSection(section) = payload
            && section.name() == abi::IDENTITY_SECTION
        {
            return Ok(Some(String::from_utf8_lossy(section.data()).into_owned()));
        }
    }
    Ok(None)
}

/// The file name of the compiled code of `bytes` under `engine`: the digest of the bytes and the
/// engine's compatibility hash, which changes with wasmtime's version and its configuration.
fn compiled_name(engine: &wasmtime::Engine, bytes: &[u8]) -> String {
    use std::hash::{Hash as _, Hasher as _};

    let mut digest = evoserve_core::sha256::Sha256::new();
    digest.update(bytes);
    let digest: String = digest
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    let mut compatibility = std::hash::DefaultHasher::new();
    engine
        .precompile_compatibility_hash()
        .hash(&mut compatibility);
    format!("{digest}-{:016x}.cwasm", compatibility.finish())
}

#[cfg(test)]
mod tests {
    use super::imports::encode_inline_object_reply;
    use super::*;

    /// A module whose code a package cache keeps is read back from it; a kept file that is not
    /// the code the base sealed for these bytes (damaged, or another module's code renamed to
    /// their name) is refused before it is deserialized, and the bytes compiled again and their
    /// code replaced, so a cache never fails a load nor runs another module's code.
    #[test]
    fn a_cached_module_runs_only_the_code_sealed_for_its_bytes() {
        let cache = tempfile::tempdir().unwrap();
        let module = |name: &str| {
            wat::parse_str(format!(
                r#"(module (@custom "evoserve_abi" "{}") (func (export "{name}")))"#,
                abi::IDENTITY
            ))
            .unwrap()
        };
        let (bytes, other) = (module("f"), module("g"));
        let exports = |module: &Module, name: &str| module.module.get_export(name).is_some();
        let compiled = |cache: &Path| -> Vec<PathBuf> {
            let mut files: Vec<_> = std::fs::read_dir(cache.join(COMPILED))
                .unwrap()
                .map(|entry| entry.unwrap().path())
                .filter(|path| {
                    path.extension()
                        .is_some_and(|extension| extension == "cwasm")
                })
                .collect();
            files.sort();
            files
        };

        let first = Module::cached(&bytes, cache.path()).unwrap();
        let files = compiled(cache.path());
        assert_eq!(files.len(), 1, "{files:?}");
        assert!(exports(&first, "f"));
        assert!(exports(&Module::cached(&bytes, cache.path()).unwrap(), "f"));

        // Another module's code, its record beside it, renamed to the first module's name.
        let elsewhere = tempfile::tempdir().unwrap();
        Module::cached(&other, elsewhere.path()).unwrap();
        let planted = compiled(elsewhere.path()).remove(0);
        let record = |path: &Path| {
            path.with_file_name(format!(
                "{}.seal",
                path.file_name().unwrap().to_string_lossy()
            ))
        };
        std::fs::rename(&planted, &files[0]).unwrap();
        std::fs::rename(record(&planted), record(&files[0])).unwrap();
        let loaded = Module::cached(&bytes, cache.path()).unwrap();
        assert!(exports(&loaded, "f") && !exports(&loaded, "g"));

        // A damaged file under the name.
        let damaged = cache.path().join("damaged");
        std::fs::write(&damaged, b"not compiled code").unwrap();
        std::fs::rename(&damaged, &files[0]).unwrap();
        assert!(exports(&Module::cached(&bytes, cache.path()).unwrap(), "f"));
        assert_ne!(std::fs::read(&files[0]).unwrap(), b"not compiled code");
    }

    #[test]
    fn module_with_missing_or_mismatched_abi_identity_is_rejected() {
        let missing = wat::parse_str(r#"(module (func (export "f")))"#).unwrap();
        let err = Module::new(&missing).expect_err("missing ABI section must fail");
        assert!(matches!(err, Error::Load(ref msg) if msg.contains("ABI identity none")));

        let wrong = wat::parse_str(
            r#"(module (@custom "evoserve_abi" "0000000000000000000000000000000000000000000000000000000000000000") (func (export "f")))"#,
        )
        .unwrap();
        let err = Module::new(&wrong).expect_err("mismatched ABI section must fail");
        assert!(matches!(err, Error::Load(ref msg) if msg.contains("ABI identity 0000")));
    }

    #[test]
    fn encode_inline_object_reply_handles_unit_short_and_heap_boundaries() {
        assert_eq!(encode_inline_object_reply(&[]), Some(0));
        assert_eq!(encode_inline_object_reply(&[0]), Some(0));

        // 1..=7 non-unit payloads pack into negative i64 tags `0x81..=0x87`, never colliding with -1.
        for payload in [
            vec![1u8],
            vec![0u8, 42],
            vec![0u8, 1, 2, 3, 4, 5, 6],
            vec![0xFFu8; 7],
        ] {
            let packed = encode_inline_object_reply(&payload).expect("fits inline");
            assert_ne!(packed, i64::from(abi::FAILED));
            assert_ne!(packed, 0);
            let bits = packed as u64;
            let tag = (bits >> 56) as u8;
            assert_eq!(tag, 0x80 | (payload.len() as u8));
            assert_eq!(&bits.to_le_bytes()[..payload.len()], payload.as_slice());
        }

        // 8+ bytes must fall back to guest linear-memory allocation (`give`).
        assert_eq!(encode_inline_object_reply(&[0u8; 8]), None);
        assert_eq!(encode_inline_object_reply(&[1u8; 32]), None);
    }

    #[test]
    fn builtins_exposes_fast_path_exports_and_caches_registrations() {
        let builtins = crate::tree_builtins().expect("builtins compile");
        let first = builtins
            .registrations(Budget::MODEL)
            .expect("first registration inspect");
        let cloned = builtins.clone();
        let second = cloned
            .registrations(Budget::MODEL)
            .expect("cloned module shares cached registrations");
        assert!(std::ptr::eq(first, second));
        assert!(first.resolve("Model", "Qwen3MoeForCausalLM").is_some());
        assert!(first.resolve("Kernel", "scaled_add").is_some());
        assert!(first.resolve("Kernel", "sample").is_some());
        assert!(first.resolve("Schedule", "schedule").is_some());
        assert!(first.resolve("Runner", "runner").is_some());

        let instance = Instance::new(
            builtins,
            crate::Objects::new(
                Arc::new(crate::Unread),
                Arc::new(crate::Discard),
                Arc::new(crate::Unreachable),
            ),
            Budget::MODEL,
        )
        .expect("builtins instantiate");
        assert!(
            instance.exports.invoke_fast.is_some(),
            "evoserve-builtins must export evoserve_invoke_fast"
        );
        assert!(
            instance.exports.launch.is_some(),
            "evoserve-builtins must export evoserve_launch"
        );
    }
}
