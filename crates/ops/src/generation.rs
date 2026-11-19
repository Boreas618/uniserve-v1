//! One generation of loaded kernels.
//!
//! A runner holds the generation it is serving and, during a generation update, the one it is
//! switching to. A generation is immutable: a switchover builds the
//! next one from the current one plus the kernels of the operators whose program changed, so every
//! operator whose program did not change keeps its `Arc<Image>` — the same loaded module, not a
//! second copy — and the modules of a replaced generation unload when the last `Arc` to them drops.
//!
//! A generation is keyed by (operator name, descriptor key). The operator name is the crate-level
//! name a kernel package fills, the descriptor key is the canonical text of the values one
//! compilation covers, and together they are the module's path under the build server's store.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use compile::{Build, Key};

use crate::descriptor;
use crate::kernel::Image;
use crate::registry::Registry;
use crate::{Error, Op, Result};

/// One kernel of a generation: which operator and descriptor it was compiled for.
#[derive(Clone)]
pub struct KernelEntry {
    /// The operator's name, the same text the operator's `Op::NAME` gives.
    pub operator: &'static str,
    /// The descriptor key the module was compiled for.
    pub descriptor: String,
    /// The loaded kernel.
    pub kernel: Arc<Image>,
}

impl KernelEntry {
    /// The kernel of `operator` for an already-formatted key.
    pub fn keyed(operator: &'static str, key: impl Into<String>, kernel: Arc<Image>) -> Self {
        Self {
            operator,
            descriptor: key.into(),
            kernel,
        }
    }
}

/// The registry every generation starts from, the built-in kernels and the packages the process
/// registered, and what its modules' keys are computed against, the toolchain and the model of
/// the process's devices.
type Base = (Arc<Registry>, Option<Arc<Build>>);

/// The process's base, once set.
static BASE: Mutex<Option<Base>> = Mutex::new(None);

/// Sets the registry and the build every generation made from now on starts from
/// ([`Generation::new`]); a generation already made keeps its own.
pub fn set_base(registry: Arc<Registry>, build: Option<Arc<Build>>) {
    *BASE.lock().unwrap_or_else(PoisonError::into_inner) = Some((registry, build));
}

/// Whether a base was set ([`set_base`]).
pub fn has_base() -> bool {
    BASE.lock()
        .unwrap_or_else(PoisonError::into_inner)
        .is_some()
}

/// The kernels one runner may launch, indexed by (operator, descriptor key).
///
/// Built once and then read-only; a generation update builds the successor with [`Self::replace`]
/// and hands it to the runner at a batch boundary.
pub struct Generation {
    number: u64,
    kernels: HashMap<(&'static str, String), Arc<Image>>,
    /// The kernels a call resolves among ([`crate::call`]).
    registry: Arc<Registry>,
    /// The modules this generation loaded, by key ([`crate::compute::module`]).
    modules: HashMap<Key, Arc<Image>>,
    /// What a module's key is computed against: the toolchain and the device this generation's
    /// modules are compiled for.
    build: Option<Arc<Build>>,
}

impl Generation {
    /// The generation numbered `number` holding `kernels`.
    ///
    /// A later entry for the same (operator, descriptor) replaces an earlier one, so a package that
    /// resolves the same descriptor twice cannot leave a generation with two kernels for it.
    pub fn new(number: u64, kernels: impl IntoIterator<Item = KernelEntry>) -> Self {
        let base = BASE
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
            .unwrap_or_else(|| (Arc::new(Registry::new()), None));
        let mut map: HashMap<(&'static str, String), Arc<Image>> = HashMap::new();
        for entry in kernels {
            map.insert((entry.operator, entry.descriptor), entry.kernel);
        }
        Self {
            number,
            kernels: map,
            registry: base.0,
            modules: HashMap::new(),
            build: base.1,
        }
    }

    /// This generation with its modules' keys computed against `build`.
    #[must_use]
    pub fn with_build(mut self, build: Arc<Build>) -> Self {
        self.build = Some(build);
        self
    }

    /// What this generation's module keys are computed against.
    pub fn build(&self) -> Option<&Arc<Build>> {
        self.build.as_ref()
    }

    /// This generation with `registry` as the kernels its calls resolve among.
    #[must_use]
    pub fn with_registry(mut self, registry: Arc<Registry>) -> Self {
        self.registry = registry;
        self
    }

    /// This generation with `modules` loaded beside the ones it holds, by key.
    #[must_use]
    pub fn with_modules(mut self, modules: impl IntoIterator<Item = (Key, Arc<Image>)>) -> Self {
        self.modules.extend(modules);
        self
    }

    /// The kernels this generation's calls resolve among.
    pub fn registry(&self) -> &Arc<Registry> {
        &self.registry
    }

    /// The module of `key` this generation loaded.
    pub fn module(&self, key: &Key) -> Option<Arc<Image>> {
        self.modules.get(key).cloned()
    }

    /// The keys of every module this generation loaded.
    pub fn module_keys(&self) -> impl Iterator<Item = &Key> {
        self.modules.keys()
    }

    /// The generation's number, which graph capture and purge carry.
    pub const fn number(&self) -> u64 {
        self.number
    }

    /// The loaded modules one launch-table entry of `operator` launches: for a call of a
    /// registered kernel, the modules it reached, which the entry names after the path it
    /// resolved to and its kernel's identity ([`crate::call`]); for a descriptor key, its kernel.
    ///
    /// # Errors
    ///
    /// [`Error::MissingModule`] for a module the generation did not load, or
    /// [`Error::MissingKernel`] for a key it holds no kernel of.
    pub fn images(&self, operator: &'static str, entry: &str) -> Result<Vec<Arc<Image>>> {
        // A call's entry names the path it resolved to, its kernel's identity and its modules'
        // keys, separated by spaces; a descriptor key holds none.
        if !entry.contains(' ') {
            return Ok(vec![Arc::clone(self.kernel(operator, entry)?)]);
        }
        entry
            .split(' ')
            .skip(2)
            .map(|word| {
                let missing = || Error::MissingModule {
                    name: operator.to_owned(),
                    key: word.to_owned(),
                };
                let key = Key::parse(word).map_err(|_| missing())?;
                self.module(&key).ok_or_else(missing)
            })
            .collect()
    }

    /// The kernel of `operator` for `key`.
    pub fn kernel(&self, operator: &'static str, key: &str) -> Result<&Arc<Image>> {
        self.kernels
            .get(&(operator, key.to_owned()))
            .ok_or_else(|| Error::MissingKernel {
                operator,
                descriptor: key.to_owned(),
                generation: self.number,
            })
    }

    /// The kernel of operator `O` for `descriptor`.
    ///
    /// This is the call every operator's launch makes, and the only way a launch reaches a kernel:
    /// which program fills the operator is the epoch record's decision, not the launch code's.
    pub fn op<O: Op>(&self, descriptor: &O::Descriptor) -> Result<&Arc<Image>> {
        let key = descriptor::key(descriptor);
        self.kernel(O::NAME, &key)
    }

    /// Whether a kernel for `operator` and `key` is present: for an operator the generation's
    /// registry covers, a launch entry (`ops::call`'s: the path the call resolved to, its
    /// kernel's identity and the key of every module its launch reached) whose every module the
    /// generation loaded; for any other, the kernel the generation holds for the key.
    pub fn contains(&self, operator: &'static str, key: &str) -> bool {
        if self.registry.covers(operator) {
            return key
                .split(' ')
                .skip(2)
                .all(|word| Key::parse(word).is_ok_and(|key| self.modules.contains_key(&key)));
        }
        self.kernels.contains_key(&(operator, key.to_owned()))
    }

    /// How many kernels the generation holds.
    pub fn len(&self) -> usize {
        self.kernels.len()
    }

    /// Whether the generation holds no kernel at all.
    pub fn is_empty(&self) -> bool {
        self.kernels.is_empty()
    }

    /// The generation numbered `number` with the kernels of every operator named in `replacements`
    /// taken from `replacements` and everything else copied from this one.
    ///
    /// An operator whose program changed is named once and its whole set of descriptors is given:
    /// descriptors it no longer has are gone, so a generation never holds a stale kernel for an
    /// operator that was re-resolved. Every other operator keeps its `Arc<Image>`, so its module
    /// stays loaded across the update.
    pub fn replace(
        &self,
        number: u64,
        replacements: impl IntoIterator<Item = KernelEntry>,
    ) -> Generation {
        let replacements: Vec<KernelEntry> = replacements.into_iter().collect();
        let replaced: Vec<&'static str> = replacements.iter().map(|entry| entry.operator).collect();
        let mut kernels: HashMap<(&'static str, String), Arc<Image>> = self
            .kernels
            .iter()
            .filter(|((operator, _), _)| !replaced.contains(operator))
            .map(|((operator, descriptor), kernel)| {
                ((*operator, descriptor.clone()), Arc::clone(kernel))
            })
            .collect();
        for entry in replacements {
            kernels.insert((entry.operator, entry.descriptor), entry.kernel);
        }
        Generation {
            number,
            kernels,
            registry: Arc::clone(&self.registry),
            modules: self.modules.clone(),
            build: self.build.clone(),
        }
    }

    /// The descriptor keys the generation holds for `operator`, in no particular order.
    ///
    /// An update replaces an operator's whole set of descriptors, so this is what tells a paired
    /// forward whether the program it compares against is the same compilation (the key it served
    /// with) or another one, compiled for a descriptor the serving generation never had.
    pub fn keys(&self, operator: &'static str) -> impl Iterator<Item = &str> {
        self.kernels
            .keys()
            .filter(move |(name, _)| *name == operator)
            .map(|(_, descriptor)| descriptor.as_str())
    }

    /// Every kernel of the generation, as (operator, descriptor key, kernel).
    pub fn iter(&self) -> impl Iterator<Item = (&'static str, &str, &Arc<Image>)> {
        self.kernels
            .iter()
            .map(|((operator, descriptor), kernel)| (*operator, descriptor.as_str(), kernel))
    }
}

impl std::fmt::Debug for Generation {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Generation")
            .field("number", &self.number)
            .field("kernels", &self.len())
            .finish()
    }
}
