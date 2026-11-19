//! One generation of loaded kernels.
//!
//! A runner holds the generation it is serving and, during an update, the one it is switching to.
//! A generation is immutable: the registry its calls resolve kernels in ([`crate::call`]) and the
//! modules it loaded, by the key the compile cache stores each under ([`crate::compute::module`]).
//! The next generation is built from the current one ([`Generation::next`]) with the modules it
//! adds, so every module both hold stays the same loaded `Arc<Image>`, and the modules of a
//! replaced generation unload when the last `Arc` to them drops.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use compile::{Build, Key};

use crate::kernel::Image;
use crate::registry::Registry;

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

/// The kernels one runner may launch: a registry and the modules its calls reach.
///
/// Built once and then read-only; an update builds the successor with [`Self::next`] and hands
/// it to the runner at a step boundary.
pub struct Generation {
    number: u64,
    /// The kernels a call resolves among ([`crate::call`]).
    registry: Arc<Registry>,
    /// The modules this generation loaded, by key ([`crate::compute::module`]).
    modules: HashMap<Key, Arc<Image>>,
    /// What a module's key is computed against: the toolchain and the device this generation's
    /// modules are compiled for.
    build: Option<Arc<Build>>,
}

impl Generation {
    /// The generation numbered `number`, resolving its calls in the process's base registry
    /// ([`set_base`]) and holding no module yet.
    pub fn new(number: u64) -> Self {
        let base = BASE
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
            .unwrap_or_else(|| (Arc::new(Registry::new()), None));
        Self {
            number,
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

    /// The generation's number, which graph capture and release carry.
    pub const fn number(&self) -> u64 {
        self.number
    }

    /// Whether every module the launch entry `key` of `operator` names is loaded in this
    /// generation: the entry of a call ([`crate::call`]) is the path it resolved to, its kernel's
    /// identity and the key of every module its launch reached. A kernel of the deployment's
    /// module (identity [`crate::PACKAGE`]) is the module's, registered at any path of any
    /// operator, the operators the module itself declares among them, so its entry is held once
    /// its modules are; a kernel of any other identity is held only where this generation's
    /// registry covers the operator.
    pub fn contains(&self, operator: &'static str, key: &str) -> bool {
        self.resolves(operator, key)
            && key
                .split(' ')
                .skip(2)
                .all(|word| Key::parse(word).is_ok_and(|key| self.modules.contains_key(&key)))
    }

    /// The loaded images a launch of `operator` with the launch entry `key` runs: the modules
    /// the entry names that this generation loaded, in the entry's order.
    pub fn images(&self, operator: &'static str, key: &str) -> Vec<Arc<Image>> {
        if !self.resolves(operator, key) {
            return Vec::new();
        }
        key.split(' ')
            .skip(2)
            .filter_map(|word| Key::parse(word).ok())
            .filter_map(|key| self.modules.get(&key).cloned())
            .collect()
    }

    /// Whether a call of `operator` with the launch entry `key` resolves to a kernel here: a
    /// kernel of the deployment's module, which its own instance resolves, or one this
    /// generation's registry covers.
    fn resolves(&self, operator: &str, key: &str) -> bool {
        key.split(' ').nth(1) == Some(crate::PACKAGE) || self.registry.covers(operator)
    }

    /// The generation numbered `number` with this one's registry, build and modules: what an
    /// update adds its modules to ([`Self::with_modules`]).
    pub fn next(&self, number: u64) -> Generation {
        Generation {
            number,
            registry: Arc::clone(&self.registry),
            modules: self.modules.clone(),
            build: self.build.clone(),
        }
    }
}

impl std::fmt::Debug for Generation {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Generation")
            .field("number", &self.number)
            .field("modules", &self.modules.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::Generation;
    use crate::registry::Registry;

    /// A kernel the deployment's module registers is held by a generation whose registry covers
    /// none of its operator, an operator the module declares itself, once the modules its launch
    /// reached are loaded; an entry of another identity is not.
    #[test]
    fn a_generation_holds_the_kernels_of_the_deployment_module() {
        let generation = Generation::new(1).with_registry(Arc::new(Registry::new()));
        let unloaded = "a".repeat(64);

        assert!(generation.contains("hc_expand", "hc_expand package"));
        assert!(generation.contains("range_marker", "range_marker/attention package"));
        assert!(!generation.contains("hc_expand", &format!("hc_expand package {unloaded}")));
        assert!(!generation.contains("hc_expand", "hc_expand built-in"));
        assert!(
            generation
                .images("hc_expand", "hc_expand package")
                .is_empty()
        );
    }
}
