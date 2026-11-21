//! A thread's registry: the precompiled `uniserve-builtins` module and the deployment's module,
//! executing through one unified wasm path over one `uniserve_core::Registry` and one
//! `uniserve_core::Handles` table.

use std::time::Instant as Clock;

use serde::Serialize;
use serde::de::DeserializeOwned;
use uniserve::abi;
use uniserve_core::Registry as CoreRegistry;
use wasmtime::Store;

use crate::instance::{
    Budget, Entry, Module, Origin, Span, StoreState, arm_budget, classify_trap, exchange,
    instantiate_and_run_main, new_store, observe, respond, shared_linker,
};
use crate::objects::Objects;
use crate::{Error, Result};

/// The unified package registry of one host thread: `uniserve-builtins` layered underneath an
/// optional deployment module in a single wasmtime `Store`.
///
/// - Both modules share one [`Objects`] handle table (`uniserve_core::Handles`).
/// - Both modules register into one `uniserve_core::Registry<Entry>`, sealed immediately after
///   their `main` functions return (`Fault::Sealed`).
/// - On a post-commit fault, [`Self::unregister`] removes the faulted registration so the key
///   immediately resolves to what it covered (typically `uniserve-builtins`). When the removed
///   registration covered nothing beneath and the deployment instance trapped,
///   [`Self::reinstantiate_deployment`] reloads a fresh deployment instance in place.
pub struct Registry {
    store: Store<StoreState>,
    deployment_module: Option<Module>,
    budget: Budget,
    deployment_ended: Option<Error>,
}

impl Registry {
    /// Creates a registry of the built-in packages' module `builtins` (`uniserve-builtins`, built
    /// from its source like a deployment's) and an optional `deployment` module, backed by
    /// `objects` and bounded by `budget`.
    ///
    /// # Errors
    ///
    /// [`Error::Load`] if instantiating either module, linking, or either `main` fails.
    pub fn with_builtins(
        builtins: &Module,
        deployment: Option<&Module>,
        objects: Objects,
        budget: Budget,
    ) -> Result<Self> {
        Self::new(Some(builtins), deployment, objects, budget)
    }

    /// Creates a registry from explicit `builtins` and `deployment` modules (either may be `None`).
    ///
    /// # Errors
    ///
    /// [`Error::Load`] if instantiation, linking, or either module's `main` fails.
    pub fn new(
        builtins: Option<&Module>,
        deployment: Option<&Module>,
        objects: Objects,
        budget: Budget,
    ) -> Result<Self> {
        let linker = shared_linker()?;
        let mut store = new_store(objects, budget)?;

        if let Some(builtins) = builtins {
            instantiate_and_run_main(&mut store, linker, builtins, Origin::Builtin, budget)?;
        }
        if let Some(deployment) = deployment {
            instantiate_and_run_main(&mut store, linker, deployment, Origin::Deployment, budget)?;
        }
        store.data_mut().table.seal();

        Ok(Self {
            store,
            deployment_module: deployment.cloned(),
            budget,
            deployment_ended: None,
        })
    }

    /// The sealed registration table (builtins + deployment).
    pub fn table(&self) -> &CoreRegistry<Entry> {
        &self.store.data().table
    }

    /// The base objects and handle table shared by both modules.
    pub fn objects(&self) -> &Objects {
        &self.store.data().objects
    }

    /// Mutable access to the base objects and handle table.
    pub fn objects_mut(&mut self) -> &mut Objects {
        &mut self.store.data_mut().objects
    }

    /// Hands every span closed by calls through this registry to `observer`.
    pub fn observe(&mut self, observer: impl FnMut(&Span) + Send + 'static) {
        self.store.data_mut().observer = Some(Box::new(observer));
    }

    /// Updates the per-call wasmtime instruction fuel budget for subsequent invocations without
    /// rebuilding or re-instantiating the loaded modules.
    pub fn set_fuel(&mut self, fuel: u64) {
        self.budget.fuel = fuel;
    }

    /// Whether an implementation of `interface` covers `key`.
    pub fn resolves(&self, interface: &str, key: &str) -> bool {
        self.store.data().table.resolve(interface, key).is_some()
    }

    /// The registered path of `interface` that currently covers `key`.
    pub fn covering(&self, interface: &str, key: &str) -> Option<String> {
        self.store
            .data()
            .table
            .resolve_with_path(interface, key)
            .map(|(path, _)| path.to_owned())
    }

    /// Whether the currently resolving entry for `(interface, key)` belongs to the deployment
    /// module (as opposed to `uniserve-builtins`).
    pub fn resolves_in_deployment(&self, interface: &str, key: &str) -> bool {
        self.store
            .data()
            .table
            .resolve(interface, key)
            .is_some_and(|entry| entry.origin == Origin::Deployment)
    }

    /// Whether the deployment module registered any entry for `interface`.
    pub fn deployment_registers(&self, interface: &str) -> bool {
        self.store
            .data()
            .table
            .all(interface)
            .any(|(_, entry)| entry.origin == Origin::Deployment)
    }

    /// Every currently active key of `interface`, sorted and deduplicated.
    pub fn keys(&self, interface: &str) -> Vec<String> {
        self.store
            .data()
            .table
            .all(interface)
            .map(|(key, _)| key.to_owned())
            .collect()
    }

    /// Why the deployment instance ended, if it trapped.
    pub fn deployment_ended(&self) -> Option<String> {
        self.deployment_ended.as_ref().map(ToString::to_string)
    }

    /// Removes the currently active implementation for `(interface, key)`.
    ///
    /// Returns `true` if another implementation underneath now covers `(interface, key)` (for
    /// example, `uniserve-builtins`), or `false` if the key is now uncovered.
    pub fn unregister(&mut self, interface: &str, key: &str) -> bool {
        self.store.data_mut().table.unregister(interface, key);
        self.resolves(interface, key)
    }

    /// Reloads a fresh deployment instance in place when the previous deployment instance trapped
    /// and its key covered nothing beneath.
    ///
    /// # Errors
    ///
    /// [`Error::Load`] if no deployment module was provided or re-instantiation fails.
    pub fn reinstantiate_deployment(&mut self) -> Result<()> {
        let Some(module) = self.deployment_module.clone() else {
            return Err(Error::Load("no deployment module is loaded".to_owned()));
        };
        // Rebuild the deployment layer cleanly in a fresh unsealed table containing the builtins
        // layer first, then the re-instantiated deployment layer.
        let mut table = CoreRegistry::new();
        for interface in self
            .store
            .data()
            .table
            .interfaces()
            .map(str::to_owned)
            .collect::<Vec<_>>()
        {
            for (key, entry) in self
                .store
                .data()
                .table
                .all(&interface)
                .filter(|(_, entry)| entry.origin == Origin::Builtin)
                .map(|(key, entry)| (key.to_owned(), *entry))
                .collect::<Vec<_>>()
            {
                let _ = table.register(&interface, &key, entry);
            }
        }
        self.store.data_mut().table = table;
        let linker = shared_linker()?;
        instantiate_and_run_main(
            &mut self.store,
            linker,
            &module,
            Origin::Deployment,
            self.budget,
        )?;
        self.store.data_mut().table.seal();
        self.deployment_ended = None;
        Ok(())
    }

    /// Calls method `method` of the implementation of `interface` covering `key` on `input`.
    pub fn invoke(
        &mut self,
        interface: &str,
        key: &str,
        method: u32,
        input: &[u8],
    ) -> Result<Vec<u8>> {
        let observed = self.store.data().observer.is_some();
        let (path, entry) = if observed {
            let (path, entry) = self
                .store
                .data()
                .table
                .resolve_with_path(interface, key)
                .ok_or_else(|| Error::Unresolved {
                    interface: interface.to_owned(),
                    key: key.to_owned(),
                })?;
            (Some(path.to_owned()), *entry)
        } else {
            let entry = self
                .store
                .data()
                .table
                .resolve(interface, key)
                .copied()
                .ok_or_else(|| Error::Unresolved {
                    interface: interface.to_owned(),
                    key: key.to_owned(),
                })?;
            (None, entry)
        };

        if entry.origin == Origin::Deployment
            && let Some(ended) = &self.deployment_ended
        {
            return Err(ended.clone());
        }
        let exports = self
            .store
            .data()
            .exports(entry.origin)
            .ok_or_else(|| Error::Unresolved {
                interface: interface.to_owned(),
                key: key.to_owned(),
            })?;

        arm_budget(&mut self.store, self.budget)?;
        self.store.data_mut().active_origin = entry.origin;
        self.store.data_mut().fault = None;
        self.store.data_mut().panic = None;

        let start = observed.then(Clock::now);
        let result = exchange(&mut self.store, &exports, entry, method, input);
        if let Some(start) = start {
            let span = Span {
                interface: interface.to_owned(),
                key: path.unwrap_or_default(),
                method,
                module: entry.origin == Origin::Deployment,
                start,
                end: Clock::now(),
            };
            observe(self.store.data_mut(), &span);
        }

        match result {
            Ok(message) => respond(&message),
            Err(error) => {
                let classified = classify_trap(self.store.data_mut(), &error);
                if entry.origin == Origin::Deployment {
                    self.deployment_ended = Some(classified.clone());
                }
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
            Error::Call(format!(
                "{interface}::{method} at `{key}` responded {error}"
            ))
        })
    }

    /// Ends every handle lent for the completed call.
    pub fn end_call(&mut self) {
        self.store.data_mut().objects.end_call();
    }

    /// Downgrades every owned handle of `interface` to `Access::Read`.
    pub fn downgrade_owned(&mut self, interface: &'static str) {
        self.store.data_mut().objects.downgrade_owned(interface);
    }
}
