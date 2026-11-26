//! A thread's registry: the precompiled `evoserve-builtins` module and the deployment's module,
//! executing through one unified wasm path over one `evoserve_core::Registry`, each module's
//! instance naming base objects only by the handles of its own `evoserve_core::Handles` table.

use std::time::Instant as Clock;

use evoserve::abi;
use evoserve_core::Registry as CoreRegistry;
use serde::Serialize;
use serde::de::DeserializeOwned;
use wasmtime::Store;

use crate::instance::{
    Budget, Entry, Module, Origin, Span, StoreState, arm_budget, classify_trap, exchange,
    instantiate_and_run_main, new_store, observe, respond, shared_linker,
};
use crate::mount_table::MountTable;
use crate::objects::Objects;
use crate::{Error, Result};

/// The interface of kernels, whose faults the registry takes down itself: a kernel runs inside
/// another registration's call or the base's, neither of which can attribute its fault.
pub(crate) const KERNEL: &str = "Kernel";

/// The unified package registry of one host thread: `evoserve-builtins` layered underneath an
/// optional deployment module in a single wasmtime `Store`.
///
/// - Each module's instance has a handle table of its own in [`Objects`]
///   (`evoserve_core::Handles`): it reaches only what the base lent it (the services, lent when it
///   started, until it ends; what a call lends it, for the call), what it made, and the
///   arguments another instance's call lends on to it for that call; a number means nothing
///   outside the table of the instance that holds it.
/// - Both modules register into one `evoserve_core::Registry<Entry>`, sealed immediately after
///   their `main` functions return (`Fault::Sealed`).
/// - On a post-commit fault, [`Self::unregister`] removes the faulted registration so the key
///   immediately resolves to what it covered (typically `evoserve-builtins`). A kernel of the
///   deployment's module that faults is taken down by the registry itself ([`Self::take_down`]),
///   whichever registration's call it faulted in: the base's own kernel call, or a built-in
///   model's, which no caller of the model can attribute. The deployment's instance that trapped
///   is ended until [`Self::reinstantiate_deployment`] loads a fresh one under the same table, so
///   every registration it covered stays beneath it and every registration taken down stays
///   down.
pub struct Registry {
    store: Store<StoreState>,
    deployment_module: Option<Module>,
    budget: Budget,
    deployment_ended: Option<Error>,
    /// What the deployment's `main` registered, in order: what a fresh instance of the module
    /// must register again for the table's entries to name its code.
    deployment_registered: Vec<(String, String, Entry)>,
    /// The `(interface, key)` of every registration taken down after its fault, in order
    /// ([`Self::taken_down`]).
    taken_down: Vec<(String, String)>,
    /// The fuel, WebAssembly instructions, the calls through the registry consumed since
    /// [`Self::take_fuel`] last read it.
    fuel_used: u64,
}

impl Registry {
    /// Creates a registry of the built-in packages' module `builtins` (`evoserve-builtins`, built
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
        let builtins_registered = std::mem::take(&mut store.data_mut().registered);
        if let Some(deployment) = deployment {
            instantiate_and_run_main(&mut store, linker, deployment, Origin::Deployment, budget)?;
        }
        store.data_mut().table.seal();
        let deployment_registered = std::mem::take(&mut store.data_mut().registered);

        // Every registration is mounted at its path in the order the table took it, so each
        // mount point covers what the table's path covers.
        let state = store.data_mut();
        for (interface, key, entry) in builtins_registered.iter().chain(&deployment_registered) {
            let implementation = state.implementations.len() as u64;
            state.implementations.push(*entry);
            state
                .mount_table
                .mount(interface, key, implementation)
                .map_err(|refusal| {
                    Error::Load(format!(
                        "the {interface} registered at `{key}` is not mounted: {refusal:?}"
                    ))
                })?;
        }

        Ok(Self {
            store,
            deployment_module: deployment.cloned(),
            budget,
            deployment_ended: None,
            deployment_registered,
            taken_down: Vec::new(),
            fuel_used: 0,
        })
    }

    /// The sealed registration table (builtins + deployment).
    pub fn table(&self) -> &CoreRegistry<Entry> {
        &self.store.data().table
    }

    /// The base objects and the handle tables of both modules' instances, as the module
    /// instance whose code ran last.
    pub fn objects(&self) -> &Objects {
        &self.store.data().objects
    }

    /// Mutable access to the base objects and the handle tables, as the module instance whose
    /// code ran last: the one a call returned from, whose outputs the base takes.
    pub fn objects_mut(&mut self) -> &mut Objects {
        &mut self.store.data_mut().objects
    }

    /// Mutable access to the base objects and the handle tables, as the module instance whose
    /// implementation of `interface` covers `key`: what the base lends from here on is lent to
    /// that instance, for the call of it the base makes next. Where nothing covers `key`, as the
    /// instance whose code ran last (the call fails unresolved).
    pub fn objects_for(&mut self, interface: &str, key: &str) -> &mut Objects {
        let state = self.store.data_mut();
        if let Some(origin) = state
            .table
            .resolve(interface, key)
            .map(|entry| entry.origin)
        {
            state.activate(origin);
        }
        &mut state.objects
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

    /// The fuel the calls through the registry ([`Self::invoke`], [`Self::lease`]) consumed since
    /// this was last asked: the WebAssembly instructions the modules ran for them, the calls they
    /// lent on to other registrations included and host functions excluded. Observation only.
    pub fn take_fuel(&mut self) -> u64 {
        std::mem::take(&mut self.fuel_used)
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
    /// module (as opposed to `evoserve-builtins`).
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

    /// Removes the currently active implementation for `(interface, key)`: its mount point is
    /// unmounted, which the permission map accepts only while no decision holds a share of it
    /// ([`MountTable`]); a refused unmount removes nothing.
    ///
    /// Returns `true` if another implementation underneath now covers `(interface, key)` (for
    /// example, `evoserve-builtins`), or `false` if the key is now uncovered.
    pub fn unregister(&mut self, interface: &str, key: &str) -> bool {
        if let Some(path) = self.covering(interface, key) {
            let state = self.store.data_mut();
            match state.mount_table.unmount(interface, &path) {
                Ok(_) => {
                    state.table.unregister(interface, &path);
                }
                Err(refusal) => {
                    tracing::warn!(
                        interface,
                        path,
                        ?refusal,
                        "the mount point is not unmounted"
                    );
                }
            }
        }
        self.resolves(interface, key)
    }

    /// Takes down the implementation in effect for `(interface, key)` after its fault:
    /// unregistered when another registration covers `key` once it is gone, so `key` resolves to
    /// what it covered from here on; kept when it covered nothing, its module's instance to be
    /// loaded again under it ([`Self::reinstantiate_deployment`]), which serves the key again as
    /// the same package's fresh instance. Returns
    /// whether it was unregistered; a registry built again from the same modules takes down the
    /// same registrations by the same calls ([`Self::taken_down`]).
    pub fn take_down(&mut self, interface: &str, key: &str) -> bool {
        let Some(path) = self.covering(interface, key) else {
            return false;
        };
        let mut without = self.store.data().table.clone();
        let covered = without.unregister(interface, key).is_some()
            && without.resolve(interface, key).is_some();
        // Taking an implementation down unmounts it, which needs the whole of its mount point.
        let covered = covered
            && self
                .store
                .data_mut()
                .mount_table
                .unmount(interface, &path)
                .is_ok();
        if covered {
            self.store.data_mut().table = without;
            self.taken_down.push((interface.to_owned(), key.to_owned()));
        }
        covered
    }

    /// Calls method `method` of the implementation of `interface` covering `key` on `input`, as
    /// [`Self::invoke`] does, under a lease of a share of its mount point ([`MountTable::lease`]):
    /// the base lends a decision this way, so that the implementation is replaced only once the
    /// decision returned.
    ///
    /// A call that ends without an answer (a trap, a boundary fault, exhausted fuel or a passed
    /// deadline, or a call into an instance that ended) expires its lease: the mount point falls
    /// back to the implementation it covered, which serves `key` from the next call on. An
    /// implementation's error is an answer.
    ///
    /// # Errors
    ///
    /// As [`Self::invoke`]; and [`Error::Ended`] when the mount point lends no share.
    pub fn lease(
        &mut self,
        interface: &str,
        key: &str,
        method: u32,
        input: &[u8],
    ) -> Result<Vec<u8>> {
        let (path, entry) = self
            .store
            .data()
            .table
            .resolve_with_path(interface, key)
            .map(|(path, entry)| (path.to_owned(), *entry))
            .ok_or_else(|| Error::Unresolved {
                interface: interface.to_owned(),
                key: key.to_owned(),
            })?;
        let state = self.store.data_mut();
        let lease = state
            .mount_table
            .lease(interface, &path)
            .map_err(|refusal| {
                Error::Ended(format!(
                    "the mount point of the {interface} at `{path}` lends no share: {refusal:?}"
                ))
            })?;
        // The mount point names the registration the table resolves: both took the same
        // registrations in the same order, and both unmount together.
        if state.implementations.get(lease.implementation() as usize) != Some(&entry) {
            let revealed = state.mount_table.returned(lease);
            self.fall_back(revealed);
            return Err(Error::Ended(format!(
                "the mount point of the {interface} at `{path}` names another registration than \
                 the table"
            )));
        }

        let result = self.invoke(interface, key, method, input);

        let state = self.store.data_mut();
        let revealed = match &result {
            Err(Error::Fault(_) | Error::Ended(_)) => state.mount_table.expired(lease),
            _ => state.mount_table.returned(lease),
        };
        self.fall_back(revealed);
        result
    }

    /// The mount points that fell back: the table unregisters each one's implementation, so its
    /// path resolves to what the mount point now names.
    fn fall_back(&mut self, revealed: Vec<crate::mount_table::Revealed>) {
        for (interface, path, implementation) in revealed {
            tracing::warn!(
                interface,
                path,
                revealed = ?implementation,
                "a call ended without an answer: its mount point falls back"
            );
            self.store.data_mut().table.unregister(&interface, &path);
            self.taken_down.push((interface, path));
        }
    }

    /// The mount points of this registry's registrations on the permission map.
    pub fn mount_table(&self) -> &MountTable {
        &self.store.data().mount_table
    }

    /// The `(interface, key)` of every registration this registry took down, in order: what a
    /// registry built again from the same modules (a model's instance reloaded over its cached
    /// tensors) takes down again, so a faulted implementation stays down.
    pub fn taken_down(&self) -> &[(String, String)] {
        &self.taken_down
    }

    /// Loads a fresh instance of the deployment's module in place of the one that trapped, under
    /// the registration table as it stands: every built-in registration a deployment
    /// registration covers stays beneath it, every registration taken down stays down, and the
    /// key that covered nothing is served again by the fresh instance. The fresh instance's
    /// `main` must register exactly what the first one did, so the table's entries name the same
    /// code of it; one that registers otherwise is refused and the deployment's instance stays
    /// ended.
    ///
    /// # Errors
    ///
    /// [`Error::Load`] if no deployment module was provided, its instantiation or `main` fails,
    /// or its `main` registers otherwise than the first instance's did.
    pub fn reinstantiate_deployment(&mut self) -> Result<()> {
        let Some(module) = self.deployment_module.clone() else {
            return Err(Error::Load("no deployment module is loaded".to_owned()));
        };
        let linker = shared_linker()?;

        // The fresh `main` registers into a table of its own; the serving table stays as it is.
        let previous = self.store.data().deployment_exports.clone();
        let table = std::mem::replace(&mut self.store.data_mut().table, CoreRegistry::new());
        self.store.data_mut().registered.clear();
        let loaded = instantiate_and_run_main(
            &mut self.store,
            linker,
            &module,
            Origin::Deployment,
            self.budget,
        );
        let state = self.store.data_mut();
        state.table = table;
        let registered = std::mem::take(&mut state.registered);

        let refused = match loaded {
            Err(error) => Some(error),
            Ok(_) if registered != self.deployment_registered => Some(Error::Load(
                "the deployment's module registers otherwise when it is loaded again, so the \
                 registrations of its first instance name no code of the new one"
                    .to_owned(),
            )),
            Ok(_) => None,
        };
        if let Some(error) = refused {
            state.deployment_exports = previous;
            return Err(error);
        }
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
        self.store.data_mut().activate(entry.origin);
        self.store.data_mut().fault = None;
        self.store.data_mut().panic = None;
        self.store.data_mut().unwound = None;

        let start = observed.then(Clock::now);
        self.store.data_mut().calls.push(entry);
        let result = exchange(&mut self.store, &exports, entry, method, input);
        self.store.data_mut().calls.pop();
        // The call consumed what its budget armed less what is left; a call that ran out of fuel
        // consumed all of it.
        let left = self.store.get_fuel().unwrap_or(0);
        self.fuel_used = self
            .fuel_used
            .saturating_add(self.budget.fuel.saturating_sub(left));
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
                // The trap unwound the deployment's instance when it ran in it, or in a kernel
                // of it the call launched; the innermost such kernel is the registration at
                // fault, and a kernel called by the base is at fault itself.
                let unwound = self.store.data_mut().unwound.take();
                if entry.origin == Origin::Deployment || unwound.is_some() {
                    self.deployment_ended = Some(classified.clone());
                }
                let faulted = unwound.or_else(|| {
                    (entry.origin == Origin::Deployment && interface == KERNEL)
                        .then(|| key.to_owned())
                });
                if let Some(kernel) = faulted {
                    self.take_down(KERNEL, &kernel);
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

    /// Ends every handle lent for the completed call, whichever instance it was lent to.
    pub fn end_call(&mut self) {
        self.store.data_mut().objects.end_call();
    }

    /// Ends every instance's right to write each handle of `interface` it holds until it ends.
    pub fn downgrade_owned(&mut self, interface: &'static str) {
        self.store.data_mut().objects.downgrade_owned(interface);
    }
}
