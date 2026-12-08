//! A thread's registry: the precompiled `hlse-builtins` module and the deployment's module,
//! executing through one unified wasm path over one `hlse_core::Registry`, each module's
//! instance naming base objects only by the handles of its own `hlse_core::Handles` table.

use std::time::Instant as Clock;

use hlse::abi;
use hlse_core::Registry as CoreRegistry;
use serde::Serialize;
use serde::de::DeserializeOwned;
use wasmtime::Store;

use crate::instance::{
    Budget, Entry, KERNEL, Module, Origin, Span, StoreState, arm_budget, classify_trap,
    exchange_respond, new_store, observe, shared_linker,
};
use crate::mount_table::MountTable;
use crate::objects::Objects;
use crate::{Error, Result};

/// The unified package registry of one host thread: `hlse-builtins` layered underneath an
/// optional deployment module in a single wasmtime `Store`.
///
/// - Each module's instance has a handle table of its own in [`Objects`]
///   (`hlse_core::Handles`): it reaches only what the base lent it (the services, lent when it
///   started, until it ends; what a call lends it, for the call), what it made, and the
///   arguments another instance's call lends on to it for that call; a number means nothing
///   outside the table of the instance that holds it.
/// - Both modules register into one `hlse_core::Registry<Entry>`, sealed immediately after
///   their `main` functions return (`Fault::Sealed`).
/// - On a post-commit fault, [`Self::unregister`] removes the faulted registration so the key
///   immediately resolves to what it covered (typically `hlse-builtins`). A kernel of the
///   deployment's module that faults is taken down by the registry itself ([`Self::take_down`]),
///   whichever registration's call it faulted in: the base's own kernel call, or a built-in
///   model's, which no caller of the model can attribute. The deployment's instance that trapped
///   is ended until [`Self::reinstantiate_deployment`] loads a fresh one under the same table, so
///   every registration it covered stays beneath it and every registration taken down stays
///   down.
pub struct Registry {
    store: Store<StoreState>,
    builtins_module: Option<Module>,
    deployment_module: Option<Module>,
    budget: Budget,
    /// What `builtins`'s `main` registered, in order, checked when rebuilding the store on
    /// [`Self::reinstantiate_deployment`].
    builtins_registered: Vec<(String, String, Entry)>,
    /// What the deployment's `main` registered, in order: what a fresh instance of the module
    /// must register again for the table's entries to name its code.
    deployment_registered: Vec<(String, String, Entry)>,
    /// The fuel, WebAssembly instructions, the calls through the registry consumed since
    /// [`Self::take_fuel`] last read it.
    fuel_used: u64,
}

impl Registry {
    /// Creates a registry of the built-in packages' module `builtins` (`hlse-builtins`, built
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
            builtins.run_main(&mut store, linker, Origin::Builtin, budget)?;
        }
        let builtins_registered = std::mem::take(&mut store.data_mut().registered);
        if let Some(deployment) = deployment {
            deployment.run_main(&mut store, linker, Origin::Deployment, budget)?;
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
            builtins_module: builtins.cloned(),
            deployment_module: deployment.cloned(),
            budget,
            builtins_registered,
            deployment_registered,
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
    /// module (as opposed to `hlse-builtins`).
    pub fn resolves_in_deployment(&self, interface: &str, key: &str) -> bool {
        self.store
            .data()
            .table
            .resolve(interface, key)
            .is_some_and(|entry| entry.origin == Origin::Deployment)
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
        self.store
            .data()
            .deployment_ended
            .as_ref()
            .map(ToString::to_string)
    }

    /// Removes the currently active implementation for `(interface, key)`: its mount point is
    /// unmounted, which the permission map accepts only while no decision holds a share of it
    /// ([`MountTable`]); a refused unmount removes nothing.
    ///
    /// Returns `true` if another implementation underneath now covers `(interface, key)` (for
    /// example, `hlse-builtins`), or `false` if the key is now uncovered.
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
        let covered = without.unregister(interface, &path).is_some()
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
            let state = self.store.data_mut();
            state.table = without;
            state.taken_down.push((interface.to_owned(), path));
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

        let result = self.invoke_inner(interface, key, method, input, Some((interface, &path)));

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
        let state = self.store.data_mut();
        for (interface, path, implementation) in revealed {
            tracing::warn!(
                interface,
                path,
                revealed = ?implementation,
                "a call ended without an answer: its mount point falls back"
            );
            state.table.unregister(&interface, &path);
            state.taken_down.push((interface, path));
        }
    }

    /// The mount points of this registry's registrations on the permission map.
    pub fn mount_table(&self) -> &MountTable {
        &self.store.data().mount_table
    }

    /// The `(interface, path)` of every registration this registry took down, in order: what a
    /// registry built again from the same modules (a model's instance reloaded over its cached
    /// tensors) takes down again, so a faulted implementation stays down.
    pub fn taken_down(&self) -> &[(String, String)] {
        &self.store.data().taken_down
    }

    /// Loads a fresh instance of the deployment's module in place of the one that trapped, under
    /// the registration table as it stands, in a freshly allocated wasmtime `Store` so the ended
    /// Wasm instance and its linear memory are reclaimed rather than accumulating against
    /// `StoreLimits`. On any failure, the previous `Store`, handles, and `deployment_ended` state
    /// are restored atomically.
    ///
    /// # Errors
    ///
    /// [`Error::Load`] if no deployment module was provided, its instantiation or `main` fails,
    /// or its `main` registers otherwise than the first instance's did.
    pub fn reinstantiate_deployment(&mut self) -> Result<()> {
        let Some(deployment_module) = self.deployment_module.clone() else {
            return Err(Error::Load("no deployment module is loaded".to_owned()));
        };
        let linker = shared_linker()?;

        // Move host state into a fresh `Store` while preserving the old handle-table slots so a
        // failed rebuild can roll back without disturbing the old store or `builtins` handles.
        let (
            objects,
            serving_table,
            observer,
            mount_table,
            implementations,
            taken_down,
            prev_ended,
            old_builtin_slot,
            old_deploy_slot,
            prev_active,
        ) = {
            let old = self.store.data_mut();
            (
                std::mem::replace(&mut old.objects, Objects::empty()),
                std::mem::replace(&mut old.table, CoreRegistry::new()),
                old.observer.take(),
                std::mem::take(&mut old.mount_table),
                std::mem::take(&mut old.implementations),
                std::mem::take(&mut old.taken_down),
                old.deployment_ended.take(),
                old.instance(Origin::Builtin),
                old.instance(Origin::Deployment),
                old.active_origin,
            )
        };

        let mut fresh_store = match new_store(objects, self.budget) {
            Ok(store) => store,
            Err(error) => {
                // `new_store` only fails if `crate::engine()` fails, which cannot happen after
                // initial construction; still restore what we took.
                let old = self.store.data_mut();
                old.table = serving_table;
                old.observer = observer;
                old.mount_table = mount_table;
                old.implementations = implementations;
                old.taken_down = taken_down;
                old.deployment_ended = prev_ended;
                return Err(error);
            }
        };

        let mut new_builtin_slot = None;
        let mut new_deploy_slot = None;
        let rebuild: Result<()> = (|| {
            if let Some(builtins) = &self.builtins_module {
                let (_, slot) = builtins.run_main_fresh(
                    &mut fresh_store,
                    linker,
                    Origin::Builtin,
                    self.budget,
                )?;
                new_builtin_slot = Some(slot);
                let registered = std::mem::take(&mut fresh_store.data_mut().registered);
                if registered != self.builtins_registered {
                    return Err(Error::Load(
                        "the built-in module registered otherwise during store rebuild".to_owned(),
                    ));
                }
            }
            fresh_store.data_mut().table = CoreRegistry::new();
            let (_, slot) = deployment_module.run_main_fresh(
                &mut fresh_store,
                linker,
                Origin::Deployment,
                self.budget,
            )?;
            new_deploy_slot = Some(slot);
            let registered = std::mem::take(&mut fresh_store.data_mut().registered);
            if registered != self.deployment_registered {
                return Err(Error::Load(
                    "the deployment's module registers otherwise when it is loaded again, so the \
                     registrations of its first instance name no code of the new one"
                        .to_owned(),
                ));
            }
            Ok(())
        })();

        match rebuild {
            Ok(()) => {
                let state = fresh_store.data_mut();
                if new_builtin_slot.is_some() {
                    state.objects.exit(old_builtin_slot);
                } else {
                    state.set_instance(Origin::Builtin, old_builtin_slot);
                }
                state.objects.exit(old_deploy_slot);
                state.table = serving_table;
                state.observer = observer;
                state.mount_table = mount_table;
                state.implementations = implementations;
                state.taken_down = taken_down;
                state.deployment_ended = None;
                state.activate(prev_active);
                // Dropping the old `Store` reclaims every ended Wasm instance and linear memory.
                self.store = fresh_store;
                Ok(())
            }
            Err(error) => {
                let mut objects =
                    std::mem::replace(&mut fresh_store.data_mut().objects, Objects::empty());
                if let Some(slot) = new_builtin_slot {
                    objects.exit(slot);
                }
                if let Some(slot) = new_deploy_slot {
                    objects.exit(slot);
                }
                let old = self.store.data_mut();
                old.objects = objects;
                old.table = serving_table;
                old.observer = observer;
                old.mount_table = mount_table;
                old.implementations = implementations;
                old.taken_down = taken_down;
                old.deployment_ended = prev_ended;
                old.activate(prev_active);
                Err(error)
            }
        }
    }

    /// Calls method `method` of the implementation of `interface` covering `key` on `input`.
    pub fn invoke(
        &mut self,
        interface: &str,
        key: &str,
        method: u32,
        input: &[u8],
    ) -> Result<Vec<u8>> {
        self.invoke_inner(interface, key, method, input, None)
    }

    fn invoke_inner(
        &mut self,
        interface: &str,
        key: &str,
        method: u32,
        input: &[u8],
        leased_point: Option<(&str, &str)>,
    ) -> Result<Vec<u8>> {
        let observed = self.store.data().observer.is_some();
        let (path, entry) = {
            let (path, entry) = self
                .store
                .data()
                .table
                .resolve_with_path(interface, key)
                .ok_or_else(|| Error::Unresolved {
                    interface: interface.to_owned(),
                    key: key.to_owned(),
                })?;
            let keep_path = observed || entry.origin == Origin::Deployment;
            (keep_path.then(|| path.to_owned()), *entry)
        };

        if entry.origin == Origin::Deployment
            && let Some(ended) = self.store.data().deployment_ended.clone()
        {
            return Err(ended);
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
        {
            let state = self.store.data_mut();
            state.activate(entry.origin);
            state.fault = None;
            state.panic = None;
            state.unwound = None;
            state.fuel_accumulated = 0;
        }

        let start = observed.then(Clock::now);
        self.store.data_mut().calls.push(entry);
        let result = exchange_respond(&mut self.store, &exports, entry, method, input);
        self.store.data_mut().calls.pop();
        // The call consumed any fuel accumulated across `replenish_budget` resets plus what its
        // final budget slice consumed.
        let left = self.store.get_fuel().unwrap_or(0);
        let accumulated = self.store.data_mut().fuel_accumulated;
        self.store.data_mut().fuel_accumulated = 0;
        self.fuel_used = self
            .fuel_used
            .saturating_add(accumulated)
            .saturating_add(self.budget.fuel.saturating_sub(left));
        if let Some(start) = start {
            let span = Span {
                interface: interface.to_owned(),
                key: path.clone().unwrap_or_default(),
                method,
                module: entry.origin == Origin::Deployment,
                start,
                end: Clock::now(),
            };
            observe(self.store.data_mut(), &span);
        }

        match result {
            Ok(outcome) => outcome,
            Err(error) => {
                let classified = classify_trap(self.store.data_mut(), &error);
                // The trap unwound the deployment's instance when it ran in it, or in a kernel
                // of it the call launched; the innermost such kernel is the registration at
                // fault, and a kernel called by the base is at fault itself.
                let unwound = self.store.data_mut().unwound.take();
                if entry.origin == Origin::Deployment || unwound.is_some() {
                    self.store.data_mut().deployment_ended = Some(classified.clone());
                }
                let faulted = unwound.or_else(|| {
                    (entry.origin == Origin::Deployment && interface == KERNEL)
                        .then(|| path.unwrap_or_else(|| key.to_owned()))
                });
                // When called through `lease()`, the leased mount point itself is settled by
                // `mount_table.expired(lease)` once the lease is released, avoiding a `NotWhole`
                // unmount collision.
                if let Some(kernel_path) = faulted
                    && leased_point != Some((KERNEL, kernel_path.as_str()))
                {
                    self.take_down(KERNEL, &kernel_path);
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
