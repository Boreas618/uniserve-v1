//! A thread's registry: the built-in packages and the deployment's module, as one table.

use serde::Serialize;
use serde::de::DeserializeOwned;
use uniserve::abi;
use uniserve::host::{Host, native};

use crate::instance::{Budget, Instance, Module};
use crate::table::{Native, Table};
use crate::{Error, Result};

/// A built-in package: its `register`, which the base runs natively to register what it
/// implements, before the deployment registers anything.
pub type Builtin = fn();

/// The implementations a thread of the base calls: the built-in packages', registered natively
/// on the thread first, and the deployment module's, registered by its `main` in an instance of
/// the thread's own.
///
/// A lookup takes the registration at the most specific path of either table; at one path the
/// deployment's covers the built-in one, as a later registration covers an earlier one. Built-in
/// implementations run natively with `host` responding to their calls to the base; the module's run
/// in its instance under its fuel ([`Instance`]).
pub struct Registry<H: Host> {
    builtins: Table<Native>,
    /// The host built-in implementations call the base through.
    host: H,
    module: Option<Instance<H>>,
}

impl<H: Host> Registry<H> {
    /// The registry of `builtins` and of `module`, each side served by its own host made by
    /// `host`.
    ///
    /// # Errors
    ///
    /// What instantiating the module and running its `main` fails with ([`Instance::new`]).
    pub fn new(
        builtins: &[Builtin],
        module: Option<&Module>,
        mut host: impl FnMut() -> H,
        budget: Budget,
    ) -> Result<Self> {
        let mut table = Table::new();
        let mut registrar = |interface: &str, key: &str, entry: usize, dispatch| {
            table.insert(interface, key, Native { entry, dispatch });
        };
        native::registering(&mut registrar, || {
            for register in builtins {
                register();
            }
        });

        let module = match module {
            Some(module) => Some(Instance::new(module, host(), budget)?),
            None => None,
        };
        Ok(Self {
            builtins: table,
            host: host(),
            module,
        })
    }

    /// The host built-in implementations call the base through.
    pub fn host(&self) -> &H {
        &self.host
    }

    /// The host built-in implementations call the base through.
    pub fn host_mut(&mut self) -> &mut H {
        &mut self.host
    }

    /// The deployment module's instance, when the deployment has one.
    pub fn module(&mut self) -> Option<&mut Instance<H>> {
        self.module.as_mut()
    }

    /// Calls `f` on every host backing this registry: the built-in host, and the deployment
    /// module's host when a deployment module is loaded.
    pub fn each_host_mut(&mut self, mut f: impl FnMut(&mut H)) {
        f(&mut self.host);
        if let Some(module) = self.module.as_mut() {
            f(module.host_mut());
        }
    }

    /// Whether an implementation of `interface` covers `key`.
    pub fn resolves(&self, interface: &str, key: &str) -> bool {
        self.builtins.resolve(interface, key).is_some()
            || self
                .module
                .as_ref()
                .is_some_and(|module| module.table().resolve(interface, key).is_some())
    }

    /// The key of the implementation of `interface` that covers `key`: the most specific one it is
    /// registered at, of the built-in ones and the module's.
    pub fn covering(&self, interface: &str, key: &str) -> Option<String> {
        let builtin = self.builtins.resolve(interface, key).map(|(path, _)| path);
        let module = self
            .module
            .as_ref()
            .and_then(|module| module.table().resolve(interface, key))
            .map(|(path, _)| path);

        match (builtin, module) {
            (Some(built), Some(deployed)) if built.len() > deployed.len() => Some(built.to_owned()),
            (_, Some(deployed)) => Some(deployed.to_owned()),
            (built, None) => built.map(str::to_owned),
        }
    }

    /// Every key some implementation of `interface` is registered at, the built-in ones and the
    /// module's, each once.
    pub fn keys(&self, interface: &str) -> Vec<String> {
        let mut keys: Vec<String> = self
            .builtins
            .all(interface)
            .map(|(key, _)| key.to_owned())
            .collect();
        if let Some(module) = &self.module {
            keys.extend(module.table().all(interface).map(|(key, _)| key.to_owned()));
        }
        keys.sort();
        keys.dedup();
        keys
    }

    /// Calls method `method` of the implementation of `interface` that covers `key` on the
    /// message `input`, and returns the message of its result's value.
    ///
    /// # Errors
    ///
    /// As [`Instance::invoke`] for the module's implementation; [`Error::Call`] for an error a
    /// built-in implementation returned.
    pub fn invoke(
        &mut self,
        interface: &str,
        key: &str,
        method: u32,
        input: &[u8],
    ) -> Result<Vec<u8>> {
        let builtin = self
            .builtins
            .resolve(interface, key)
            .map(|(path, entry)| (path.len(), entry));
        let module = self
            .module
            .as_ref()
            .and_then(|module| module.table().resolve(interface, key))
            .map(|(path, _)| path.len());

        // The most specific path wins; at one path the module's registration is the later.
        match (builtin, module) {
            (Some((built, entry)), deployed) if deployed.is_none_or(|path| path < built) => {
                let message = native::enter(&mut self.host, || {
                    (entry.dispatch)(entry.entry, method, input)
                });
                crate::instance::respond(&message)
            }
            (_, Some(_)) => match self.module.as_mut() {
                Some(module) => module.invoke(interface, key, method, input),
                None => Err(Error::Unresolved {
                    interface: interface.to_owned(),
                    key: key.to_owned(),
                }),
            },
            _ => Err(Error::Unresolved {
                interface: interface.to_owned(),
                key: key.to_owned(),
            }),
        }
    }

    /// [`Self::invoke`] with the arguments `arguments` and a result of type `R`.
    ///
    /// # Errors
    ///
    /// As [`Self::invoke`], and [`Error::Call`] for a result that is not an `R`'s message.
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
}
