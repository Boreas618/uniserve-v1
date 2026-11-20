//! The table of registered implementations and its step-boundary switch.
//!
//! An implementation is registered under `(interface, key)`, where `key` is a path of segments
//! joined by `/`. A registration at a path covers every key below it, and at one path a later
//! registration covers an earlier one. Packages and backends register the same way.
//!
//! Registration is allowed only while the deployment's `main` is running; calling [`Registry::seal`]
//! after `main` returns refuses later registrations (`Fault::Sealed`), so the table is a function
//! of the deployment's source. On a post-commit fault, [`Registry::unregister`] removes the
//! implementation in effect for `(interface, key)` so resolution falls back to what it covered.

use std::collections::BTreeMap;

use crate::fault::Fault;

/// The implementations registered across every interface, by `(interface, key)`.
#[derive(Clone, Debug)]
pub struct Registry<I> {
    /// Per interface, per path, its registrations in the order they were made: the last is in
    /// effect.
    table: BTreeMap<String, BTreeMap<String, Vec<I>>>,
    /// Sealed after `main` returns: further `register` calls are refused.
    sealed: bool,
}

impl<I> Default for Registry<I> {
    fn default() -> Self {
        Self {
            table: BTreeMap::new(),
            sealed: false,
        }
    }
}

impl<I> Registry<I> {
    /// An empty, unsealed table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers `implementation` for `interface` at `key`, covering what was registered there
    /// before.
    ///
    /// # Errors
    ///
    /// [`Fault::Sealed`] if the registry has been sealed after `main` returned.
    pub fn register(
        &mut self,
        interface: &str,
        key: &str,
        implementation: I,
    ) -> Result<(), Fault> {
        if self.sealed {
            return Err(Fault::Sealed {
                interface: interface.to_owned(),
                key: key.to_owned(),
            });
        }
        self.table
            .entry(interface.to_owned())
            .or_default()
            .entry(key.to_owned())
            .or_default()
            .push(implementation);
        Ok(())
    }

    /// Seals the table once `main` has finished registering implementations.
    pub fn seal(&mut self) {
        self.sealed = true;
    }

    /// Whether the table is sealed against further registrations.
    pub fn is_sealed(&self) -> bool {
        self.sealed
    }

    /// The most specific path with a registration for `interface` that covers `key`: `key` itself,
    /// or the longest of its leading `/`-separated segments.
    fn path<'key>(&self, interface: &str, key: &'key str) -> Option<&'key str> {
        let registered = self.table.get(interface)?;
        let mut path = key;

        loop {
            if registered.contains_key(path) {
                return Some(path);
            }

            path = &path[..path.rfind('/')?];
        }
    }

    /// The implementation in effect for `(interface, key)` together with the path it was
    /// registered at: the latest registration at the most specific path that covers `key`.
    pub fn resolve_with_path<'a>(&'a self, interface: &str, key: &str) -> Option<(&'a str, &'a I)> {
        let by_key = self.table.get(interface)?;
        let mut path = key;

        loop {
            if let Some((registered_path, stack)) = by_key.get_key_value(path) {
                return stack
                    .last()
                    .map(|entry| (registered_path.as_str(), entry));
            }

            path = &path[..path.rfind('/')?];
        }
    }

    /// The implementation in effect for `(interface, key)`.
    pub fn resolve(&self, interface: &str, key: &str) -> Option<&I> {
        self.resolve_with_path(interface, key).map(|(_, entry)| entry)
    }

    /// Removes the implementation in effect for `(interface, key)` and returns it. From here on
    /// `(interface, key)` resolves to what that implementation covered: the registration before it
    /// at the same path, or else the one at the next shorter path.
    ///
    /// This is what the base does to a committed implementation that faulted: requests go on with
    /// the implementation it covered, since their state lies in the base.
    pub fn unregister(&mut self, interface: &str, key: &str) -> Option<I> {
        let path = self.path(interface, key)?.to_owned();
        let by_key = self.table.get_mut(interface)?;
        let registrations = by_key.get_mut(&path)?;
        let removed = registrations.pop();

        if registrations.is_empty() {
            by_key.remove(&path);
        }
        if by_key.is_empty() {
            self.table.remove(interface);
        }

        removed
    }

    /// Every currently active registration of `interface`, by path.
    pub fn all(&self, interface: &str) -> impl Iterator<Item = (&str, &I)> {
        self.table
            .get(interface)
            .into_iter()
            .flatten()
            .filter_map(|(key, stack)| stack.last().map(|entry| (key.as_str(), entry)))
    }

    /// Every interface currently holding at least one registration.
    pub fn interfaces(&self) -> impl Iterator<Item = &str> {
        self.table.keys().map(String::as_str)
    }
}

/// What a key is bound to over an update: the side that serves, the side prepared beside it,
/// and, during a trial, the earlier side kept for a rollback.
///
/// ```text
/// prepare -> switch -> trial -> commit or rollback
/// ```
///
/// The caller switches at a step boundary: every call of one step sees one side (R3).
#[derive(Debug)]
pub struct Binding<T> {
    serving: T,
    prepared: Option<T>,
    kept: Option<T>,
}

impl<T> Binding<T> {
    /// A binding that serves `serving`.
    pub fn new(serving: T) -> Self {
        Self {
            serving,
            prepared: None,
            kept: None,
        }
    }

    /// The side that serves.
    pub fn serving(&self) -> &T {
        &self.serving
    }

    /// The side that serves, to call it.
    pub fn serving_mut(&mut self) -> &mut T {
        &mut self.serving
    }

    /// The side prepared beside the serving one, if any.
    pub fn prepared(&self) -> Option<&T> {
        self.prepared.as_ref()
    }

    /// The prepared side, to call it while it prepares.
    pub fn prepared_mut(&mut self) -> Option<&mut T> {
        self.prepared.as_mut()
    }

    /// The side a trial keeps for its rollback, if one is on trial.
    pub fn kept(&self) -> Option<&T> {
        self.kept.as_ref()
    }

    /// Whether a side is on trial.
    pub fn on_trial(&self) -> bool {
        self.kept.is_some()
    }

    /// Prepares `next` beside the serving side; a side prepared earlier and never switched to is
    /// dropped and returned.
    pub fn prepare(&mut self, next: T) -> Option<T> {
        self.prepared.replace(next)
    }

    /// At a step boundary: the prepared side serves, and the side that served is kept until the
    /// commit. Returns whether a side was prepared; a binding on trial does not switch again.
    pub fn switch(&mut self) -> bool {
        if self.kept.is_some() {
            return false;
        }
        let Some(prepared) = self.prepared.take() else {
            return false;
        };

        self.kept = Some(core::mem::replace(&mut self.serving, prepared));
        true
    }

    /// Ends the trial in favour of the serving side: the kept side is released and returned.
    pub fn commit(&mut self) -> Option<T> {
        self.kept.take()
    }

    /// At a step boundary: the kept side serves again and the side on trial is returned; a
    /// prepared side that never served is dropped and returned instead.
    pub fn rollback(&mut self) -> Option<T> {
        match self.kept.take() {
            Some(kept) => Some(core::mem::replace(&mut self.serving, kept)),
            None => self.prepared.take(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lookup_takes_the_most_specific_path_and_its_latest_registration() {
        let mut registry = Registry::new();
        registry
            .register("Kernel", "gated_delta_rule", "qwen36")
            .unwrap();
        registry
            .register("Kernel", "gated_delta_rule/prefill", "chunked-gated-delta")
            .unwrap();
        registry.register("Schedule", "schedule", "arrival").unwrap();
        registry
            .register("Schedule", "schedule", "pd-schedule")
            .unwrap();

        assert_eq!(
            registry.resolve("Kernel", "gated_delta_rule/prefill"),
            Some(&"chunked-gated-delta")
        );
        assert_eq!(
            registry.resolve("Kernel", "gated_delta_rule/decode"),
            Some(&"qwen36")
        );
        assert_eq!(registry.resolve("Kernel", "gemm/f16"), None);
        assert_eq!(registry.resolve("Schedule", "schedule"), Some(&"pd-schedule"));
    }

    #[test]
    fn an_unregistered_implementation_leaves_its_key_to_what_it_covered() {
        let mut registry = Registry::new();
        registry
            .register("Kernel", "gated_delta_rule", "qwen36")
            .unwrap();
        registry
            .register("Kernel", "gated_delta_rule/prefill", "chunked-gated-delta")
            .unwrap();
        registry.register("Schedule", "schedule", "arrival").unwrap();
        registry
            .register("Schedule", "schedule", "pd-schedule")
            .unwrap();

        assert_eq!(
            registry.unregister("Kernel", "gated_delta_rule/prefill"),
            Some("chunked-gated-delta")
        );
        assert_eq!(
            registry.resolve("Kernel", "gated_delta_rule/prefill"),
            Some(&"qwen36")
        );

        assert_eq!(
            registry.unregister("Schedule", "schedule"),
            Some("pd-schedule")
        );
        assert_eq!(registry.resolve("Schedule", "schedule"), Some(&"arrival"));

        assert_eq!(registry.unregister("Schedule", "schedule"), Some("arrival"));
        assert_eq!(registry.resolve("Schedule", "schedule"), None);
    }

    #[test]
    fn a_sealed_registry_refuses_further_registrations() {
        let mut registry = Registry::new();
        registry.register("Schedule", "schedule", "arrival").unwrap();
        registry.seal();
        assert!(registry.is_sealed());
        assert_eq!(
            registry.register("Schedule", "schedule", "rogue"),
            Err(Fault::Sealed {
                interface: "Schedule".to_owned(),
                key: "schedule".to_owned(),
            })
        );
    }
}
