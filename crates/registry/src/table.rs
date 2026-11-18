//! The registry's table: implementations by interface and key, resolved by longest prefix.

use std::collections::BTreeMap;

/// One registration of a module: the implementation's address in the instance and the function
/// that dispatches the base's calls to it ([`uniserve::abi::Dispatch`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    /// The implementation, an address in the instance's memory.
    pub entry: u32,
    /// The dispatch function, an index of the module's function table.
    pub dispatch: u32,
}

/// The implementations a deployment registered, by interface and key.
///
/// A key is a path of segments separated by `/`. A registration at a path covers every key
/// below it, and a lookup takes the registration at the longest path that is a prefix of the
/// key, segment by segment: `gemm` covers `gemm/bf16`, and `gemm/bf16` wins over it. A
/// registration at a path replaces the one before it, as `HashMap::insert` does, so the order
/// of `register` calls is the priority. An API path (`/v1/chat/completions`) is a key like any
/// other: its leading `/` makes an empty first segment.
///
/// `E` is what a registration is: an [`Entry`] of a module's instance, or a built-in package's
/// [`Native`] implementation.
#[derive(Clone, Debug)]
pub struct Table<E = Entry> {
    entries: BTreeMap<String, BTreeMap<String, E>>,
}

impl<E> Default for Table<E> {
    fn default() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }
}

/// One registration of a built-in package: the implementation, a `Box<Box<dyn I>>` of the
/// interface it implements, and the function that dispatches the base's calls to it.
#[derive(Clone, Copy, Debug)]
pub struct Native {
    /// The implementation's address.
    pub entry: usize,
    /// Its dispatch.
    pub dispatch: uniserve::abi::Dispatch,
}

impl<E: Copy> Table<E> {
    /// An empty table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers `entry` for `interface` at `key`, replacing an earlier registration there.
    pub fn insert(&mut self, interface: &str, key: &str, entry: E) {
        self.entries
            .entry(interface.to_owned())
            .or_default()
            .insert(key.to_owned(), entry);
    }

    /// The registration that covers `key` for `interface`: the one at the longest path that is
    /// a prefix of `key`, with the path it was registered at.
    pub fn resolve(&self, interface: &str, key: &str) -> Option<(&str, E)> {
        let registered = self.entries.get(interface)?;
        let mut path = key;

        loop {
            if let Some((path, entry)) = registered.get_key_value(path) {
                return Some((path.as_str(), *entry));
            }
            // The parent path: everything before the last separator. The empty path, which
            // registers at the operator's name alone, is never formed: a key's first segment is
            // its name.
            path = &path[..path.rfind('/')?];
        }
    }

    /// Every registration of `interface`, by key: what the base calls when every registration
    /// is attached (probes, controllers).
    pub fn all(&self, interface: &str) -> impl Iterator<Item = (&str, E)> {
        self.entries
            .get(interface)
            .into_iter()
            .flatten()
            .map(|(key, entry)| (key.as_str(), *entry))
    }

    /// The interfaces the table holds registrations of.
    pub fn interfaces(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(entry: u32) -> Entry {
        Entry { entry, dispatch: 1 }
    }

    #[test]
    fn the_longest_registered_prefix_covers_a_key() {
        let mut table = Table::new();
        table.insert("Kernel", "gated_delta_rule", entry(1));
        table.insert("Kernel", "gated_delta_rule/prefill", entry(2));

        assert_eq!(
            table.resolve("Kernel", "gated_delta_rule/prefill"),
            Some(("gated_delta_rule/prefill", entry(2)))
        );
        assert_eq!(
            table.resolve("Kernel", "gated_delta_rule/decode"),
            Some(("gated_delta_rule", entry(1)))
        );
        assert_eq!(
            table.resolve("Kernel", "gated_delta_rule/prefill/bf16"),
            Some(("gated_delta_rule/prefill", entry(2)))
        );
        assert_eq!(table.resolve("Kernel", "gemm/bf16"), None);
        assert_eq!(table.resolve("Model", "gated_delta_rule"), None);
    }

    #[test]
    fn a_segment_is_matched_whole() {
        let mut table = Table::new();
        table.insert("Kernel", "gemm", entry(1));

        assert_eq!(table.resolve("Kernel", "gemm_fp8"), None);
        assert_eq!(
            table.resolve("Kernel", "gemm/fp8"),
            Some(("gemm", entry(1)))
        );
    }

    #[test]
    fn a_later_registration_at_a_path_replaces_the_earlier() {
        let mut table = Table::new();
        table.insert("Schedule", "schedule", entry(1));
        table.insert("Schedule", "schedule", entry(2));

        assert_eq!(
            table.resolve("Schedule", "schedule"),
            Some(("schedule", entry(2)))
        );
        assert_eq!(table.all("Schedule").count(), 1);
    }

    #[test]
    fn an_api_path_resolves_by_its_segments() {
        let mut table = Table::new();
        table.insert("Handler", "/v1/chat/completions", entry(1));
        table.insert("Handler", "/v1", entry(2));

        assert_eq!(
            table.resolve("Handler", "/v1/chat/completions"),
            Some(("/v1/chat/completions", entry(1)))
        );
        assert_eq!(
            table.resolve("Handler", "/v1/completions"),
            Some(("/v1", entry(2)))
        );
        assert_eq!(table.resolve("Handler", "/metrics"), None);
    }
}
