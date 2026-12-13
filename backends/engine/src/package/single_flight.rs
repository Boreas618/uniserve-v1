//! Generic ownership-driven weak single-flight cache shared by checkpoint and shape registries.

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Condvar, Mutex};

use service::lock;

enum Slot<V> {
    Loading,
    Ready(V),
}

/// Outcome of [`WeakSingleFlight::acquire_or_wait`]: either a live cached entry or an exclusive
/// loading reservation for the key.
pub(super) enum SlotLookup<'a, K: Eq + Hash + Clone, V> {
    Hit(V),
    Claim(LoadingGuard<'a, K, V>),
}

/// RAII guard for an in-flight load slot. Dropping without calling [`Self::complete`] or
/// [`Self::complete_retaining`] clears the `Loading` marker and wakes all waiters.
pub(super) struct LoadingGuard<'a, K: Eq + Hash + Clone, V> {
    table: &'a WeakSingleFlight<K, V>,
    key: Option<K>,
}

impl<K: Eq + Hash + Clone, V> LoadingGuard<'_, K, V> {
    /// Installs `value` into the reserved slot and wakes all waiters.
    pub(super) fn complete(self, value: V) {
        self.complete_retaining(value, |_, _| true);
    }

    /// Prunes entries for which `keep` returns `false`, installs `value` into the reserved slot,
    /// and wakes all waiters.
    pub(super) fn complete_retaining(mut self, value: V, mut keep: impl FnMut(&K, &V) -> bool) {
        let Some(key) = self.key.take() else {
            return;
        };
        let mut slots = lock(&self.table.slots);
        slots.retain(|existing, slot| match slot {
            Slot::Loading => true,
            Slot::Ready(entry) => keep(existing, entry),
        });
        slots.insert(key, Slot::Ready(value));
        self.table.ready.notify_all();
    }
}

impl<K: Eq + Hash + Clone, V> Drop for LoadingGuard<'_, K, V> {
    fn drop(&mut self) {
        if let Some(key) = self.key.take() {
            let mut slots = lock(&self.table.slots);
            if matches!(slots.get(&key), Some(Slot::Loading)) {
                slots.remove(&key);
            }
            self.table.ready.notify_all();
        }
    }
}

/// Single-flight deduplication table whose ready entries are pruned automatically once their
/// ownership predicate (`is_live`) becomes false.
pub(super) struct WeakSingleFlight<K, V> {
    slots: Mutex<HashMap<K, Slot<V>>>,
    ready: Condvar,
}

impl<K: Eq + Hash + Clone, V: Clone> WeakSingleFlight<K, V> {
    pub(super) fn new() -> Self {
        Self {
            slots: Mutex::new(HashMap::new()),
            ready: Condvar::new(),
        }
    }

    /// Returns a cloned live entry for `key`, waits if another caller is currently loading `key`,
    /// or claims the `Loading` slot and returns a [`LoadingGuard`] for the caller to populate.
    pub(super) fn acquire_or_wait(
        &self,
        key: &K,
        is_live: impl Fn(&V) -> bool,
    ) -> SlotLookup<'_, K, V> {
        loop {
            let mut slots = lock(&self.slots);
            slots.retain(|_, slot| match slot {
                Slot::Loading => true,
                Slot::Ready(entry) => is_live(entry),
            });

            match slots.get(key) {
                Some(Slot::Ready(entry)) => return SlotLookup::Hit(entry.clone()),
                Some(Slot::Loading) => {
                    let _guard = self
                        .ready
                        .wait(slots)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    continue;
                }
                None => {}
            }

            slots.insert(key.clone(), Slot::Loading);
            return SlotLookup::Claim(LoadingGuard {
                table: self,
                key: Some(key.clone()),
            });
        }
    }

    /// Removes `key` if it is currently `Ready` and satisfies `pred`.
    pub(super) fn remove_if(&self, key: &K, pred: impl FnOnce(&V) -> bool) {
        let mut slots = lock(&self.slots);
        if matches!(slots.get(key), Some(Slot::Ready(entry)) if pred(entry)) {
            slots.remove(key);
        }
    }

    #[cfg(test)]
    pub(super) fn contains_live(&self, key: &K, is_live: impl Fn(&V) -> bool) -> bool {
        let mut slots = lock(&self.slots);
        slots.retain(|_, slot| match slot {
            Slot::Loading => true,
            Slot::Ready(entry) => is_live(entry),
        });
        matches!(slots.get(key), Some(Slot::Ready(entry)) if is_live(entry))
    }

    #[cfg(test)]
    pub(super) fn live_count(&self, is_live: impl Fn(&V) -> bool) -> usize {
        let mut slots = lock(&self.slots);
        slots.retain(|_, slot| match slot {
            Slot::Loading => true,
            Slot::Ready(entry) => is_live(entry),
        });
        slots.len()
    }
}
