//! Lifecycle-bound cross-host NVLink fabric import cache.
//!
//! Importing a CUDA fabric handle (`cuMemImportFromShareableHandle` + VMM reserve/map/set-access)
//! takes a CUDA driver reference on the lender's physical GPU allocation and costs milliseconds
//! under the global VMM lock. Without sharing, concurrent tasks re-import the same handle in
//! parallel and sequential handoffs tear down and re-import unchanged lender KV/weight segments on
//! every task.
//!
//! [`FabricCacheStore`] solves both without pinning remote GPU memory past its lifetime:
//!
//! 1. **In-flight deduplication (`in_flight` `Weak` table):** always active across all tasks on a
//!    GPU, including peers on older protocol versions. Concurrent tasks referencing the same
//!    `(handle, device)` share one `Arc<Tracked<T>>` and run the CUDA import at most once.
//! 2. **Persistent strong caching (`strong` table):** enabled strictly for remote `(endpoint,
//!    deployment)` scopes backed by an active [`Request::WatchFabric`] invalidation watcher
//!    (protocol [`FABRIC_IMPORT_CACHE`]). Entries are promoted into `strong` only after import
//!    succeeds and only if the [`CacheToken`] captured *before* `Request::Expose` still matches the
//!    scope's live `(epoch, evict_gen)` — eliminating any race between an in-flight `Expose` and an
//!    interleaving `Event::EvictFabric` or watcher disconnect.
//! 3. **Deterministic drop synchronization (`Tracked<T>`):** each cached import wraps `T` ahead of
//!    a [`DropGuard`] so Rust's field-drop order guarantees `T::drop` (which queues `PeerMapping`'s
//!    `cuMemUnmap` + `cuMemRelease`) completes *before* [`DropGuard`] signals eviction waiters.
//!    [`FabricCacheStore::evict_handles_and_wait`] drops matching strong entries and waits until
//!    every affected in-flight clone has also finished `T::drop`, so a subsequent
//!    `platform::reclaim::flush` and `Request::FabricEvicted` prove the lender's GPU memory is
//!    physically unreferenced.
//! 4. **Local GPU reclaim safety (`evict_device`):** whenever the local Transfer Server releases a
//!    GPU's CUDA primary context (on `Event::Reclaim` or shutdown), every strong entry on that
//!    `DeviceId` is evicted immediately so cached `PeerMapping`s never keep `PrimaryContext` alive.
//!
//! [`Request::WatchFabric`]: ::storage::protocol::Request::WatchFabric
//! [`Request::FabricEvicted`]: ::storage::protocol::Request::FabricEvicted
//! [`FABRIC_IMPORT_CACHE`]: ::storage::protocol::FABRIC_IMPORT_CACHE

use std::collections::{HashMap, HashSet};
use std::ops::Deref;
use std::sync::{Arc, Condvar, Mutex, Weak};

use ::storage::protocol::FabricHandle;
use platform::DeviceId;

use super::storage::Fabric;

/// Cache key identifying one exported remote CUDA fabric allocation imported on one local GPU.
pub(super) type FabricKey = ([u8; 64], DeviceId);

/// Scope of one lender fabric invalidation watcher: `(endpoint, deployment)`.
pub(super) type WatcherScope = (String, String);

/// Snapshot of a live watcher scope's `(epoch, evict_gen)` captured *before* issuing
/// `Request::Expose`. A subsequent [`FabricCacheStore::promote_strong`] succeeds only if the
/// watcher is still active at this exact `(epoch, evict_gen)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct CacheToken {
    scope: WatcherScope,
    epoch: u64,
    evict_gen: u64,
}

/// Shared completion latch set only *after* `Tracked<T>::value` has finished dropping.
struct DropState {
    dropped: Mutex<bool>,
    cv: Condvar,
}

impl DropState {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            dropped: Mutex::new(false),
            cv: Condvar::new(),
        })
    }

    fn mark_dropped(&self) {
        let mut dropped = ::service::lock(&self.dropped);
        *dropped = true;
        self.cv.notify_all();
    }

    fn wait_dropped(&self) {
        let mut dropped = ::service::lock(&self.dropped);
        while !*dropped {
            dropped = ::service::wait(&self.cv, dropped);
        }
    }
}

struct DropGuard(Arc<DropState>);

impl Drop for DropGuard {
    fn drop(&mut self) {
        self.0.mark_dropped();
    }
}

/// Wrapper around an imported fabric mapping whose [`DropGuard`] field is declared *after* `value`,
/// guaranteeing `T::drop` has run to completion before eviction waiters wake.
pub(super) struct Tracked<T> {
    value: T,
    // Declared LAST so Rust drops `value` before `_drop_guard` signals completion.
    _drop_guard: DropGuard,
}

impl<T> Tracked<T> {
    fn new(value: T) -> (Arc<Self>, Arc<DropState>) {
        let state = DropState::new();
        let tracked = Arc::new(Self {
            value,
            _drop_guard: DropGuard(Arc::clone(&state)),
        });
        (tracked, state)
    }
}

impl<T> Deref for Tracked<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.value
    }
}

struct InFlightEntry<T> {
    weak: Weak<Tracked<T>>,
    drop_state: Arc<DropState>,
}

struct StrongEntry<T> {
    entry: Arc<Tracked<T>>,
    drop_state: Arc<DropState>,
    scope: WatcherScope,
    epoch: u64,
}

struct ScopeState {
    epoch: u64,
    evict_gen: u64,
}

struct CacheState<T> {
    next_epoch: u64,
    scopes: HashMap<WatcherScope, ScopeState>,
    in_flight: HashMap<FabricKey, InFlightEntry<T>>,
    strong: HashMap<FabricKey, StrongEntry<T>>,
}

impl<T> Default for CacheState<T> {
    fn default() -> Self {
        Self {
            next_epoch: 1,
            scopes: HashMap::new(),
            in_flight: HashMap::new(),
            strong: HashMap::new(),
        }
    }
}

/// Process-wide lifecycle-bound cache of imported NVLink fabric handles.
pub(super) struct FabricCacheStore<T> {
    state: Mutex<CacheState<T>>,
}

impl<T> Default for FabricCacheStore<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> FabricCacheStore<T> {
    pub(super) fn new() -> Self {
        Self {
            state: Mutex::new(CacheState::default()),
        }
    }

    /// Activates a fresh watcher epoch for `scope` after `Request::WatchFabric` succeeded and
    /// returns `(epoch, initial_token)`. Any older strong entries from a previous epoch of `scope`
    /// are dropped outside the lock.
    pub(super) fn activate_scope(&self, scope: &WatcherScope) -> (u64, CacheToken) {
        let (epoch, token, stale) = {
            let mut state = ::service::lock(&self.state);
            let epoch = state.next_epoch.max(1);
            state.next_epoch = epoch.wrapping_add(1).max(1);
            state.scopes.insert(
                scope.clone(),
                ScopeState {
                    epoch,
                    evict_gen: 0,
                },
            );
            let mut stale = Vec::new();
            state.strong.retain(|_, entry| {
                if &entry.scope == scope && entry.epoch != epoch {
                    stale.push(Arc::clone(&entry.entry));
                    false
                } else {
                    true
                }
            });
            let token = CacheToken {
                scope: scope.clone(),
                epoch,
                evict_gen: 0,
            };
            (epoch, token, stale)
        };
        drop(stale);
        (epoch, token)
    }

    /// Captures a [`CacheToken`] for an active watcher `scope` at `epoch` before issuing
    /// `Request::Expose`. Returns `None` if `scope` is no longer active at `epoch`.
    pub(super) fn capture_token(&self, scope: &WatcherScope, epoch: u64) -> Option<CacheToken> {
        let state = ::service::lock(&self.state);
        let active = state.scopes.get(scope)?;
        if active.epoch != epoch {
            return None;
        }
        Some(CacheToken {
            scope: scope.clone(),
            epoch,
            evict_gen: active.evict_gen,
        })
    }

    /// Deactivates watcher `scope` at `epoch` (called on watcher disconnect or shutdown) and drops
    /// every strong-cached import belonging to that `(scope, epoch)` outside the lock.
    pub(super) fn deactivate_scope(&self, scope: &WatcherScope, epoch: u64) {
        let removed: Vec<Arc<Tracked<T>>> = {
            let mut state = ::service::lock(&self.state);
            if state
                .scopes
                .get(scope)
                .is_some_and(|active| active.epoch == epoch)
            {
                state.scopes.remove(scope);
            }
            let mut removed = Vec::new();
            state.strong.retain(|_, entry| {
                if &entry.scope == scope && entry.epoch == epoch {
                    removed.push(Arc::clone(&entry.entry));
                    false
                } else {
                    true
                }
            });
            state
                .in_flight
                .retain(|_, entry| entry.weak.strong_count() > 0);
            removed
        };
        drop(removed);
    }

    /// Returns the existing cached or in-flight [`Tracked<T>`] for `key`, or constructs a new
    /// in-flight entry via `create` (deduplicated via `Weak` across concurrent tasks, not yet
    /// strongly pinned).
    pub(super) fn get_or_create(
        &self,
        key: FabricKey,
        create: impl FnOnce() -> T,
    ) -> Arc<Tracked<T>> {
        let mut state = ::service::lock(&self.state);
        if let Some(strong) = state.strong.get(&key) {
            return Arc::clone(&strong.entry);
        }
        if let Some(existing) = state.in_flight.get(&key)
            && let Some(upgraded) = existing.weak.upgrade()
        {
            return upgraded;
        }
        let (tracked, drop_state) = Tracked::new(create());
        state.in_flight.insert(
            key,
            InFlightEntry {
                weak: Arc::downgrade(&tracked),
                drop_state,
            },
        );
        tracked
    }

    /// Promotes a successfully imported `entry` into the persistent strong cache if and only if
    /// `token` still matches the live watcher's `(epoch, evict_gen)`. Returns `true` if promoted
    /// (or already strongly cached under a valid scope).
    pub(super) fn promote_strong(
        &self,
        token: &CacheToken,
        key: FabricKey,
        entry: &Arc<Tracked<T>>,
    ) -> bool {
        let mut state = ::service::lock(&self.state);
        let Some(active) = state.scopes.get(&token.scope) else {
            return false;
        };
        if active.epoch != token.epoch || active.evict_gen != token.evict_gen {
            return false;
        }
        let drop_state = Arc::clone(&entry._drop_guard.0);
        state.strong.insert(
            key,
            StrongEntry {
                entry: Arc::clone(entry),
                drop_state,
                scope: token.scope.clone(),
                epoch: token.epoch,
            },
        );
        true
    }

    /// Handles lender `Event::EvictFabric { handles }` for `(scope, epoch)`:
    ///
    /// 1. Increments `evict_gen` for `(scope, epoch)` so no concurrent `Expose` started before
    ///    this eviction can promote into `strong`.
    /// 2. Removes and drops every strong entry matching any handle in `handles` (across all local
    ///    GPUs).
    /// 3. Waits until every affected entry (strong or still referenced by a finishing copy task in
    ///    `in_flight`) has completely finished running `T::drop`.
    ///
    /// Returns the number of affected entries that were waited on / evicted.
    pub(super) fn evict_handles_and_wait(
        &self,
        scope: &WatcherScope,
        epoch: u64,
        handles: &[FabricHandle],
    ) -> usize {
        let targets: HashSet<[u8; 64]> = handles.iter().map(|h| h.0).collect();
        let (removed, wait_states) = {
            let mut state = ::service::lock(&self.state);
            if let Some(active) = state.scopes.get_mut(scope)
                && active.epoch == epoch
            {
                active.evict_gen = active.evict_gen.wrapping_add(1);
            }
            let mut removed: Vec<Arc<Tracked<T>>> = Vec::new();
            let mut wait_states: Vec<Arc<DropState>> = Vec::new();
            if !targets.is_empty() {
                state.strong.retain(|(handle, _), entry| {
                    if targets.contains(handle) {
                        removed.push(Arc::clone(&entry.entry));
                        wait_states.push(Arc::clone(&entry.drop_state));
                        false
                    } else {
                        true
                    }
                });
                state.in_flight.retain(|(handle, _), entry| {
                    if targets.contains(handle) {
                        wait_states.push(Arc::clone(&entry.drop_state));
                        false
                    } else {
                        entry.weak.strong_count() > 0
                    }
                });
            }
            (removed, wait_states)
        };
        let evicted = wait_states.len();
        // Drop strong references outside the cache mutex so `T::drop` never blocks other lookups.
        drop(removed);
        for drop_state in wait_states {
            drop_state.wait_dropped();
        }
        evicted
    }

    /// Evicts and drops every strong-cached import residing on local GPU `device` (called before
    /// releasing `device`'s CUDA primary context on `Event::Reclaim` or shutdown so cached
    /// `PeerMapping`s never keep `PrimaryContext` alive).
    pub(super) fn evict_device(&self, device: DeviceId) -> usize {
        let removed: Vec<Arc<Tracked<T>>> = {
            let mut state = ::service::lock(&self.state);
            let mut removed = Vec::new();
            state.strong.retain(|&(_, dev), entry| {
                if dev == device {
                    removed.push(Arc::clone(&entry.entry));
                    false
                } else {
                    true
                }
            });
            state
                .in_flight
                .retain(|_, entry| entry.weak.strong_count() > 0);
            removed
        };
        let count = removed.len();
        drop(removed);
        count
    }

    /// Evicts and drops every strong-cached import associated with remote `endpoint` (called when
    /// `endpoint` is marked fabric-unreachable or pruned).
    pub(super) fn evict_endpoint(&self, endpoint: &str) -> usize {
        let removed: Vec<Arc<Tracked<T>>> = {
            let mut state = ::service::lock(&self.state);
            let mut removed = Vec::new();
            state.strong.retain(|_, entry| {
                if entry.scope.0 == endpoint {
                    removed.push(Arc::clone(&entry.entry));
                    false
                } else {
                    true
                }
            });
            state
                .in_flight
                .retain(|_, entry| entry.weak.strong_count() > 0);
            removed
        };
        let count = removed.len();
        drop(removed);
        count
    }

    /// Drops every strong-cached import and clears all active scopes (called during Transfer
    /// Server shutdown).
    pub(super) fn clear_all(&self) {
        let removed: Vec<Arc<Tracked<T>>> = {
            let mut state = ::service::lock(&self.state);
            state.scopes.clear();
            let removed = state.strong.drain().map(|(_, entry)| entry.entry).collect();
            state
                .in_flight
                .retain(|_, entry| entry.weak.strong_count() > 0);
            removed
        };
        drop(removed);
    }

    #[cfg(test)]
    pub(super) fn strong_len(&self) -> usize {
        ::service::lock(&self.state).strong.len()
    }
}

/// Production [`FabricCacheStore`] storing lazily imported CUDA [`Fabric`] mappings.
pub(super) type FabricCache = FabricCacheStore<Fabric>;

impl FabricCache {
    /// Returns the shared [`Tracked<Fabric>`] for `(handle, device)`, reusing any strong-cached or
    /// in-flight entry and creating a new unimported [`Fabric`] otherwise.
    pub(super) fn fabric(
        &self,
        handle: [u8; 64],
        bytes: u64,
        device: DeviceId,
    ) -> Arc<Tracked<Fabric>> {
        self.get_or_create((handle, device), || Fabric::new(handle, bytes, device))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;
    use std::time::Duration;

    use super::*;

    struct CountingImport {
        drops: Arc<AtomicUsize>,
        drop_delay: Duration,
    }

    impl Drop for CountingImport {
        fn drop(&mut self) {
            if !self.drop_delay.is_zero() {
                thread::sleep(self.drop_delay);
            }
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn concurrent_tasks_share_in_flight_weak_entry_and_drop_cleanly() {
        let cache = FabricCacheStore::<CountingImport>::new();
        let drops = Arc::new(AtomicUsize::new(0));
        let created = AtomicUsize::new(0);
        let key = ([7u8; 64], DeviceId(0));

        let a = cache.get_or_create(key, || {
            created.fetch_add(1, Ordering::SeqCst);
            CountingImport {
                drops: Arc::clone(&drops),
                drop_delay: Duration::ZERO,
            }
        });
        let b = cache.get_or_create(key, || {
            created.fetch_add(1, Ordering::SeqCst);
            CountingImport {
                drops: Arc::clone(&drops),
                drop_delay: Duration::ZERO,
            }
        });

        assert!(Arc::ptr_eq(&a, &b));
        assert_eq!(created.load(Ordering::SeqCst), 1);
        assert_eq!(cache.strong_len(), 0);

        drop(a);
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        drop(b);
        assert_eq!(drops.load(Ordering::SeqCst), 1);

        // Next lookup after last clone dropped creates a fresh entry (no strong leak).
        let c = cache.get_or_create(key, || {
            created.fetch_add(1, Ordering::SeqCst);
            CountingImport {
                drops: Arc::clone(&drops),
                drop_delay: Duration::ZERO,
            }
        });
        assert_eq!(created.load(Ordering::SeqCst), 2);
        drop(c);
        assert_eq!(drops.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn strong_cache_hits_across_sequential_tasks_until_lender_eviction() {
        let cache = FabricCacheStore::<CountingImport>::new();
        let scope: WatcherScope = ("10.0.0.1:41000".into(), "dep".into());
        let (epoch, token) = cache.activate_scope(&scope);
        let drops = Arc::new(AtomicUsize::new(0));
        let created = AtomicUsize::new(0);
        let handle = [0xAAu8; 64];
        let key = (handle, DeviceId(1));

        // Task 1 imports and promotes into strong cache.
        {
            let entry = cache.get_or_create(key, || {
                created.fetch_add(1, Ordering::SeqCst);
                CountingImport {
                    drops: Arc::clone(&drops),
                    drop_delay: Duration::ZERO,
                }
            });
            assert!(cache.promote_strong(&token, key, &entry));
        }
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        assert_eq!(cache.strong_len(), 1);

        // Task 2 (sequential) hits the strong cache without re-creating.
        {
            let entry = cache.get_or_create(key, || {
                created.fetch_add(1, Ordering::SeqCst);
                CountingImport {
                    drops: Arc::clone(&drops),
                    drop_delay: Duration::ZERO,
                }
            });
            assert_eq!(created.load(Ordering::SeqCst), 1);
            drop(entry);
        }
        assert_eq!(drops.load(Ordering::SeqCst), 0);

        // Lender evicts the handle: strong entry is dropped before evict_handles_and_wait returns.
        let evicted = cache.evict_handles_and_wait(&scope, epoch, &[FabricHandle(handle)]);
        assert_eq!(evicted, 2); // tracked in both strong and in_flight
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert_eq!(cache.strong_len(), 0);
    }

    #[test]
    fn eviction_blocks_until_in_flight_task_finishes_dropping_value() {
        let cache = Arc::new(FabricCacheStore::<CountingImport>::new());
        let scope: WatcherScope = ("10.0.0.2:41000".into(), "dep".into());
        let (epoch, token) = cache.activate_scope(&scope);
        let drops = Arc::new(AtomicUsize::new(0));
        let handle = [0xBBu8; 64];
        let key = (handle, DeviceId(0));

        let in_flight = cache.get_or_create(key, || CountingImport {
            drops: Arc::clone(&drops),
            drop_delay: Duration::from_millis(30),
        });
        assert!(cache.promote_strong(&token, key, &in_flight));

        // Spawn a background thread simulating a finishing copy task that drops its clone shortly.
        let dropper = thread::spawn(move || {
            thread::sleep(Duration::from_millis(20));
            drop(in_flight);
        });

        // `evict_handles_and_wait` must not return until `CountingImport::drop` has FULLY finished.
        cache.evict_handles_and_wait(&scope, epoch, &[FabricHandle(handle)]);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        dropper.join().unwrap();
    }

    #[test]
    fn interleaving_eviction_prevents_stale_expose_token_from_promoting() {
        let cache = FabricCacheStore::<CountingImport>::new();
        let scope: WatcherScope = ("10.0.0.3:41000".into(), "dep".into());
        let (epoch, stale_token) = cache.activate_scope(&scope);
        let drops = Arc::new(AtomicUsize::new(0));
        let handle = [0xCCu8; 64];
        let key = (handle, DeviceId(2));

        // Lender sends an eviction while an Expose that captured `stale_token` is still in flight.
        cache.evict_handles_and_wait(&scope, epoch, &[FabricHandle(handle)]);

        // The in-flight task finishes importing and tries to promote with `stale_token`: refused!
        let entry = cache.get_or_create(key, || CountingImport {
            drops: Arc::clone(&drops),
            drop_delay: Duration::ZERO,
        });
        assert!(!cache.promote_strong(&stale_token, key, &entry));
        assert_eq!(cache.strong_len(), 0);
        drop(entry);
        assert_eq!(drops.load(Ordering::SeqCst), 1);

        // A subsequent Expose captures a fresh token and promotes cleanly.
        let fresh_token = cache.capture_token(&scope, epoch).unwrap();
        let entry2 = cache.get_or_create(key, || CountingImport {
            drops: Arc::clone(&drops),
            drop_delay: Duration::ZERO,
        });
        assert!(cache.promote_strong(&fresh_token, key, &entry2));
        assert_eq!(cache.strong_len(), 1);
        drop(entry2);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn deactivate_scope_and_evict_device_drop_only_targeted_entries() {
        let cache = FabricCacheStore::<CountingImport>::new();
        let scope_a: WatcherScope = ("peer-a:41000".into(), "dep".into());
        let scope_b: WatcherScope = ("peer-b:41000".into(), "dep".into());
        let (epoch_a, token_a) = cache.activate_scope(&scope_a);
        let (_epoch_b, token_b) = cache.activate_scope(&scope_b);
        let drops = Arc::new(AtomicUsize::new(0));

        let k_a0 = ([1u8; 64], DeviceId(0));
        let k_a1 = ([2u8; 64], DeviceId(1));
        let k_b0 = ([3u8; 64], DeviceId(0));
        let k_b1 = ([4u8; 64], DeviceId(1));

        for (token, key) in [
            (&token_a, k_a0),
            (&token_a, k_a1),
            (&token_b, k_b0),
            (&token_b, k_b1),
        ] {
            let entry = cache.get_or_create(key, || CountingImport {
                drops: Arc::clone(&drops),
                drop_delay: Duration::ZERO,
            });
            assert!(cache.promote_strong(token, key, &entry));
        }
        assert_eq!(cache.strong_len(), 4);

        // GPU 0 reclaim evicts k_a0 and k_b0, leaving GPU 1 entries intact.
        assert_eq!(cache.evict_device(DeviceId(0)), 2);
        assert_eq!(drops.load(Ordering::SeqCst), 2);
        assert_eq!(cache.strong_len(), 2);

        // Scope A watcher disconnect evicts k_a1 and rejects stale token_a promotions.
        cache.deactivate_scope(&scope_a, epoch_a);
        assert_eq!(drops.load(Ordering::SeqCst), 3);
        assert_eq!(cache.strong_len(), 1);

        let retry = cache.get_or_create(k_a1, || CountingImport {
            drops: Arc::clone(&drops),
            drop_delay: Duration::ZERO,
        });
        assert!(!cache.promote_strong(&token_a, k_a1, &retry));
        drop(retry);
        assert_eq!(drops.load(Ordering::SeqCst), 4);

        // Shutdown clears remaining scope B entries.
        cache.clear_all();
        assert_eq!(drops.load(Ordering::SeqCst), 5);
        assert_eq!(cache.strong_len(), 0);
    }
}
