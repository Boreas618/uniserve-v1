//! Leader-owned cumulative per-scheduler KV prefix cache view (`CacheView`).
//!
//! Tracks two layers of block presence per `(replica, scheduler)` slot:
//! 1. **Confirmed blocks** (`CACHE_TIER_DEVICE | CACHE_TIER_HOST`), updated from step-coalesced
//!    `FromEngine::CacheDelta` reports emitted by each scheduler. Survives engine replacement on
//!    the same replica until the replacement scheduler reports its own live catalogue reset.
//! 2. **Expected blocks** (`CACHE_TIER_EXPECTED`), registered when the leader submits a routed
//!    text generation request to a slot so consecutive requests sharing the same prefix immediately
//!    see the in-flight prefix before prefill finishes. Every expected key is cleared either when
//!    confirmed by a subsequent `CacheDelta` (`tiers > 0`) or deterministically when the request
//!    finishes, cancels, errors, or migrates (`clear_request`).
//!
//! Produces minimal `wire::CacheSync` frames broadcast over the ordered `EngineClient` priority
//! write lane to every engine's read-only router cache mirror.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

use proto::request::{RequestId, wire};
use service::lock;
use storage::key::{
    CACHE_TIER_DEVICE, CACHE_TIER_EXPECTED, CACHE_TIER_HOST, CacheKeyScope, PromptCacheKeys,
};

/// Confirmed and expected block presence for one `(replica, scheduler)` slot.
#[derive(Default)]
struct SlotState {
    scope: Option<CacheKeyScope>,
    /// Confirmed non-zero tier bitmask (`CACHE_TIER_DEVICE | CACHE_TIER_HOST`).
    confirmed: HashMap<u64, u8>,
    /// Reference count of in-flight requests expecting each currently-unconfirmed key prefix.
    /// Invariant: keys in `expected` never appear in `confirmed`, and `expected[k]` equals the
    /// exact number of `in_flight` requests on this slot whose key set contains `k`.
    expected: HashMap<u64, u32>,
}

impl SlotState {
    fn effective_tiers(&self, key: u64) -> u8 {
        let mut tiers = self.confirmed.get(&key).copied().unwrap_or(0);
        if self.expected.contains_key(&key) {
            tiers |= CACHE_TIER_EXPECTED;
        }
        tiers
    }

    fn all_effective_entries(&self) -> Vec<wire::CacheEntry> {
        let mut entries = Vec::with_capacity(self.confirmed.len() + self.expected.len());
        for (&key_prefix, &tiers) in &self.confirmed {
            entries.push(wire::CacheEntry {
                key_prefix,
                tiers: u32::from(tiers),
            });
        }
        for &key_prefix in self.expected.keys() {
            if !self.confirmed.contains_key(&key_prefix) {
                entries.push(wire::CacheEntry {
                    key_prefix,
                    tiers: u32::from(CACHE_TIER_EXPECTED),
                });
            }
        }
        entries
    }
}

#[derive(Default)]
struct State {
    slots: HashMap<(u32, u32), SlotState>,
    /// Active requests currently holding `expected` refcounts: `wal_id -> (slot, keys)`.
    in_flight: HashMap<RequestId, ((u32, u32), HashSet<u64>)>,
    /// Reverse index `(slot, key_prefix) -> waiting wal_ids` so confirmation clears expected
    /// entries in O(waiters) without scanning all active requests.
    waiters: HashMap<((u32, u32), u64), Vec<RequestId>>,
    /// Last reporting mode broadcast across the deployment (`total_schedulers > 1`); starts at
    /// `false` matching each engine's initial `cache_reporting = false` so single-scheduler
    /// startup emits zero frames while any `true -> false` scale-down unconditionally broadcasts
    /// `reporting: Some(false)`.
    reporting: bool,
}

/// Leader-owned authoritative cache mirror feeding every serving engine's router.
#[derive(Default)]
pub(crate) struct CacheView {
    state: Mutex<State>,
}

impl CacheView {
    /// Applies one `FromEngine::CacheDelta` emitted by `replica` and returns the minimal
    /// `wire::CacheSync` update to broadcast to engine routers, if any effective entry changed.
    pub(crate) fn apply_delta(
        &self,
        replica: u32,
        delta: wire::CacheDelta,
    ) -> Option<wire::CacheSync> {
        let mut state = lock(&self.state);
        let slot_key = (replica, delta.scheduler);
        let decoded_scope = delta
            .scope
            .as_ref()
            .and_then(proto::request::cache_scope_from_wire);

        let scope_changed = decoded_scope.as_ref().is_some_and(|scope| {
            state
                .slots
                .get(&slot_key)
                .and_then(|slot| slot.scope.as_ref())
                != Some(scope)
        });
        let full_slot_reset = delta.reset || scope_changed;

        // When a scheduler's key scope changes (e.g. a numerics renumbering or a new engine epoch
        // with a new computation digest), any prior-scope in-flight expected keys on this slot can never
        // match the new scope and must be dropped cleanly.
        if scope_changed {
            clear_slot_expected_locked(&mut state, slot_key);
        }

        if full_slot_reset {
            let mut confirmed_keys = Vec::with_capacity(delta.entries.len());
            {
                let slot = state.slots.entry(slot_key).or_default();
                slot.confirmed.clear();
                if let Some(scope) = decoded_scope.clone() {
                    slot.scope = Some(scope);
                } else if delta.scope.is_some() {
                    slot.scope = None;
                }
                for entry in delta.entries {
                    let tiers = u8::try_from(entry.tiers).unwrap_or(0)
                        & (CACHE_TIER_DEVICE | CACHE_TIER_HOST);
                    if tiers != 0 {
                        slot.confirmed.insert(entry.key_prefix, tiers);
                        confirmed_keys.push(entry.key_prefix);
                    }
                }
            }
            for key_prefix in confirmed_keys {
                clear_expected_key_locked(&mut state, slot_key, key_prefix);
            }
            let slot = state.slots.entry(slot_key).or_default();
            let scope = slot.scope.as_ref().map(proto::request::cache_scope_to_wire);
            let entries = slot.all_effective_entries();
            return Some(wire::CacheSync {
                full_reset: false,
                reporting: None,
                slots: vec![wire::CacheSlotUpdate {
                    replica,
                    scheduler: delta.scheduler,
                    reset: true,
                    remove: false,
                    scope,
                    entries,
                }],
            });
        }

        let mut changed_entries = Vec::new();
        for entry in delta.entries {
            let tiers =
                u8::try_from(entry.tiers).unwrap_or(0) & (CACHE_TIER_DEVICE | CACHE_TIER_HOST);
            let prev_eff = state
                .slots
                .get(&slot_key)
                .map_or(0, |slot| slot.effective_tiers(entry.key_prefix));
            if tiers == 0 {
                if let Some(slot) = state.slots.get_mut(&slot_key) {
                    slot.confirmed.remove(&entry.key_prefix);
                }
            } else {
                state
                    .slots
                    .entry(slot_key)
                    .or_default()
                    .confirmed
                    .insert(entry.key_prefix, tiers);
                clear_expected_key_locked(&mut state, slot_key, entry.key_prefix);
            }
            let next_eff = state
                .slots
                .get(&slot_key)
                .map_or(0, |slot| slot.effective_tiers(entry.key_prefix));
            if prev_eff != next_eff {
                changed_entries.push(wire::CacheEntry {
                    key_prefix: entry.key_prefix,
                    tiers: u32::from(next_eff),
                });
            }
        }
        if changed_entries.is_empty() {
            return None;
        }
        Some(wire::CacheSync {
            full_reset: false,
            reporting: None,
            slots: vec![wire::CacheSlotUpdate {
                replica,
                scheduler: delta.scheduler,
                reset: false,
                remove: false,
                scope: None,
                entries: changed_entries,
            }],
        })
    }

    /// Registers expected prefix blocks for an in-flight generation request routed to `slot`,
    /// clearing any prior expected blocks if `wal_id` migrated from another slot. Image-bearing
    /// requests register no expected blocks.
    pub(crate) fn expect_request(
        &self,
        wal_id: RequestId,
        slot: (u32, u32),
        prompt: &[u32],
        isolation_key: Option<u64>,
        adapter: u32,
        has_images: bool,
    ) -> Option<wire::CacheSync> {
        let mut updates = Vec::new();
        let scope = {
            let mut state = lock(&self.state);
            if let Some(cleared) = clear_request_locked(&mut state, wal_id) {
                updates.push(cleared);
            }
            if has_images || prompt.is_empty() {
                return (!updates.is_empty()).then_some(wire::CacheSync {
                    full_reset: false,
                    reporting: None,
                    slots: updates,
                });
            }
            state
                .slots
                .get(&slot)
                .and_then(|slot_state| slot_state.scope.clone())
        };
        let Some(scope) = scope else {
            return (!updates.is_empty()).then_some(wire::CacheSync {
                full_reset: false,
                reporting: None,
                slots: updates,
            });
        };
        // Hash outside the mutex so concurrent `apply_delta` / `clear_request` calls never wait on
        // SHA-256 prompt hashing.
        let Some(prompt_keys) = PromptCacheKeys::compute(&scope, prompt, isolation_key, adapter)
        else {
            return (!updates.is_empty()).then_some(wire::CacheSync {
                full_reset: false,
                reporting: None,
                slots: updates,
            });
        };
        let prefixes = prompt_keys.all_prefixes();
        if prefixes.is_empty() {
            return (!updates.is_empty()).then_some(wire::CacheSync {
                full_reset: false,
                reporting: None,
                slots: updates,
            });
        }

        let mut state = lock(&self.state);
        // Verify the slot's scope did not change while we hashed outside the lock.
        let scope_matches = state
            .slots
            .get(&slot)
            .and_then(|slot_state| slot_state.scope.as_ref())
            == Some(&scope);
        if !scope_matches {
            return (!updates.is_empty()).then_some(wire::CacheSync {
                full_reset: false,
                reporting: None,
                slots: updates,
            });
        }
        // Clear again in case another concurrent call registered for `wal_id` while unlocked.
        if let Some(cleared) = clear_request_locked(&mut state, wal_id) {
            updates.push(cleared);
        }

        let mut newly_expected = Vec::new();
        let mut tracked_keys = HashSet::new();
        for key in prefixes {
            let already_confirmed = state
                .slots
                .get(&slot)
                .is_some_and(|slot_state| slot_state.confirmed.contains_key(&key));
            if already_confirmed {
                continue;
            }
            let slot_state = state.slots.entry(slot).or_default();
            let count = slot_state.expected.entry(key).or_insert(0);
            if *count == 0 {
                newly_expected.push(wire::CacheEntry {
                    key_prefix: key,
                    tiers: u32::from(CACHE_TIER_EXPECTED),
                });
            }
            *count = count.saturating_add(1);
            state.waiters.entry((slot, key)).or_default().push(wal_id);
            tracked_keys.insert(key);
        }
        if !tracked_keys.is_empty() {
            state.in_flight.insert(wal_id, (slot, tracked_keys));
        }
        if !newly_expected.is_empty() {
            updates.push(wire::CacheSlotUpdate {
                replica: slot.0,
                scheduler: slot.1,
                reset: false,
                remove: false,
                scope: None,
                entries: newly_expected,
            });
        }
        (!updates.is_empty()).then_some(wire::CacheSync {
            full_reset: false,
            reporting: None,
            slots: updates,
        })
    }

    /// Deterministically releases all remaining expected keys associated with `wal_id` on request
    /// completion, cancellation, error, or migration.
    pub(crate) fn clear_request(&self, wal_id: RequestId) -> Option<wire::CacheSync> {
        let mut state = lock(&self.state);
        let update = clear_request_locked(&mut state, wal_id)?;
        Some(wire::CacheSync {
            full_reset: false,
            reporting: None,
            slots: vec![update],
        })
    }

    /// Drops cached slots belonging to replicas no longer present in `active_replicas` (e.g.
    /// after scale-down), returning a `CacheSync` removing those slots from engine routers.
    /// Replicas that remain in `active_replicas` keep their confirmed view across engine
    /// replacements.
    pub(crate) fn retain_replicas(
        &self,
        active_replicas: &HashSet<u32>,
    ) -> Option<wire::CacheSync> {
        let mut state = lock(&self.state);
        let departed: Vec<(u32, u32)> = state
            .slots
            .keys()
            .copied()
            .filter(|(replica, _)| !active_replicas.contains(replica))
            .collect();
        if departed.is_empty() {
            return None;
        }
        let mut updates = Vec::with_capacity(departed.len());
        for slot in departed {
            clear_slot_expected_locked(&mut state, slot);
            state.slots.remove(&slot);
            updates.push(wire::CacheSlotUpdate {
                replica: slot.0,
                scheduler: slot.1,
                reset: true,
                remove: true,
                scope: None,
                entries: Vec::new(),
            });
        }
        Some(wire::CacheSync {
            full_reset: false,
            reporting: None,
            slots: updates,
        })
    }

    /// Updates the desired reporting mode (`total_schedulers > 1`) and returns `Some(reporting)`
    /// if the mode changed from the previously active value.
    pub(crate) fn set_reporting(&self, reporting: bool) -> Option<bool> {
        let mut state = lock(&self.state);
        if state.reporting == reporting {
            return None;
        }
        state.reporting = reporting;
        Some(reporting)
    }

    /// Current reporting mode (`total_schedulers > 1`).
    #[cfg(test)]
    pub(crate) fn reporting(&self) -> bool {
        lock(&self.state).reporting
    }

    /// Builds a complete read-only mirror snapshot (`full_reset = true`) plus the current
    /// `reporting` setting to initialize a newly attached engine client.
    pub(crate) fn full_snapshot(&self, reporting: bool) -> wire::CacheSync {
        let state = lock(&self.state);
        let slots = state
            .slots
            .iter()
            .map(|(&(replica, scheduler), slot)| wire::CacheSlotUpdate {
                replica,
                scheduler,
                reset: true,
                remove: false,
                scope: slot.scope.as_ref().map(proto::request::cache_scope_to_wire),
                entries: slot.all_effective_entries(),
            })
            .collect();
        wire::CacheSync {
            full_reset: true,
            reporting: Some(reporting),
            slots,
        }
    }
}

/// Removes one confirmed key from `slot`'s `expected` table and from every waiting request's
/// in-flight key set, keeping refcount invariants exact.
fn clear_expected_key_locked(state: &mut State, slot: (u32, u32), key: u64) {
    if let Some(slot_state) = state.slots.get_mut(&slot) {
        slot_state.expected.remove(&key);
    }
    if let Some(waiters) = state.waiters.remove(&(slot, key)) {
        for wal_id in waiters {
            let remove_entry = if let Some((_, keys)) = state.in_flight.get_mut(&wal_id) {
                keys.remove(&key);
                keys.is_empty()
            } else {
                false
            };
            if remove_entry {
                state.in_flight.remove(&wal_id);
            }
        }
    }
}

/// Clears all expected keys on `slot` (called on scope change or replica departure).
fn clear_slot_expected_locked(state: &mut State, slot: (u32, u32)) {
    let keys: Vec<u64> = state
        .slots
        .get(&slot)
        .map(|slot_state| slot_state.expected.keys().copied().collect())
        .unwrap_or_default();
    for key in keys {
        clear_expected_key_locked(state, slot, key);
    }
}

/// Releases all remaining expected keys held by `wal_id`, returning an incremental
/// `CacheSlotUpdate` for every key whose effective tier dropped to 0.
fn clear_request_locked(state: &mut State, wal_id: RequestId) -> Option<wire::CacheSlotUpdate> {
    let (slot, keys) = state.in_flight.remove(&wal_id)?;
    let mut cleared = Vec::new();
    for key in keys {
        if let Some(waiters) = state.waiters.get_mut(&(slot, key)) {
            waiters.retain(|&id| id != wal_id);
            if waiters.is_empty() {
                state.waiters.remove(&(slot, key));
            }
        }
        if let Some(slot_state) = state.slots.get_mut(&slot) {
            let became_zero = match slot_state.expected.get_mut(&key) {
                Some(count) => {
                    *count = count.saturating_sub(1);
                    *count == 0
                }
                None => false,
            };
            if became_zero {
                slot_state.expected.remove(&key);
                if !slot_state.confirmed.contains_key(&key) {
                    cleared.push(wire::CacheEntry {
                        key_prefix: key,
                        tiers: 0,
                    });
                }
            }
        }
    }
    (!cleared.is_empty()).then_some(wire::CacheSlotUpdate {
        replica: slot.0,
        scheduler: slot.1,
        reset: false,
        remove: false,
        scope: None,
        entries: cleared,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scope(root_byte: u8, block_size: u32) -> CacheKeyScope {
        CacheKeyScope {
            computation: [root_byte; 32],
            block_size,
            contexts: vec![storage::key::CacheContextDecl {
                overwrite: false,
                window: 0,
            }],
        }
    }

    fn init_slot(view: &CacheView, replica: u32, scheduler: u32, scope: &CacheKeyScope) {
        let _ = view.apply_delta(
            replica,
            wire::CacheDelta {
                scheduler,
                reset: true,
                scope: Some(proto::request::cache_scope_to_wire(scope)),
                entries: Vec::new(),
            },
        );
    }

    #[test]
    fn expected_blocks_promote_on_confirmation_and_clear_on_cancel_without_leak() {
        let view = CacheView::default();
        let sc = scope(5, 16);
        init_slot(&view, 0, 0, &sc);

        let prompt: Vec<u32> = (0..48).collect();
        let keys = PromptCacheKeys::compute(&sc, &prompt, None, 0)
            .expect("keys")
            .all_prefixes();
        assert_eq!(keys.len(), 3);

        // Request 1 expects all 3 blocks.
        let sync1 = view
            .expect_request(RequestId(1), (0, 0), &prompt, None, 0, false)
            .expect("sync for req 1");
        assert_eq!(sync1.slots.len(), 1);
        assert_eq!(sync1.slots[0].entries.len(), 3);
        assert!(
            sync1.slots[0]
                .entries
                .iter()
                .all(|e| e.tiers == u32::from(CACHE_TIER_EXPECTED))
        );

        // Request 2 with the same prompt shares the expected refcounts (no duplicate emit).
        assert!(
            view.expect_request(RequestId(2), (0, 0), &prompt, None, 0, false)
                .is_none()
        );

        // Block 0 is confirmed on device: transitions EXPECTED -> DEVICE and clears from waiters.
        let confirm = view
            .apply_delta(
                0,
                wire::CacheDelta {
                    scheduler: 0,
                    reset: false,
                    scope: None,
                    entries: vec![wire::CacheEntry {
                        key_prefix: keys[0],
                        tiers: u32::from(CACHE_TIER_DEVICE),
                    }],
                },
            )
            .expect("confirm sync");
        assert_eq!(confirm.slots[0].entries.len(), 1);
        assert_eq!(confirm.slots[0].entries[0].key_prefix, keys[0]);
        assert_eq!(
            confirm.slots[0].entries[0].tiers,
            u32::from(CACHE_TIER_DEVICE)
        );

        // Request 1 finishes/cancels: blocks 1 & 2 still held by request 2, so nothing clears yet.
        assert!(view.clear_request(RequestId(1)).is_none());

        // Request 2 cancels: unconfirmed blocks 1 & 2 drop to 0, while confirmed block 0 stays!
        let cleared = view.clear_request(RequestId(2)).expect("clear sync");
        let cleared_keys: HashSet<u64> = cleared.slots[0]
            .entries
            .iter()
            .map(|e| {
                assert_eq!(e.tiers, 0);
                e.key_prefix
            })
            .collect();
        assert_eq!(cleared_keys, HashSet::from([keys[1], keys[2]]));

        // Snapshot now contains only confirmed block 0, and zero leaked in-flight entries.
        let snap = view.full_snapshot(true);
        assert_eq!(snap.slots.len(), 1);
        assert_eq!(snap.slots[0].entries.len(), 1);
        assert_eq!(snap.slots[0].entries[0].key_prefix, keys[0]);
        assert!(lock(&view.state).in_flight.is_empty());
        assert!(lock(&view.state).waiters.is_empty());
    }

    #[test]
    fn image_requests_do_not_register_expected_blocks_and_scope_change_clears_stale_entries() {
        let view = CacheView::default();
        let sc1 = scope(1, 16);
        let sc2 = scope(2, 16);
        init_slot(&view, 0, 0, &sc1);

        let prompt: Vec<u32> = (0..32).collect();
        assert!(
            view.expect_request(RequestId(10), (0, 0), &prompt, None, 0, true)
                .is_none()
        );
        assert!(
            view.expect_request(RequestId(11), (0, 0), &prompt, None, 0, false)
                .is_some()
        );

        // Scope change clears prior expected and confirmed blocks cleanly.
        let reset = view
            .apply_delta(
                0,
                wire::CacheDelta {
                    scheduler: 0,
                    reset: false,
                    scope: Some(proto::request::cache_scope_to_wire(&sc2)),
                    entries: Vec::new(),
                },
            )
            .expect("scope reset sync");
        assert!(reset.slots[0].reset);
        assert!(reset.slots[0].entries.is_empty());
        assert!(lock(&view.state).in_flight.is_empty());
        assert!(lock(&view.state).waiters.is_empty());
    }

    #[test]
    fn retain_replicas_removes_departed_replicas_only() {
        let view = CacheView::default();
        let sc = scope(3, 16);
        init_slot(&view, 0, 0, &sc);
        init_slot(&view, 1, 0, &sc);
        let _ = view.apply_delta(
            0,
            wire::CacheDelta {
                scheduler: 0,
                reset: false,
                scope: None,
                entries: vec![wire::CacheEntry {
                    key_prefix: 999,
                    tiers: u32::from(CACHE_TIER_HOST),
                }],
            },
        );

        let sync = view
            .retain_replicas(&HashSet::from([0]))
            .expect("departed replica 1 removed");
        assert_eq!(sync.slots.len(), 1);
        assert_eq!(sync.slots[0].replica, 1);
        assert!(sync.slots[0].remove);

        let snap = view.full_snapshot(false);
        assert_eq!(snap.slots.len(), 1);
        assert_eq!(snap.slots[0].replica, 0);
        assert_eq!(snap.slots[0].entries[0].key_prefix, 999);
    }

    #[test]
    fn multi_replica_multi_scheduler_2x4_slots_track_confirmed_and_expected_independently() {
        let view = CacheView::default();
        let sc = scope(9, 16);

        // Two 4-scheduler replicas (e.g. DEP4 + DEP4): slots `(0, 0..4)` and `(1, 0..4)`.
        for replica in 0..2u32 {
            for scheduler in 0..4u32 {
                init_slot(&view, replica, scheduler, &sc);
            }
        }

        let prompt_a: Vec<u32> = (0..32).collect();
        let prompt_b: Vec<u32> = (100..132).collect();
        let keys_a = PromptCacheKeys::compute(&sc, &prompt_a, None, 0)
            .expect("keys_a")
            .all_prefixes();
        let keys_b = PromptCacheKeys::compute(&sc, &prompt_b, None, 0)
            .expect("keys_b")
            .all_prefixes();

        // Register expected prefixes on `(0, 2)` and `(1, 3)` independently.
        let exp_a = view
            .expect_request(RequestId(1), (0, 2), &prompt_a, None, 0, false)
            .expect("expected on (0,2)");
        assert_eq!((exp_a.slots[0].replica, exp_a.slots[0].scheduler), (0, 2));

        let exp_b = view
            .expect_request(RequestId(2), (1, 3), &prompt_b, None, 0, false)
            .expect("expected on (1,3)");
        assert_eq!((exp_b.slots[0].replica, exp_b.slots[0].scheduler), (1, 3));

        // Confirm `(0, 2)` on device tier; `(1, 3)` remains expected without interference.
        let confirmed = view
            .apply_delta(
                0,
                wire::CacheDelta {
                    scheduler: 2,
                    reset: false,
                    scope: None,
                    entries: keys_a
                        .iter()
                        .map(|&key_prefix| wire::CacheEntry {
                            key_prefix,
                            tiers: u32::from(CACHE_TIER_DEVICE),
                        })
                        .collect(),
                },
            )
            .expect("confirm (0,2)");
        assert_eq!(
            (confirmed.slots[0].replica, confirmed.slots[0].scheduler),
            (0, 2)
        );
        assert!(
            confirmed.slots[0]
                .entries
                .iter()
                .all(|e| e.tiers == u32::from(CACHE_TIER_DEVICE))
        );

        let snap = view.full_snapshot(true);
        assert_eq!(snap.slots.len(), 8);
        assert_eq!(snap.reporting, Some(true));
        let slot_1_3 = snap
            .slots
            .iter()
            .find(|s| (s.replica, s.scheduler) == (1, 3))
            .expect("slot (1,3) present");
        assert_eq!(slot_1_3.entries.len(), keys_b.len());
        assert!(
            slot_1_3
                .entries
                .iter()
                .all(|e| e.tiers == u32::from(CACHE_TIER_EXPECTED))
        );

        // Clearing request 2 releases only `(1, 3)` expected entries; `(0, 2)` confirmed stays.
        let cleared = view
            .clear_request(RequestId(2))
            .expect("clear expected on (1,3)");
        assert_eq!(
            (cleared.slots[0].replica, cleared.slots[0].scheduler),
            (1, 3)
        );
        let snap_after = view.full_snapshot(true);
        let slot_0_2 = snap_after
            .slots
            .iter()
            .find(|s| (s.replica, s.scheduler) == (0, 2))
            .expect("slot (0,2) present");
        assert_eq!(slot_0_2.entries.len(), keys_a.len());
    }
}
