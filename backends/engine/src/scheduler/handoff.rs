//! Cross-epoch migration, lending, in-place adoption, and shared-prefix handoff tracking.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::time::Instant;

use proto::request::{Event, RequestId};
use storage::Key;
use storage::runtime::{self, OwnerId};

use super::{Scheduler, prefix_seed, serving};

/// Wire payload, arena byte needs, and latency timestamps of an active handoff import whose
/// lifecycle state (`pending`, `submitted`, shortage-wait, priority order) is owned by
/// [`hlse_core::serving::Serving`].
pub(super) struct PendingImport {
    pub(super) token: hlse_core::serving::Import,
    pub(super) request: runtime::Request,
    pub(super) began: Instant,
    pub(super) submitted_at: Option<Instant>,
    /// Exact byte needs per target arena (`group.regions(class)[0]`, never `joint_usage`).
    pub(super) needs: HashMap<u32, u64>,
}

/// A request's move to another group (`Migrate`) under way: the pool lends its old owner, the
/// new owner imports every position it holds, and commits the shared blocks the new group did not
/// know under their keys.
pub(super) struct Moving {
    pub(super) migrate: hlse_core::serving::Migrate,
    /// The old owner, lent for the import.
    pub(super) from: OwnerId,
    /// What the new owner imports: `(class, first block, blocks)`.
    pub(super) tables: Vec<(u8, u32, u32)>,
    /// The copied shared blocks to commit once imported, `(class, position, key)`, in the order
    /// of `Migrate::copied`, each with the identity its commit gave (`Some(None)`: not
    /// published; `None`: not answered yet).
    pub(super) commits: Vec<(u8, u32, Key, Option<Option<usize>>)>,
}

/// Tracks shared blocks held in-place by migrated continuations (`Request::Take` -> duplicate
/// `Cell::Own` in `core::contexts`) so every holder-count and unheld-block query in the scheduler
/// agrees with the BufferPool's reference counts without altering `core/`.
#[derive(Default)]
pub(super) struct AdoptedHolders {
    /// `(group, key) -> (ctx, holder_count)` for active in-place adopted `Cell::Own` cells.
    counts: HashMap<(usize, Key), (usize, usize)>,
    /// `(group, ctx) -> keys` with `holder_count > 0`, enabling O(1) fast-path unheld checks.
    by_ctx: HashMap<(usize, usize), HashSet<Key>>,
}

impl AdoptedHolders {
    /// Records one in-place adopted holder of `key` in `(group, ctx)`.
    pub(super) fn increment(&mut self, group: usize, ctx: usize, key: Key) {
        match self.counts.get_mut(&(group, key)) {
            Some((_, count)) => {
                *count = count.saturating_add(1);
            }
            None => {
                self.counts.insert((group, key), (ctx, 1));
                self.by_ctx.entry((group, ctx)).or_default().insert(key);
            }
        }
    }

    /// Removes one in-place adopted holder of `key` in `group`, pruning zero-count entries.
    pub(super) fn decrement(&mut self, group: usize, key: Key) {
        let remove_ctx = match self.counts.get_mut(&(group, key)) {
            Some((recorded_ctx, count)) => {
                *count = count.saturating_sub(1);
                (*count == 0).then_some(*recorded_ctx)
            }
            None => return,
        };
        if let Some(recorded_ctx) = remove_ctx {
            self.counts.remove(&(group, key));
            let empty = if let Some(keys) = self.by_ctx.get_mut(&(group, recorded_ctx)) {
                keys.remove(&key);
                keys.is_empty()
            } else {
                false
            };
            if empty {
                self.by_ctx.remove(&(group, recorded_ctx));
            }
        }
    }

    /// Number of active in-place adopted `Cell::Own` holders of `key` on `group`.
    pub(super) fn holder_count(&self, group: usize, key: &Key) -> usize {
        if self.counts.is_empty() {
            return 0;
        }
        self.counts
            .get(&(group, *key))
            .map_or(0, |&(_, count)| count)
    }

    /// Combined holder count across `core::contexts` (`Cell::Shared`) and in-place adopted
    /// continuations (`Cell::Own` in `Contexts`, shared `Request::Take` in `BufferPool`).
    pub(super) fn effective_holder_count(
        &self,
        contexts: &hlse_core::contexts::Contexts,
        group: usize,
        key: &Key,
    ) -> usize {
        contexts
            .holder_count(group, &hlse_core::key::Key(key.0))
            .saturating_add(self.holder_count(group, key))
    }

    /// Number of published blocks in `(group, ctx)` that `contexts` currently counts as unheld
    /// (`contexts.holder_count == 0`) while at least one in-place adopted continuation holds them.
    pub(super) fn unheld_overlap(
        &self,
        contexts: &hlse_core::contexts::Contexts,
        group: usize,
        ctx: usize,
    ) -> usize {
        let Some(keys) = self.by_ctx.get(&(group, ctx)) else {
            return 0;
        };
        keys.iter()
            .filter(|key| contexts.holder_count(group, &hlse_core::key::Key(key.0)) == 0)
            .count()
    }

    /// Exact count of named published blocks in `(group, ctx)` with zero effective holders.
    pub(super) fn effective_unheld_named_count(
        &self,
        contexts: &hlse_core::contexts::Contexts,
        group: usize,
        ctx: usize,
    ) -> usize {
        let raw = contexts.unheld_named_count(group, ctx);
        if raw == 0 || self.counts.is_empty() {
            return raw;
        }
        raw.saturating_sub(self.unheld_overlap(contexts, group, ctx))
    }

    /// Whether `(group, ctx)` has at least one named published block with zero effective holders,
    /// using an O(1) pigeonhole fast path whenever `raw > adopted_keys.len()`.
    pub(super) fn has_effective_unheld_named(
        &self,
        contexts: &hlse_core::contexts::Contexts,
        group: usize,
        ctx: usize,
    ) -> bool {
        let raw = contexts.unheld_named_count(group, ctx);
        if raw == 0 {
            return false;
        }
        let Some(keys) = self.by_ctx.get(&(group, ctx)) else {
            return true;
        };
        if raw > keys.len() {
            return true;
        }
        let mut remaining_possible = keys.len();
        let mut overlap = 0usize;
        for key in keys {
            if contexts.holder_count(group, &hlse_core::key::Key(key.0)) == 0 {
                overlap += 1;
            } else {
                remaining_possible -= 1;
                if raw > remaining_possible {
                    return true;
                }
            }
        }
        raw > overlap
    }

    /// Whether no in-place adopted holders are currently tracked.
    #[cfg(test)]
    pub(super) fn is_empty(&self) -> bool {
        self.counts.is_empty() && self.by_ctx.is_empty()
    }
}

/// Cross-epoch handoff, pre-copy, in-place adoption, prefix seeding, and cross-group move state.
pub(super) struct HandoffState {
    /// `Migratable` terminals waiting for their owner's commits to finish before leaving.
    pub(super) migrations: HashMap<RequestId, (OwnerId, Event)>,
    /// The machine's `Lend` of each owner whose lend the pool has not answered.
    pub(super) lending: HashMap<OwnerId, hlse_core::serving::Lend>,
    /// Active handoff imports by borrower owner.
    pub(super) importing: HashMap<OwnerId, PendingImport>,
    /// Pre-copy holder owners keyed by predecessor `(session, owner)`.
    pub(super) holders: serving::Holders,
    /// Deadline after `Resume` to release unconsumed pre-copy holders.
    pub(super) holders_until: Option<Instant>,
    /// In-place adoptions of lent requests' committed blocks whose pool answers are outstanding.
    pub(super) adoptions: serving::Adoptions,
    /// Positions already held by a continuation's owner before `Import` (pre-copy + in-place).
    pub(super) adopted: HashMap<OwnerId, BTreeMap<u8, BTreeSet<u32>>>,
    /// Continuation owners whose in-place `Request::Take` adoption pass has already completed.
    pub(super) adoptions_done: HashSet<OwnerId>,
    /// Blocks a continuation's owner took in place from its lent owner (`(class, position)`).
    pub(super) in_place: HashMap<OwnerId, BTreeSet<(u8, u32)>>,
    /// In-place `Request::Take` shared blocks whose `core::contexts` cells remained `Cell::Own`.
    pub(super) adopted_holders: AdoptedHolders,
    /// Active pre-copy operation (`Message::Precopy`), if any.
    pub(super) precopy: Option<serving::Precopy>,
    /// Active predecessor-side shared-prefix pin operation (`Message::PinSharedPrefixes`).
    pub(super) prefix_pin: Option<prefix_seed::PrefixPin>,
    /// Active target-side cross-layout shared-prefix seeding (`Message::SeedSharedPrefixes`).
    pub(super) prefix_seed: Option<prefix_seed::PrefixSeed>,
    /// Moves between worker groups under way, by the new owner (`Migrate`).
    pub(super) moving: HashMap<OwnerId, Moving>,
    /// Transports the session's Storage Server uses to cross hosts during handoffs.
    pub(super) transports: Vec<runtime::TransportCode>,
    /// Scheduler's session identifier with the buffer pool.
    pub(super) session: u32,
}

impl HandoffState {
    pub(super) fn new(transports: Vec<runtime::TransportCode>, session: u32) -> Self {
        Self {
            migrations: HashMap::new(),
            lending: HashMap::new(),
            importing: HashMap::new(),
            holders: HashMap::new(),
            holders_until: None,
            adoptions: HashMap::new(),
            adopted: HashMap::new(),
            adoptions_done: HashSet::new(),
            in_place: HashMap::new(),
            adopted_holders: AdoptedHolders::default(),
            precopy: None,
            prefix_pin: None,
            prefix_seed: None,
            moving: HashMap::new(),
            transports,
            session,
        }
    }
}

impl Scheduler {
    /// Combined holder count of `key` on `group`, summing `core::contexts` (`Cell::Shared`) and
    /// active in-place adopted continuations (`Request::Take` -> `Cell::Own` duplicates).
    pub(in crate::scheduler) fn effective_holder_count(&self, group: usize, key: &Key) -> usize {
        self.handoff
            .adopted_holders
            .effective_holder_count(self.serving.contexts(), group, key)
    }

    /// Exact count of named published blocks in `(group, ctx)` with zero effective holders.
    pub(in crate::scheduler) fn effective_unheld_named_count(
        &self,
        group: usize,
        ctx: usize,
    ) -> usize {
        self.handoff.adopted_holders.effective_unheld_named_count(
            self.serving.contexts(),
            group,
            ctx,
        )
    }

    /// Whether `(group, ctx)` holds at least one named published block with zero effective
    /// holders.
    pub(in crate::scheduler) fn has_effective_unheld_named(
        &self,
        group: usize,
        ctx: usize,
    ) -> bool {
        self.handoff
            .adopted_holders
            .has_effective_unheld_named(self.serving.contexts(), group, ctx)
    }

    /// Records that request `id` holds each `(context, index, key)` on `group` via in-place
    /// `Request::Take` while `core::contexts` kept the cell as a duplicate `Cell::Own`.
    pub(in crate::scheduler) fn track_adopted_holders(
        &mut self,
        id: RequestId,
        group: usize,
        entries: &[(usize, usize, Key)],
    ) {
        if entries.is_empty() {
            return;
        }
        let first_appended = (!self.arenas.overwritten.is_empty())
            .then(|| self.first_appended())
            .flatten();
        let mut touched_first_appended = false;
        if let Some(entry) = self.requests.get_mut(&id) {
            entry.binding.adopted_shared.reserve(entries.len());
            for &(context, index, key) in entries {
                if let Some((old_group, old_key)) = entry
                    .binding
                    .adopted_shared
                    .insert((context, index), (group, key))
                {
                    self.handoff.adopted_holders.decrement(old_group, old_key);
                }
                self.handoff.adopted_holders.increment(group, context, key);
                if first_appended == Some(context) {
                    touched_first_appended = true;
                }
            }
        }
        if touched_first_appended {
            self.blocks.shared_snapshot_anchors_dirty = true;
        }
    }

    /// Releases all in-place adopted holder counts owned by request `id` (for example after a
    /// cross-group migration's old owner finishes lending and leaves the source group).
    pub(in crate::scheduler) fn clear_adopted_holders_for_request(&mut self, id: RequestId) {
        let Some(entry) = self.requests.get_mut(&id) else {
            return;
        };
        for (_, (group, key)) in std::mem::take(&mut entry.binding.adopted_shared) {
            self.handoff.adopted_holders.decrement(group, key);
        }
    }
}
