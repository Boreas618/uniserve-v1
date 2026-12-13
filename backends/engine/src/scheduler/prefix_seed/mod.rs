//! Cross-layout shared-prefix zero-recompute seeding.
//!
//! During a compatible cross-layout hot update (`TP4 <-> TP2`, `TP4 <-> TP8`, etc.) where weights,
//! kernel numerics, and KV encodings are unchanged, the target layout opens with a fresh `key_root`
//! and an empty prefix catalogue (`learned = 0`).
//!
//! 1. The predecessor scheduler (`Message::PinSharedPrefixes`) extracts deduplicated hot shared
//!    prefixes from running requests, attaches a temporary helper owner per prefix, and pins (or
//!    host-loads) every required appended block and boundary `overwritten` snapshot at its exact
//!    block depth.
//! 2. The target scheduler (`Message::SeedSharedPrefixes`) verifies strict compatibility (cross-
//!    layout, identical `Numerics`, identical context declarations and `block_size`, and
//!    `prefix_caching == true`), attaches a temporary `seed_owner`, and submits `Request::Import`
//!    from each pinned predecessor owner:
//!    - Appended blocks already pre-copied hit `imported_sources` with **zero duplicate HBM copy**.
//!    - Boundary `overwritten` checkpoints are resharded directly by `CopyEngine` / `LocalCopy`.
//! 3. Once each `Import` lands, the target computes its own `key_root`-rooted digests via
//!    [`hlse_core::contexts::Chained`] and submits `Request::Commit { after: Vec::new() }` for
//!    every block, atomically promoting imported blocks from `imported_sources` into the target's
//!    prefix cache (`self.cache` / `kv_ro`) while preserving every existing `precopy` holder's
//!    `Held::Shared` pin.
//! 4. After detaching temporary helper owners on both target and predecessor (guaranteed even on
//!    cancellation or error), the target refreshes its catalogue (`list_catalogue_for_seed`) so
//!    its serving machine knows every seeded block and `KeyForm::Snapshot` before promotion opens.

use std::collections::{BTreeMap, HashMap};
use std::sync::mpsc;
use std::time::Instant;

use crossbeam_channel::Sender;
use hlse_core::contexts::{Chained, ContextDecl};
use hlse_core::key::Key as CoreKey;
use storage::Key;
use storage::runtime::{Completion, OwnerId};

use super::Scheduler;
use crate::batch::Numerics;

mod pin;
mod seed;

#[cfg(test)]
mod tests;

/// One deduplicated shared prefix pinned on a live predecessor scheduler, ready for cross-layout
/// `Request::Import` + `Request::Commit` seeding on the target scheduler.
#[derive(Clone, Debug)]
pub struct PinnedSharedPrefix {
    /// Predecessor scheduler's buffer-pool session id.
    pub pred_session: u32,
    /// Temporary helper owner on the predecessor holding every block named in `tables`.
    pub pred_owner: OwnerId,
    /// Predecessor group's `lend_root` (used to guarantee seeding only runs cross-layout).
    pub pred_lend_root: [u8; 32],
    /// Predecessor kernel numerics identity (must match target identically).
    pub pred_numerics: Numerics,
    /// Block size in positions (must match target identically).
    pub block_size: usize,
    /// Context class index per logical context declaration.
    pub contexts: Vec<u8>,
    /// Context classes with overwritten recurrent state.
    pub overwritten: Vec<u8>,
    /// Logical context declarations (must match target identically).
    pub decls: Vec<ContextDecl>,
    /// Exact shared prompt token prefix (including any trailing `max_after` tokens required to key
    /// `after > 0` contexts such as MTP up to `blocks`).
    pub prompt_prefix: Vec<u32>,
    /// Tenant cache isolation key of requests sharing this prefix.
    pub isolation_key: Option<u64>,
    /// Adapter id of requests sharing this prefix.
    pub adapter: u32,
    /// Number of full blocks (`>= 1`) covered by this shared prefix.
    pub blocks: usize,
    /// Exact `(class, at, count)` table runs held by `pred_owner` and ready to import.
    pub tables: Vec<(u8, u32, u32)>,
    /// Predecessor active request `(pred_session, Entry::owner)` pairs whose prompts share this
    /// prefix node, allowing target `PrecopyDemand` and `Precopy` to deduct and zero-copy
    /// `Request::Pin` every seeded prefix block across all merged multi-DP predecessor schedulers.
    pub covered_owners: Vec<(u32, OwnerId)>,
}

/// Summary reported back to `epoch::ready_promotion` once cross-layout prefix seeding completes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SeedSummary {
    pub prefixes: usize,
    pub imported_blocks: u64,
    pub committed_blocks: u64,
    pub elapsed_ms: u64,
}

/// Returns `true` iff two context declaration lists agree on logical keying and retention
/// semantics across layouts. Per-rank physical byte sizes (`bytes_per_position`) and display names
/// (`name`) scale with tensor-parallel degree (e.g. `TP4 <-> TP2` doubles per-rank KV and
/// recurrent state bytes) and are intentionally ignored here; physical layout compatibility is
/// verified by `PrefixCompatibility`, `Numerics`, `block_size`, and Storage Server's `arena::plan`.
pub(super) fn decls_keying_compatible(a: &[ContextDecl], b: &[ContextDecl]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b.iter()).all(|(x, y)| {
            x.kind == y.kind
                && x.window == y.window
                && x.by_content == y.by_content
                && x.ahead == y.ahead
                && x.after == y.after
        })
}

/// Returns the inclusive-exclusive block range `[start, end)` required for appended context `ctx`
/// at prefix depth `blocks` blocks, respecting both sliding `window` and `after` lookahead.
pub(super) fn appended_block_range(
    decl: &ContextDecl,
    available_digests: usize,
    blocks: usize,
    block_size: usize,
) -> (usize, usize) {
    let end = blocks.min(available_digests);
    if decl.window == 0 || block_size == 0 {
        return (0, end);
    }
    let window_blocks = decl.window.div_ceil(block_size);
    (end.saturating_sub(window_blocks), end)
}

/// Longest common prefix length (in tokens) of two token slices.
pub(super) fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Hashes a batch of `(salt, prompt)` prefix-trie nodes incrementally: within each `salt`,
/// shorter prefixes are hashed first and every deeper sibling extending an already-hashed prefix
/// reuses its prefix chain and block digests via [`Chained::extend_prefix`], avoiding redundant
/// SHA-256 hashing over shared trunks.
pub(super) fn hash_prefix_trie(
    items: &[(Vec<u8>, Vec<u32>)],
    block_size: usize,
    computation: CoreKey,
    decls: &[ContextDecl],
) -> Vec<Option<Chained>> {
    let mut results: Vec<Option<Chained>> = (0..items.len()).map(|_| None).collect();
    if block_size == 0 || items.is_empty() {
        return results;
    }
    let mut by_salt: BTreeMap<&[u8], Vec<usize>> = BTreeMap::new();
    for (idx, (salt, _)) in items.iter().enumerate() {
        by_salt.entry(salt.as_slice()).or_default().push(idx);
    }
    for (_, mut indices) in by_salt {
        indices.sort_by_key(|&idx| items[idx].1.len());
        let mut built: Vec<usize> = Vec::with_capacity(indices.len());
        for idx in indices {
            let (salt, prompt) = &items[idx];
            let chained = built
                .iter()
                .rev()
                .find_map(|&parent_idx| {
                    let parent = results[parent_idx].as_ref()?;
                    let parent_prompt = parent.prompt();
                    (prompt.len() >= parent_prompt.len() && prompt.starts_with(parent_prompt))
                        .then(|| parent.extend_prefix(prompt.clone(), computation, decls))
                        .flatten()
                })
                .or_else(|| {
                    Chained::new(
                        salt.clone(),
                        prompt.clone(),
                        Vec::new(),
                        block_size,
                        computation,
                        decls,
                    )
                });
            if chained.is_some() {
                built.push(idx);
            }
            results[idx] = chained;
        }
    }
    results
}

/// Deduplicated candidate prefix extracted from active running requests on the predecessor.
pub(super) struct CandidatePrefix {
    pub(super) home: usize,
    pub(super) prompt_prefix: Vec<u32>,
    pub(super) isolation_key: Option<u64>,
    pub(super) adapter: u32,
    pub(super) blocks: usize,
    pub(super) holders: u64,
    pub(super) score: u64,
    pub(super) covered_owners: Vec<OwnerId>,
}

/// One in-flight helper owner on the predecessor pinning/loading blocks of one candidate prefix.
pub(super) struct PinningOwner {
    pub(super) owner: OwnerId,
    pub(super) home: usize,
    pub(super) pred_lend_root: [u8; 32],
    pub(super) prompt_prefix: Vec<u32>,
    pub(super) isolation_key: Option<u64>,
    pub(super) adapter: u32,
    pub(super) blocks: usize,
    /// Required `(class, at, count)` runs once every pin/load succeeds.
    pub(super) tables: Vec<(u8, u32, u32)>,
    /// Predecessor active request owners covered by this prefix node.
    pub(super) covered_owners: Vec<OwnerId>,
    /// Number of outstanding `Pin` or `Load` operations for this owner.
    pub(super) pending_ops: usize,
    /// Set if any required pin/load returned short, failed, or was refused.
    pub(super) failed: bool,
}

/// Phase of an active predecessor-side prefix pinning operation (`Message::PinSharedPrefixes`).
pub(super) enum PrefixPinPhase {
    /// Background `chains` pool is hashing the deduplicated candidate prefix trie.
    Hashing {
        rx: mpsc::Receiver<Vec<Option<Chained>>>,
        computation: CoreKey,
        decls: Vec<ContextDecl>,
        candidates: Vec<CandidatePrefix>,
    },
    /// Helper owners are pinning/loading resolved prefix blocks in the buffer pool.
    Pinning {
        owners: HashMap<OwnerId, PinningOwner>,
        /// In-flight host->device `Request::Load` copies keyed by `RequestId.0`.
        load_copies: HashMap<u64, OwnerId>,
    },
}

/// Active predecessor-side prefix pinning operation (`Message::PinSharedPrefixes`).
pub(super) struct PrefixPin {
    pub(super) reply: Sender<Vec<PinnedSharedPrefix>>,
    pub(super) phase: PrefixPinPhase,
}

impl PrefixPin {
    pub(super) fn is_done(&self) -> bool {
        match &self.phase {
            PrefixPinPhase::Hashing { .. } => false,
            PrefixPinPhase::Pinning { owners, .. } => owners.values().all(|o| o.pending_ops == 0),
        }
    }
}

/// Target-rooted commits and overwritten-snapshot anchors emitted for one seeded prefix.
#[derive(Default)]
pub(super) struct TargetCommits {
    pub(super) commits: Vec<(u8, u32, Key)>,
    pub(super) snapshot_anchors: Vec<(Key, Key)>,
}

/// State of target-rooted trie hashing for [`PrefixSeed`], overlapped with Phase 1 GPU imports.
pub(super) enum SeedCommitPlan {
    Hashing {
        rx: mpsc::Receiver<HashMap<OwnerId, TargetCommits>>,
        computation: CoreKey,
    },
    Ready {
        commits: HashMap<OwnerId, TargetCommits>,
        computation: CoreKey,
    },
    /// Background hashing thread disconnected before sending a result; Phase 2 recomputes inline.
    Failed,
    Consumed,
}

/// Passive post-seed index mapping `(home, pred_session, pred_owner)` ->
/// `(class -> (block_pos -> target_key))` for appended blocks committed into the target's prefix
/// cache so `PrecopyDemand` and `Precopy` skip/zero-copy `Request::Pin` them.
pub(super) type SeededOwners = HashMap<(usize, u32, u64), BTreeMap<u8, BTreeMap<u32, Key>>>;

/// Lifecycle state of target-side prefix seeding (`Message::SeedSharedPrefixes`) and the passive
/// post-seed owner index retained for the immediately following `PrecopyDemand` / `Precopy`.
/// Per-owner import/commit progress lives in `HandoffState::imports` (`ImportPhase::Seed`).
pub(super) enum PrefixSeedState {
    Active {
        /// Monotonic generation id matching `Listing::Catalogue { seed: Some(seed_id), .. }`.
        seed_id: u64,
        reply: Sender<SeedSummary>,
        began: Instant,
        /// Precomputed target-rooted commits overlapped with Phase 1 GPU imports.
        commit_plan: SeedCommitPlan,
        /// Total prefix-group pairs seeded (`committed_blocks > 0`).
        seeded_prefixes: usize,
        imported_blocks: u64,
        committed_blocks: u64,
        /// When `Some(n)`, waiting for `n` queued `Request::List` completions so the target's
        /// serving machine learns every newly committed block before replying.
        awaiting_lists: Option<usize>,
        /// Appended blocks committed for predecessor owners, retained once seeding finishes.
        seeded_owners: SeededOwners,
    },
    /// Completed prefix seed retaining only the lightweight `(home, pred_session, pred_owner)`
    /// block-key index for zero-copy `Request::Pin` during `Precopy`.
    Seeded { owners: SeededOwners },
}

/// Active or completed target-side prefix seeding state stored on `Handoff`.
pub(super) struct PrefixSeed {
    pub(super) state: PrefixSeedState,
}

/// RAII guard that detaches every pinned temporary helper owner on its predecessor scheduler even
/// if target seeding disconnects, fails, or unwinds.
pub(crate) struct PredecessorPinGuard<'a> {
    schedulers: &'a [Sender<super::Message>],
    per_scheduler: Vec<Vec<OwnerId>>,
}

impl Drop for PredecessorPinGuard<'_> {
    fn drop(&mut self) {
        for (inbox, owners) in self.schedulers.iter().zip(self.per_scheduler.drain(..)) {
            if !owners.is_empty() {
                let _ = inbox.send(super::Message::UnpinSharedPrefixes(owners));
            }
        }
    }
}

/// Pins deduplicated hot shared prefixes on one predecessor epoch's schedulers, returning
/// `Some((pinned, guard))` when at least one prefix was pinned.
pub(crate) fn pin_from_predecessor<'a>(
    pred_schedulers: &'a [Sender<super::Message>],
) -> Option<(Vec<PinnedSharedPrefix>, PredecessorPinGuard<'a>)> {
    if pred_schedulers.is_empty() {
        return None;
    }

    let mut pin_replies = Vec::with_capacity(pred_schedulers.len());
    for (index, inbox) in pred_schedulers.iter().enumerate() {
        let (tx, rx) = crossbeam_channel::bounded(1);
        if inbox.send(super::Message::PinSharedPrefixes(tx)).is_ok() {
            pin_replies.push((index, rx));
        }
    }

    let mut pinned: Vec<PinnedSharedPrefix> = Vec::new();
    let mut per_scheduler: Vec<Vec<OwnerId>> = vec![Vec::new(); pred_schedulers.len()];
    let mut redundant: Vec<Vec<OwnerId>> = vec![Vec::new(); pred_schedulers.len()];
    type DedupKey = (Option<u64>, u32, usize, Vec<u32>, Vec<(u8, u32, u32)>);
    let mut seen: HashMap<DedupKey, usize> = HashMap::new();
    for (index, rx) in pin_replies {
        if let Ok(items) = rx.recv() {
            for item in items {
                let key = (
                    item.isolation_key,
                    item.adapter,
                    item.blocks,
                    item.prompt_prefix.clone(),
                    item.tables.clone(),
                );
                if let Some(&kept_idx) = seen.get(&key) {
                    // Cross-scheduler duplicate (e.g., multi-DP predecessors sharing the same
                    // hot prompt): merge all covered `(pred_session, OwnerId)` pairs into the
                    // kept prefix and immediately release this redundant predecessor helper.
                    let kept = &mut pinned[kept_idx];
                    for owner in item.covered_owners {
                        if !kept.covered_owners.contains(&owner) {
                            kept.covered_owners.push(owner);
                        }
                    }
                    redundant[index].push(item.pred_owner);
                } else {
                    let kept_idx = pinned.len();
                    seen.insert(key, kept_idx);
                    per_scheduler[index].push(item.pred_owner);
                    pinned.push(item);
                }
            }
        }
    }
    // Detach deduplicated redundant predecessor helper owners immediately so their pins do not
    // linger across target arena growth and seeding.
    for (inbox, owners) in pred_schedulers.iter().zip(redundant) {
        if !owners.is_empty() {
            let _ = inbox.send(super::Message::UnpinSharedPrefixes(owners));
        }
    }

    let guard = PredecessorPinGuard {
        schedulers: pred_schedulers,
        per_scheduler,
    };
    if pinned.is_empty() {
        drop(guard);
        None
    } else {
        Some((pinned, guard))
    }
}

/// Phase 1 of cross-layout shared-prefix seeding: queries `predecessors` (newest epoch first) and
/// pins deduplicated hot shared prefixes on temporary predecessor helper owners, returning
/// `(pred_epoch, pinned, guard)` for the newest predecessor epoch holding active prefixes.
///
/// Splitting pin from target seed lets `epoch::ready_promotion` size unshared target `kv_rw`
/// regions to the exact deduplicated `pinned` byte footprint BEFORE importing into targets.
pub(crate) fn pin_from_predecessors<'a>(
    predecessors: &'a [(u64, Vec<Sender<super::Message>>)],
) -> Option<(u64, Vec<PinnedSharedPrefix>, PredecessorPinGuard<'a>)> {
    for (pred_epoch, pred_schedulers) in predecessors {
        if let Some((pinned, guard)) = pin_from_predecessor(pred_schedulers) {
            return Some((*pred_epoch, pinned, guard));
        }
    }
    None
}

/// Phase 2 of cross-layout shared-prefix seeding: broadcasts `pinned` prefixes to every target
/// scheduler concurrently so each target imports and commits them into its prefix cache.
pub(crate) fn seed_into_targets(
    deployment: &str,
    target_epoch: u64,
    pred_epoch: u64,
    pinned: &[PinnedSharedPrefix],
    target_schedulers: &[Sender<super::Message>],
) -> SeedSummary {
    let began = Instant::now();
    if target_schedulers.is_empty() || pinned.is_empty() {
        return SeedSummary::default();
    }

    let mut seed_replies = Vec::with_capacity(target_schedulers.len());
    for inbox in target_schedulers {
        let (tx, rx) = crossbeam_channel::bounded(1);
        if inbox
            .send(super::Message::SeedSharedPrefixes(pinned.to_vec(), tx))
            .is_ok()
        {
            seed_replies.push(rx);
        }
    }

    let mut summary = SeedSummary::default();
    for rx in seed_replies {
        if let Ok(part) = rx.recv() {
            summary.prefixes = summary.prefixes.saturating_add(part.prefixes);
            summary.imported_blocks = summary.imported_blocks.saturating_add(part.imported_blocks);
            summary.committed_blocks = summary
                .committed_blocks
                .saturating_add(part.committed_blocks);
        }
    }
    summary.elapsed_ms = began.elapsed().as_millis() as u64;

    tracing::info!(
        deployment,
        pred_epoch,
        target_epoch,
        pinned_prefixes = pinned.len(),
        seeded_prefixes = summary.prefixes,
        imported_blocks = summary.imported_blocks,
        committed_blocks = summary.committed_blocks,
        "finished cross-layout shared prefix seeding from predecessor epoch"
    );
    summary
}

/// Coordinates cross-layout shared-prefix seeding (`PinSharedPrefixes -> SeedSharedPrefixes ->
/// UnpinSharedPrefixes`) from `predecessors` (ordered newest predecessor epoch first) into
/// `target_schedulers`.
///
/// Tries each predecessor epoch in order until one commits at least one block
/// (`summary.committed_blocks > 0`), so a newest predecessor whose prefixes are rejected as
/// incompatible falls through to earlier compatible predecessors rather than seeding nothing.
/// Guarantees predecessor helper-owner detachment via [`PredecessorPinGuard`] before moving on or
/// returning.
#[cfg(test)]
pub(crate) fn seed_from_predecessors(
    deployment: &str,
    target_epoch: u64,
    predecessors: &[(u64, Vec<Sender<super::Message>>)],
    target_schedulers: &[Sender<super::Message>],
) -> SeedSummary {
    if target_schedulers.is_empty() || predecessors.is_empty() {
        return SeedSummary::default();
    }
    let mut last_summary = SeedSummary::default();
    for (pred_epoch, pred_schedulers) in predecessors {
        let Some((pinned, unpin)) = pin_from_predecessor(pred_schedulers) else {
            continue;
        };
        let summary = seed_into_targets(
            deployment,
            target_epoch,
            *pred_epoch,
            &pinned,
            target_schedulers,
        );
        drop(unpin);
        if summary.committed_blocks > 0 {
            return summary;
        }
        last_summary = summary;
    }
    last_summary
}

impl Scheduler {
    /// Aborts any active prefix pin or prefix seed on scheduler drain/shutdown/abandon.
    pub(super) fn abort_prefix_seeding(&mut self) {
        if let Some(pin) = self.handoff.prefix_pin.take() {
            self.abort_prefix_pin(pin);
        }
        if let Some(seed) = self.handoff.prefix_seed.take() {
            self.abort_prefix_seed(seed);
        }
    }

    /// Advances any active background trie hashing for predecessor prefix pins or target prefix
    /// seeding without blocking the scheduler thread.
    pub(super) fn poll_prefix_seeding(&mut self) {
        self.poll_prefix_pin_hashing();
        self.poll_prefix_seed_hashing();
    }

    /// Intercepts queue-pair completions belonging to active `prefix_pin`, `prefix_seed`, or
    /// pre-copy zero-copy holder `Request::Pin` operations. Returns `true` if consumed here.
    pub(super) fn prefix_seed_complete(
        &mut self,
        number: storage::runtime::RequestId,
        request: Option<&storage::runtime::Request>,
        completion: &Completion,
    ) -> bool {
        if self.handle_prefix_pin_completion(number, request, completion) {
            return true;
        }
        if self.handle_prefix_seed_completion(request, completion) {
            return true;
        }
        if self.handle_holder_pin_completion(request, completion) {
            return true;
        }
        false
    }
}
