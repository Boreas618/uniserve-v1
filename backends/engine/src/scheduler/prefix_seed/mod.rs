//! Cross-layout shared-prefix zero-recompute seeding (Class B2-A).
//!
//! During a compatible cross-layout hot update (`TP4 <-> TP2`, `TP4 <-> TP8`, etc.) where weights,
//! kernel numerics, and KV encodings are unchanged, the target layout opens with a fresh `key_root`
//! and an empty prefix catalogue (`learned = 0`). Pre-copy (`serving::precopy`) already transfers
//! the shared appended KV blocks of the predecessor's running requests into the target's
//! session-scoped `imported_sources`, but leaves them outside the target's prefix cache and skips
//! boundary `overwritten` recurrent checkpoints (e.g. GDN/Mamba state snapshots).
//!
//! Immediately after `precopy_beside` completes inside [`crate::process::updates::epoch::ready_promotion`]
//! (and before the target reports `Parked`):
//!
//! 1. The target asks each live co-resident predecessor scheduler (`Message::PinSharedPrefixes`) to
//!    extract its deduplicated hot shared prefixes from running requests, attach a temporary helper
//!    owner per prefix, and pin (or host-load) every required appended block and boundary
//!    `overwritten` snapshot at its exact block depth.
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
//!    timeout or error), the target refreshes its catalogue (`list_catalogue(false)`) so its
//!    serving machine knows every seeded block and `KeyForm::Snapshot` before promotion opens.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

use crossbeam_channel::Sender;
use hlse_core::contexts::{Chained, ContextDecl};
use service::lock;
use storage::Key;
use storage::runtime::{self, Completion, OwnerId};

use super::{Message, Scheduler};
use crate::batch::Numerics;

/// Maximum number of distinct deduplicated shared prefixes seeded per scheduler during one
/// cross-layout update.
mod pin;
mod seed;

#[cfg(test)]
mod tests;

/// Maximum number of distinct deduplicated trie prefixes (shared internal branches + active
/// request leaves) seeded per scheduler during one cross-layout update.
pub(super) const MAX_SEED_PREFIXES: usize = 64;

/// Maximum keys carried by a single `Request::Pin` on the predecessor so every pin request and
/// its `Completion::Pinned` response stay well within any queue-pair ring size.
pub(super) const PIN_CHUNK_BLOCKS: usize = 64;

/// Upper bound for pinning/loading on the predecessor or importing/committing on the target before
/// aborting seeding cleanly without blocking promotion.
pub(super) const SEED_TIMEOUT: Duration = Duration::from_secs(30);

/// Active serving schedulers per `(deployment, epoch)` hosted inside this resident `EngineHost`
/// process, used by `epoch::ready_promotion` to reach the live predecessor without altering the
/// daemon wire protocol.
type EpochRegistry = HashMap<(String, u64), Vec<Sender<Message>>>;

fn registry() -> &'static Mutex<EpochRegistry> {
    static REGISTRY: OnceLock<Mutex<EpochRegistry>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Registers the serving schedulers of `(deployment, epoch)` once the epoch is promoted.
pub(crate) fn register_epoch(deployment: &str, epoch: u64, schedulers: Vec<Sender<Message>>) {
    if schedulers.is_empty() {
        return;
    }
    lock(registry()).insert((deployment.to_owned(), epoch), schedulers);
}

/// Removes `(deployment, epoch)` from the process-local active epoch registry when its slot exits.
pub(crate) fn unregister_epoch(deployment: &str, epoch: u64) {
    lock(registry()).remove(&(deployment.to_owned(), epoch));
}

/// Returns active predecessor epochs (`epoch < target_epoch`) of `deployment` in this process,
/// newest first, pruning any epoch whose scheduler channels have all disconnected.
pub(crate) fn active_predecessors(
    deployment: &str,
    target_epoch: u64,
) -> Vec<(u64, Vec<Sender<Message>>)> {
    let mut map = lock(registry());
    let mut stale = Vec::new();
    let mut found: Vec<(u64, Vec<Sender<Message>>)> = Vec::new();
    for ((dep, epoch), schedulers) in map.iter() {
        if dep != deployment || *epoch >= target_epoch {
            continue;
        }
        // Keep only epochs with at least one reachable scheduler.
        if schedulers.is_empty() {
            stale.push((dep.clone(), *epoch));
            continue;
        }
        found.push((*epoch, schedulers.clone()));
    }
    for key in stale {
        map.remove(&key);
    }
    found.sort_by_key(|a| std::cmp::Reverse(a.0));
    found
}

/// One deduplicated shared prefix pinned on a live predecessor scheduler, ready for cross-layout
/// `Request::Import` + `Request::Commit` seeding on the target scheduler.
#[derive(Clone, Debug)]
pub struct PinnedSharedPrefix {
    /// Predecessor scheduler's buffer-pool session id.
    pub pred_session: u32,
    /// Temporary helper owner on the predecessor holding every block named in `tables`.
    pub pred_owner: OwnerId,
    /// Predecessor group's `lend_root` (used to guarantee B2-A only runs cross-layout).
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
/// (`name`) scale with tensor-parallel degree (e.g. `TP4 <-> TP2` doubles per-rank KV and GDN
/// state bytes) and are intentionally ignored here; physical layout compatibility is verified by
/// `SlotModelSignature`, `Numerics`, `block_size`, and Storage Server's `arena::plan`.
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
    ver: usize,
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
                        .then(|| parent.extend_prefix(prompt.clone(), ver, decls))
                        .flatten()
                })
                .or_else(|| {
                    Chained::new(
                        salt.clone(),
                        prompt.clone(),
                        Vec::new(),
                        block_size,
                        ver,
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
        ver: usize,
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
    pub(super) deadline: Instant,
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
        ver: usize,
    },
    Ready {
        commits: HashMap<OwnerId, TargetCommits>,
        ver: usize,
    },
    Consumed,
}

/// Lifecycle phase of one temporary `seed_owner` on the target scheduler.
pub(super) enum SeedOwnerPhase {
    Importing,
    /// `Request::Import` landed; waiting for all sibling `Importing` owners to finish before
    /// submitting `Request::Commit` so `BufferPool::has_inflight_import_reuse` is guaranteed false
    /// across overlapping multi-group shared prefixes.
    Imported,
    Committing {
        remaining: usize,
    },
    Done,
}

/// One in-flight temporary helper owner on the target importing and committing one prefix into one
/// target group.
pub(super) struct SeedingOwner {
    pub(super) owner: OwnerId,
    pub(super) home: usize,
    pub(super) prefix: PinnedSharedPrefix,
    pub(super) phase: SeedOwnerPhase,
    pub(super) imported_blocks: u64,
    pub(super) committed_blocks: u64,
}

/// Active target-side prefix seeding operation (`Message::SeedSharedPrefixes`).
pub(super) struct PrefixSeed {
    pub(super) reply: Sender<SeedSummary>,
    pub(super) began: Instant,
    pub(super) deadline: Instant,
    pub(super) owners: HashMap<OwnerId, SeedingOwner>,
    /// Precomputed target-rooted commits overlapped with Phase 1 GPU imports.
    pub(super) commit_plan: SeedCommitPlan,
    /// Total prefix-group pairs seeded (`committed_blocks > 0`).
    pub(super) seeded_prefixes: usize,
    pub(super) imported_blocks: u64,
    pub(super) committed_blocks: u64,
    /// When `Some(n)`, waiting for `n` queued `Request::List` completions so the target's serving
    /// machine learns every newly committed block before replying.
    pub(super) awaiting_lists: Option<usize>,
}

impl Scheduler {
    /// loop's wakeup timer.
    pub(super) fn prefix_seed_due(&self) -> Option<Instant> {
        match (&self.handoff.prefix_pin, &self.handoff.prefix_seed) {
            (Some(p), Some(s)) => Some(p.deadline.min(s.deadline)),
            (Some(p), None) => Some(p.deadline),
            (None, Some(s)) => Some(s.deadline),
            (None, None) => None,
        }
    }

    /// Aborts any active prefix pin or prefix seed whose timeout expired.
    pub(super) fn expire_prefix_seed(&mut self) {
        let now = self.clock.now();
        if self
            .handoff
            .prefix_pin
            .as_ref()
            .is_some_and(|p| now >= p.deadline)
            && let Some(pin) = self.handoff.prefix_pin.take()
        {
            tracing::warn!("predecessor shared-prefix pin timed out; aborting cleanly");
            self.abort_prefix_pin(pin);
        }
        if self
            .handoff
            .prefix_seed
            .as_ref()
            .is_some_and(|s| now >= s.deadline)
            && let Some(seed) = self.handoff.prefix_seed.take()
        {
            tracing::warn!("target cross-layout prefix seed timed out; aborting cleanly");
            self.abort_prefix_seed(seed);
        }
    }

    /// Aborts any active prefix pin or prefix seed on scheduler shutdown/abandon.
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

    /// Intercepts queue-pair completions belonging to active `prefix_pin` or `prefix_seed` helper
    /// owners. Returns `true` if the completion was consumed here.
    pub(super) fn prefix_seed_complete(
        &mut self,
        number: runtime::RequestId,
        request: Option<&runtime::Request>,
        completion: &Completion,
    ) -> bool {
        if self.handle_prefix_pin_completion(number, request, completion) {
            return true;
        }
        if self.handle_prefix_seed_completion(request, completion) {
            return true;
        }
        false
    }
}

/// Orchestrates Class B2-A cross-layout shared-prefix seeding between live co-resident predecessor
/// schedulers and the target's `schedulers`, guaranteeing predecessor helper owners are detached
/// via RAII guard even on timeout or error.
pub(crate) fn seed_from_predecessors(
    deployment: &str,
    target_epoch: u64,
    target_schedulers: &[Sender<Message>],
) -> SeedSummary {
    let predecessors = active_predecessors(deployment, target_epoch);
    if predecessors.is_empty() || target_schedulers.is_empty() {
        tracing::info!(
            deployment,
            target_epoch,
            predecessors = predecessors.len(),
            target_schedulers = target_schedulers.len(),
            "cross-layout prefix seed skipped: no active co-resident predecessor scheduler"
        );
        return SeedSummary::default();
    }

    let began = Instant::now();
    // RAII guard ensuring every predecessor helper owner pinned during seeding is detached even if
    // target seeding fails or returns early.
    struct UnpinGuard(Vec<(Sender<Message>, Vec<OwnerId>)>);
    impl Drop for UnpinGuard {
        fn drop(&mut self) {
            for (inbox, owners) in self.0.drain(..) {
                if !owners.is_empty() {
                    let _ = inbox.send(Message::UnpinSharedPrefixes(owners));
                }
            }
        }
    }

    let mut pinned_all: Vec<PinnedSharedPrefix> = Vec::new();
    let mut guard = UnpinGuard(Vec::new());
    let pred_epochs: Vec<u64> = predecessors.iter().map(|(e, _)| *e).collect();

    for (pred_epoch, pred_schedulers) in predecessors {
        if !crate::process::control::host::slots_prefix_compatible(
            deployment,
            pred_epoch,
            target_epoch,
        ) {
            tracing::info!(
                deployment,
                pred_epoch,
                target_epoch,
                "cross-layout prefix seed skipped predecessor: model weights, KV encoding, or \
                 prefix_caching differ"
            );
            continue;
        }
        let mut reachable = false;
        for pred_inbox in pred_schedulers {
            let (tx, rx) = crossbeam_channel::bounded(1);
            if pred_inbox.send(Message::PinSharedPrefixes(tx)).is_err() {
                continue;
            }
            reachable = true;
            match rx.recv_timeout(SEED_TIMEOUT) {
                Ok(pinned) if !pinned.is_empty() => {
                    let owners: Vec<OwnerId> = pinned.iter().map(|p| p.pred_owner).collect();
                    guard.0.push((pred_inbox, owners));
                    pinned_all.extend(pinned);
                }
                Ok(_) => {}
                Err(error) => {
                    tracing::warn!(
                        deployment,
                        pred_epoch,
                        target_epoch,
                        ?error,
                        "cross-layout prefix seed timed out or lost predecessor pin reply"
                    );
                    // Close the race where the predecessor sent right after `recv_timeout` woke:
                    // drop `rx` only after checking once, and unpin any late owners immediately.
                    if let Ok(late) = rx.try_recv()
                        && !late.is_empty()
                    {
                        let owners: Vec<OwnerId> = late.iter().map(|p| p.pred_owner).collect();
                        let _ = pred_inbox.send(Message::UnpinSharedPrefixes(owners));
                    }
                }
            }
        }
        if !reachable {
            unregister_epoch(deployment, pred_epoch);
        }
        // Only seed from the newest compatible active predecessor epoch.
        if !pinned_all.is_empty() {
            break;
        }
    }

    if pinned_all.is_empty() {
        let elapsed_ms = began.elapsed().as_millis() as u64;
        tracing::info!(
            deployment,
            target_epoch,
            ?pred_epochs,
            elapsed_ms,
            "cross-layout prefix seed pinned zero prefixes from active predecessors"
        );
        return SeedSummary {
            elapsed_ms,
            ..SeedSummary::default()
        };
    }

    let mut replies = Vec::with_capacity(target_schedulers.len());
    for target_inbox in target_schedulers {
        let (tx, rx) = crossbeam_channel::bounded(1);
        if target_inbox
            .send(Message::SeedSharedPrefixes(pinned_all.clone(), tx))
            .is_ok()
        {
            replies.push(rx);
        }
    }

    let mut total = SeedSummary::default();
    for rx in replies {
        match rx.recv_timeout(SEED_TIMEOUT) {
            Ok(part) => {
                total.prefixes += part.prefixes;
                total.imported_blocks += part.imported_blocks;
                total.committed_blocks += part.committed_blocks;
            }
            Err(error) => {
                tracing::warn!(
                    deployment,
                    target_epoch,
                    ?error,
                    "cross-layout prefix seed timed out or lost target seed reply"
                );
            }
        }
    }
    total.elapsed_ms = began.elapsed().as_millis() as u64;
    if total.committed_blocks == 0 {
        tracing::info!(
            deployment,
            target_epoch,
            pinned_prefixes = pinned_all.len(),
            imported_blocks = total.imported_blocks,
            elapsed_ms = total.elapsed_ms,
            "cross-layout prefix seed completed with zero committed blocks"
        );
    }
    // Drop guard explicitly after every target import has completed so predecessor helper owners
    // detach cleanly.
    drop(guard);
    total
}
