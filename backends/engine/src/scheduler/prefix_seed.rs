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

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Mutex, OnceLock};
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
const MAX_SEED_PREFIXES: usize = 4;

/// Maximum keys carried by a single `Request::Pin` on the predecessor so every pin request and
/// its `Completion::Pinned` response stay well within any queue-pair ring size.
const PIN_CHUNK_BLOCKS: usize = 64;

/// Upper bound for pinning/loading on the predecessor or importing/committing on the target before
/// aborting seeding cleanly without blocking promotion.
const SEED_TIMEOUT: Duration = Duration::from_secs(30);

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
fn decls_keying_compatible(a: &[ContextDecl], b: &[ContextDecl]) -> bool {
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
fn appended_block_range(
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
fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Deduplicated candidate prefix extracted from active running requests on the predecessor.
struct CandidatePrefix {
    home: usize,
    prompt_prefix: Vec<u32>,
    isolation_key: Option<u64>,
    adapter: u32,
    blocks: usize,
    holders: u64,
    score: u64,
}

/// One in-flight helper owner on the predecessor pinning/loading blocks of one candidate prefix.
struct PinningOwner {
    owner: OwnerId,
    home: usize,
    pred_lend_root: [u8; 32],
    prompt_prefix: Vec<u32>,
    isolation_key: Option<u64>,
    adapter: u32,
    blocks: usize,
    /// Required `(class, at, count)` runs once every pin/load succeeds.
    tables: Vec<(u8, u32, u32)>,
    /// Number of outstanding `Pin` or `Load` operations for this owner.
    pending_ops: usize,
    /// Set if any required pin/load returned short, failed, or was refused.
    failed: bool,
}

/// Active predecessor-side prefix pinning operation (`Message::PinSharedPrefixes`).
pub(super) struct PrefixPin {
    reply: Sender<Vec<PinnedSharedPrefix>>,
    deadline: Instant,
    owners: HashMap<OwnerId, PinningOwner>,
    /// In-flight host->device `Request::Load` copies keyed by `RequestId.0`.
    load_copies: HashMap<u64, OwnerId>,
}

impl PrefixPin {
    fn is_done(&self) -> bool {
        self.owners.values().all(|o| o.pending_ops == 0)
    }
}

/// Target-rooted commits and overwritten-snapshot anchors emitted for one seeded prefix.
#[derive(Default)]
struct TargetCommits {
    commits: Vec<(u8, u32, Key)>,
    snapshot_anchors: Vec<(Key, Key)>,
}

/// Lifecycle phase of one temporary `seed_owner` on the target scheduler.
enum SeedOwnerPhase {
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
struct SeedingOwner {
    owner: OwnerId,
    home: usize,
    prefix: PinnedSharedPrefix,
    phase: SeedOwnerPhase,
    imported_blocks: u64,
    committed_blocks: u64,
}

/// Active target-side prefix seeding operation (`Message::SeedSharedPrefixes`).
pub(super) struct PrefixSeed {
    reply: Sender<SeedSummary>,
    began: Instant,
    deadline: Instant,
    owners: HashMap<OwnerId, SeedingOwner>,
    /// Total prefix-group pairs seeded (`committed_blocks > 0`).
    seeded_prefixes: usize,
    imported_blocks: u64,
    committed_blocks: u64,
    /// When `Some(n)`, waiting for `n` queued `Request::List` completions so the target's serving
    /// machine learns every newly committed block before replying.
    awaiting_lists: Option<usize>,
}

impl Scheduler {
    /// Extracts deduplicated shared prefixes from active running requests on this predecessor
    /// scheduler, pins/loads their blocks onto temporary helper owners, and replies once ready.
    pub(super) fn start_pin_shared_prefixes(&mut self, reply: Sender<Vec<PinnedSharedPrefix>>) {
        // Abort any stale earlier pin request cleanly before starting a fresh one.
        if let Some(earlier) = self.prefix_pin.take() {
            self.abort_prefix_pin(earlier);
        }

        if self.block_size == 0 || self.contexts.is_empty() {
            let _ = reply.send(Vec::new());
            return;
        }

        let candidates = self.extract_candidate_prefixes();
        if candidates.is_empty() {
            tracing::info!(
                scheduler = self.index,
                active_requests = self.cache.len(),
                "predecessor cross-layout prefix pin found no candidate shared prefixes"
            );
            let _ = reply.send(Vec::new());
            return;
        }

        let ver = self.serving.contexts().version();
        let decls = self.serving.contexts().decls().to_vec();
        let tier_set: HashSet<hlse_core::key::Key> =
            if self.serving.contexts().tier_blocks().len() == 0 {
                HashSet::new()
            } else {
                self.serving
                    .contexts()
                    .tier_blocks()
                    .map(|(k, _)| k)
                    .collect()
            };
        let mut shared_sets: HashMap<usize, HashSet<hlse_core::key::Key>> = HashMap::new();
        let mut owners: HashMap<OwnerId, PinningOwner> = HashMap::new();

        for candidate in candidates {
            let home = candidate.home;
            if self
                .groups
                .get(home)
                .is_none_or(|g| g.held >= g.capacity.slots)
            {
                tracing::info!(
                    scheduler = self.index,
                    home,
                    candidate_blocks = candidate.blocks,
                    "predecessor cross-layout prefix pin skipped candidate: group slots full"
                );
                continue;
            }
            let root = self.key_root(home);
            let salt =
                super::serving::isolation_salt(&root, candidate.isolation_key, candidate.adapter);
            let Some(chained) = Chained::new(
                salt,
                candidate.prompt_prefix.clone(),
                Vec::new(),
                self.block_size,
                ver,
                &decls,
            ) else {
                continue;
            };

            let shared_set = shared_sets.entry(home).or_insert_with(|| {
                self.serving
                    .contexts()
                    .shared_blocks(home)
                    .map(|(k, _)| k)
                    .collect()
            });

            // Select the deepest block depth `k <= candidate.blocks` where EVERY required block
            // (appended ranges + overwritten boundary snapshot) exists in either device or host
            // tier on this predecessor.
            let Some((blocks, pin_ops, load_ops, tables)) = self.resolve_resident_prefix_ops(
                &chained,
                &decls,
                ver,
                candidate.blocks,
                shared_set,
                &tier_set,
            ) else {
                tracing::info!(
                    scheduler = self.index,
                    home,
                    candidate_blocks = candidate.blocks,
                    holders = candidate.holders,
                    shared_blocks = shared_set.len(),
                    tier_blocks = tier_set.len(),
                    "predecessor cross-layout prefix pin skipped candidate: required blocks or \
                     overwritten snapshot unavailable in device/host catalogue"
                );
                continue;
            };

            let max_after = decls.iter().map(|d| d.after).max().unwrap_or(0);
            let trimmed_len = blocks
                .saturating_mul(self.block_size)
                .saturating_add(max_after)
                .min(candidate.prompt_prefix.len());
            let prompt_prefix = candidate.prompt_prefix[..trimmed_len].to_vec();

            let owner = self.alloc_owner();
            let group = self.groups[home].id();
            self.groups[home].held += 1;
            self.pair.submit(runtime::Request::Attach { owner, group });

            let mut pending_ops = 0usize;
            for (class, at, keys) in pin_ops {
                for (chunk_idx, chunk) in keys.chunks(PIN_CHUNK_BLOCKS).enumerate() {
                    let chunk_at = at.saturating_add((chunk_idx * PIN_CHUNK_BLOCKS) as u32);
                    self.pair.submit(runtime::Request::Pin {
                        owner,
                        class,
                        at: chunk_at,
                        keys: chunk.to_vec(),
                    });
                    pending_ops += 1;
                }
            }
            for (class, at, key) in load_ops {
                self.pair.submit(runtime::Request::Load {
                    owner,
                    class,
                    at,
                    keys: vec![key],
                });
                pending_ops += 1;
            }

            let pred_lend_root = self.lend_root(home);
            owners.insert(
                owner,
                PinningOwner {
                    owner,
                    home,
                    pred_lend_root,
                    prompt_prefix,
                    isolation_key: candidate.isolation_key,
                    adapter: candidate.adapter,
                    blocks,
                    tables,
                    pending_ops,
                    failed: false,
                },
            );
        }

        if owners.is_empty() {
            let _ = reply.send(Vec::new());
            return;
        }

        let pin = PrefixPin {
            reply,
            deadline: self.clock.now() + SEED_TIMEOUT,
            owners,
            load_copies: HashMap::new(),
        };
        if pin.is_done() {
            self.finish_prefix_pin(pin);
        } else {
            self.prefix_pin = Some(pin);
        }
    }

    /// Detaches temporary predecessor helper owners previously returned by
    /// `Message::PinSharedPrefixes`.
    pub(super) fn unpin_shared_prefixes(&mut self, owners: Vec<OwnerId>) {
        for owner in owners {
            let home = self
                .pair
                .group_of(owner)
                .and_then(|group| self.group_index(group));
            if let Some(home) = home {
                self.detaching.insert(owner, home);
                self.pair.submit(runtime::Request::Detach {
                    owner,
                    after: Vec::new(),
                });
            }
        }
    }

    /// Imports pinned predecessor shared prefixes into temporary target owners, promotes them into
    /// the target's prefix cache via `Request::Commit { after: [] }`, and refreshes the target's
    /// catalogue before replying with [`SeedSummary`].
    pub(super) fn start_seed_shared_prefixes(
        &mut self,
        prefixes: Vec<PinnedSharedPrefix>,
        reply: Sender<SeedSummary>,
    ) {
        if let Some(earlier) = self.prefix_seed.take() {
            self.abort_prefix_seed(earlier);
        }

        let began = self.clock.now();
        if !self.budget.prefix_caching || prefixes.is_empty() || self.block_size == 0 {
            tracing::info!(
                scheduler = self.index,
                prefix_caching = self.budget.prefix_caching,
                prefixes = prefixes.len(),
                block_size = self.block_size,
                "target cross-layout prefix seed skipped before import"
            );
            let _ = reply.send(SeedSummary::default());
            return;
        }
        let Some(&transport) = self.transports.first() else {
            tracing::warn!("cross-layout prefix seed skipped: Storage Server states no transport");
            let _ = reply.send(SeedSummary::default());
            return;
        };

        let target_decls = self.serving.contexts().decls().to_vec();
        let mut owners: HashMap<OwnerId, SeedingOwner> = HashMap::new();

        for prefix in prefixes {
            let numerics_ok = prefix.pred_numerics == self.numerics;
            let block_size_ok = prefix.block_size == self.block_size;
            let contexts_ok = prefix.contexts == self.contexts;
            let overwritten_ok = prefix.overwritten == self.overwritten;
            let decls_ok = decls_keying_compatible(&prefix.decls, &target_decls);
            if prefix.blocks == 0
                || prefix.tables.is_empty()
                || !numerics_ok
                || !block_size_ok
                || !contexts_ok
                || !overwritten_ok
                || !decls_ok
            {
                tracing::info!(
                    scheduler = self.index,
                    blocks = prefix.blocks,
                    tables = prefix.tables.len(),
                    numerics_ok,
                    block_size_ok,
                    contexts_ok,
                    overwritten_ok,
                    decls_ok,
                    "target cross-layout prefix seed skipped incompatible predecessor prefix"
                );
                continue;
            }

            for home in 0..self.groups.len() {
                // Class B2-A applies strictly to cross-layout transitions (`lend_root` differs);
                // same-layout epochs share `kv_ro` directly (Class B1).
                if self.lend_root(home) == prefix.pred_lend_root {
                    tracing::info!(
                        scheduler = self.index,
                        home,
                        "target cross-layout prefix seed skipped same-layout lend_root"
                    );
                    continue;
                }
                if self.groups[home].held >= self.groups[home].capacity.slots {
                    tracing::info!(
                        scheduler = self.index,
                        home,
                        held = self.groups[home].held,
                        slots = self.groups[home].capacity.slots,
                        "target cross-layout prefix seed skipped group: no free owner slot"
                    );
                    continue;
                }

                let owner = self.alloc_owner();
                let group = self.groups[home].id();
                self.groups[home].held += 1;
                self.pair.submit(runtime::Request::Attach { owner, group });
                self.pair.submit(runtime::Request::Import {
                    owner,
                    tables: prefix.tables.clone(),
                    lender: runtime::Lender {
                        endpoint: None,
                        session: prefix.pred_session,
                        owner: prefix.pred_owner,
                    },
                    push: false,
                    transport,
                    trace: 0,
                });

                owners.insert(
                    owner,
                    SeedingOwner {
                        owner,
                        home,
                        prefix: prefix.clone(),
                        phase: SeedOwnerPhase::Importing,
                        imported_blocks: 0,
                        committed_blocks: 0,
                    },
                );
            }
        }

        if owners.is_empty() {
            let elapsed_ms = self
                .clock
                .now()
                .saturating_duration_since(began)
                .as_millis() as u64;
            tracing::info!(
                scheduler = self.index,
                elapsed_ms,
                "target cross-layout prefix seed queued zero import owners"
            );
            let _ = reply.send(SeedSummary {
                elapsed_ms,
                ..SeedSummary::default()
            });
            return;
        }

        self.prefix_seed = Some(PrefixSeed {
            reply,
            began,
            deadline: began + SEED_TIMEOUT,
            owners,
            seeded_prefixes: 0,
            imported_blocks: 0,
            committed_blocks: 0,
            awaiting_lists: None,
        });
    }

    /// Nearest deadline among active predecessor-pin or target-seed operations for the scheduler
    /// loop's wakeup timer.
    pub(super) fn prefix_seed_due(&self) -> Option<Instant> {
        match (&self.prefix_pin, &self.prefix_seed) {
            (Some(p), Some(s)) => Some(p.deadline.min(s.deadline)),
            (Some(p), None) => Some(p.deadline),
            (None, Some(s)) => Some(s.deadline),
            (None, None) => None,
        }
    }

    /// Aborts any active prefix pin or prefix seed whose timeout expired.
    pub(super) fn expire_prefix_seed(&mut self) {
        let now = self.clock.now();
        if self.prefix_pin.as_ref().is_some_and(|p| now >= p.deadline)
            && let Some(pin) = self.prefix_pin.take()
        {
            tracing::warn!("predecessor shared-prefix pin timed out; aborting cleanly");
            self.abort_prefix_pin(pin);
        }
        if self.prefix_seed.as_ref().is_some_and(|s| now >= s.deadline)
            && let Some(seed) = self.prefix_seed.take()
        {
            tracing::warn!("target cross-layout prefix seed timed out; aborting cleanly");
            self.abort_prefix_seed(seed);
        }
    }

    /// Aborts any active prefix pin or prefix seed on scheduler shutdown/abandon.
    pub(super) fn abort_prefix_seeding(&mut self) {
        if let Some(pin) = self.prefix_pin.take() {
            self.abort_prefix_pin(pin);
        }
        if let Some(seed) = self.prefix_seed.take() {
            self.abort_prefix_seed(seed);
        }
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

    /// Invoked right after `self.responded` processes a `Request::List` completion so a target
    /// `PrefixSeed` waiting for its post-commit `list_catalogue(false)` completes once the serving
    /// machine has learned every seeded block.
    pub(super) fn on_prefix_seed_listed(&mut self) {
        let done = if let Some(seed) = self.prefix_seed.as_mut()
            && let Some(remaining) = seed.awaiting_lists.as_mut()
        {
            *remaining = remaining.saturating_sub(1);
            *remaining == 0
        } else {
            false
        };
        if done && let Some(seed) = self.prefix_seed.take() {
            let summary = SeedSummary {
                prefixes: seed.seeded_prefixes,
                imported_blocks: seed.imported_blocks,
                committed_blocks: seed.committed_blocks,
                elapsed_ms: self
                    .clock
                    .now()
                    .saturating_duration_since(seed.began)
                    .as_millis() as u64,
            };
            tracing::info!(
                scheduler = self.index,
                prefixes = summary.prefixes,
                imported_blocks = summary.imported_blocks,
                committed_blocks = summary.committed_blocks,
                elapsed_ms = summary.elapsed_ms,
                "cross-layout shared prefix seeding completed"
            );
            let _ = seed.reply.send(summary);
        }
    }

    /// Handles a completion targeting an active `PrefixPin` helper owner on the predecessor.
    fn handle_prefix_pin_completion(
        &mut self,
        number: runtime::RequestId,
        request: Option<&runtime::Request>,
        completion: &Completion,
    ) -> bool {
        let Some(pin) = self.prefix_pin.as_mut() else {
            return false;
        };

        let mut follow_up_pin: Option<(OwnerId, u8, u32, Vec<Key>)> = None;
        let mut carrier_group: Option<runtime::GroupId> = None;
        let handled = match (request, completion) {
            (
                Some(runtime::Request::Pin {
                    owner,
                    class,
                    at,
                    keys,
                }),
                Completion::Pinned { blocks, .. },
            ) if pin.owners.contains_key(owner) => {
                if let Some(state) = pin.owners.get_mut(owner) {
                    if blocks.len() < keys.len() {
                        tracing::info!(
                            scheduler = self.index,
                            owner = owner.0,
                            class,
                            at,
                            requested = keys.len(),
                            pinned = blocks.len(),
                            "predecessor cross-layout prefix pin returned short; dropping prefix"
                        );
                        state.failed = true;
                    }
                    state.pending_ops = state.pending_ops.saturating_sub(1);
                }
                true
            }
            (
                Some(runtime::Request::Pin {
                    owner, class, at, ..
                }),
                other,
            ) if pin.owners.contains_key(owner) => {
                tracing::info!(
                    scheduler = self.index,
                    owner = owner.0,
                    class,
                    at,
                    ?other,
                    "predecessor cross-layout prefix pin failed; dropping prefix"
                );
                if let Some(state) = pin.owners.get_mut(owner) {
                    state.failed = true;
                    state.pending_ops = state.pending_ops.saturating_sub(1);
                }
                true
            }
            (Some(runtime::Request::Load { owner, .. }), Completion::Copy { group, .. })
                if pin.owners.contains_key(owner) =>
            {
                pin.load_copies.insert(number.0, *owner);
                carrier_group = Some(*group);
                true
            }
            // `BufferPool::load` returns immediate `Completion::Loaded` without mounting the block
            // when it is already resident on device (or gone from host); follow up with a 1-block
            // `Pin` to verify and mount it on `owner`.
            (
                Some(runtime::Request::Load {
                    owner,
                    class,
                    at,
                    keys,
                }),
                Completion::Loaded,
            ) if pin.owners.contains_key(owner) => {
                follow_up_pin = Some((*owner, *class, *at, keys.clone()));
                true
            }
            (
                Some(runtime::Request::Load {
                    owner, class, at, ..
                }),
                other,
            ) if pin.owners.contains_key(owner) => {
                tracing::info!(
                    scheduler = self.index,
                    owner = owner.0,
                    class,
                    at,
                    ?other,
                    "predecessor cross-layout prefix host load failed; dropping prefix"
                );
                if let Some(state) = pin.owners.get_mut(owner) {
                    state.failed = true;
                    state.pending_ops = state.pending_ops.saturating_sub(1);
                }
                true
            }
            (Some(runtime::Request::Finish { copy, .. }), completion)
                if pin.load_copies.contains_key(&copy.0) =>
            {
                if let Some(owner) = pin.load_copies.remove(&copy.0)
                    && let Some(state) = pin.owners.get_mut(&owner)
                {
                    if !matches!(completion, Completion::Loaded | Completion::Duplicate) {
                        tracing::info!(
                            scheduler = self.index,
                            owner = owner.0,
                            copy = copy.0,
                            ?completion,
                            "predecessor cross-layout prefix host load finish failed; dropping \
                             prefix"
                        );
                        state.failed = true;
                    }
                    state.pending_ops = state.pending_ops.saturating_sub(1);
                }
                true
            }
            _ => false,
        };

        if !handled {
            return false;
        }
        if let Some(group) = carrier_group {
            self.pending_carriers.insert(group, true);
        }
        if let Some((owner, class, at, keys)) = follow_up_pin {
            self.pair.submit(runtime::Request::Pin {
                owner,
                class,
                at,
                keys,
            });
        }
        if self.prefix_pin.as_ref().is_some_and(PrefixPin::is_done)
            && let Some(pin) = self.prefix_pin.take()
        {
            self.finish_prefix_pin(pin);
        }
        true
    }

    /// Completes a predecessor `PrefixPin`, detaching any failed helper owners and replying with
    /// all verified [`PinnedSharedPrefix`] descriptors.
    fn finish_prefix_pin(&mut self, pin: PrefixPin) {
        let decls = self.serving.contexts().decls().to_vec();
        let mut ready = Vec::new();
        let mut ready_owners = Vec::new();
        for (_, state) in pin.owners {
            if state.failed {
                self.detaching.insert(state.owner, state.home);
                self.pair.submit(runtime::Request::Detach {
                    owner: state.owner,
                    after: Vec::new(),
                });
                continue;
            }
            ready_owners.push((state.owner, state.home));
            ready.push(PinnedSharedPrefix {
                pred_session: self.session,
                pred_owner: state.owner,
                pred_lend_root: state.pred_lend_root,
                pred_numerics: self.numerics,
                block_size: self.block_size,
                contexts: self.contexts.clone(),
                overwritten: self.overwritten.clone(),
                decls: decls.clone(),
                prompt_prefix: state.prompt_prefix,
                isolation_key: state.isolation_key,
                adapter: state.adapter,
                blocks: state.blocks,
                tables: state.tables,
            });
        }
        // If the orchestrator already timed out and dropped `reply`, detach every pinned helper
        // owner immediately so no predecessor `groups[home].held` slot or buffer-pool pin leaks.
        if pin.reply.send(ready).is_err() {
            for (owner, home) in ready_owners {
                self.detaching.insert(owner, home);
                self.pair.submit(runtime::Request::Detach {
                    owner,
                    after: Vec::new(),
                });
            }
        }
    }

    fn abort_prefix_pin(&mut self, pin: PrefixPin) {
        for (_, state) in pin.owners {
            self.detaching.insert(state.owner, state.home);
            self.pair.submit(runtime::Request::Detach {
                owner: state.owner,
                after: Vec::new(),
            });
        }
        let _ = pin.reply.send(Vec::new());
    }

    /// Handles a completion targeting an active `PrefixSeed` helper owner on the target scheduler.
    fn handle_prefix_seed_completion(
        &mut self,
        request: Option<&runtime::Request>,
        completion: &Completion,
    ) -> bool {
        let Some(seed) = self.prefix_seed.as_mut() else {
            return false;
        };
        let Some(req) = request else {
            return false;
        };

        let mut detach_owner: Option<(OwnerId, usize)> = None;
        let handled = match (req, completion) {
            (runtime::Request::Import { owner, tables, .. }, Completion::Imported { .. })
                if seed.owners.contains_key(owner) =>
            {
                if let Some(state) = seed.owners.get_mut(owner) {
                    let count: u64 = tables.iter().map(|(_, _, c)| u64::from(*c)).sum();
                    state.imported_blocks = count;
                    state.phase = SeedOwnerPhase::Imported;
                }
                true
            }
            (runtime::Request::Import { owner, .. }, other) if seed.owners.contains_key(owner) => {
                tracing::info!(
                    scheduler = self.index,
                    owner = owner.0,
                    ?other,
                    "cross-layout prefix seed import did not land; skipping prefix"
                );
                if let Some(state) = seed.owners.get_mut(owner) {
                    state.phase = SeedOwnerPhase::Done;
                    detach_owner = Some((state.owner, state.home));
                }
                true
            }
            (
                runtime::Request::Commit {
                    owner,
                    class,
                    at,
                    key,
                    ..
                },
                completion,
            ) if seed.owners.contains_key(owner) => {
                let committed = matches!(completion, Completion::Committed | Completion::Duplicate);
                if let Some(state) = seed.owners.get_mut(owner) {
                    if committed {
                        state.committed_blocks += 1;
                    } else {
                        tracing::info!(
                            scheduler = self.index,
                            owner = owner.0,
                            class,
                            at,
                            ?completion,
                            "cross-layout prefix seed commit did not commit block"
                        );
                    }
                    if let SeedOwnerPhase::Committing { remaining } = &mut state.phase {
                        *remaining = remaining.saturating_sub(1);
                        if *remaining == 0 {
                            state.phase = SeedOwnerPhase::Done;
                            detach_owner = Some((state.owner, state.home));
                        }
                    }
                }
                if committed {
                    self.clear_evict_retry_key(key);
                }
                true
            }
            _ => false,
        };

        if !handled {
            return false;
        }

        if let Some((owner, home)) = detach_owner {
            self.detaching.insert(owner, home);
            self.pair.submit(runtime::Request::Detach {
                owner,
                after: Vec::new(),
            });
        }

        // Phase 1 -> Phase 2 barrier: submit `Request::Commit { after: [] }` only once EVERY
        // sibling `seed_owner`'s `Request::Import` has finished, guaranteeing
        // `BufferPool::has_inflight_import_reuse` is false across overlapping multi-group
        // shared prefixes, and deduplicating identical `(home, class, key)` commits across owners.
        let ready_to_commit = self.prefix_seed.as_ref().is_some_and(|seed| {
            seed.owners
                .values()
                .all(|o| !matches!(o.phase, SeedOwnerPhase::Importing))
                && seed
                    .owners
                    .values()
                    .any(|o| matches!(o.phase, SeedOwnerPhase::Imported))
        });
        if ready_to_commit {
            let mut imported_owners: Vec<(OwnerId, usize, PinnedSharedPrefix)> = self
                .prefix_seed
                .as_ref()
                .map(|seed| {
                    seed.owners
                        .values()
                        .filter(|o| matches!(o.phase, SeedOwnerPhase::Imported))
                        .map(|o| (o.owner, o.home, o.prefix.clone()))
                        .collect()
                })
                .unwrap_or_default();
            imported_owners.sort_by_key(|(owner, _, _)| owner.0);

            let tokens = u16::try_from(self.block_size).unwrap_or(u16::MAX);
            let mut seen_commits: HashSet<(usize, u8, Key)> = HashSet::new();
            for (owner, home, prefix) in imported_owners {
                let TargetCommits {
                    commits: raw_commits,
                    snapshot_anchors,
                } = self.build_target_commits(home, &prefix);
                let commits: Vec<(u8, u32, Key)> = raw_commits
                    .into_iter()
                    .filter(|&(class, _, key)| seen_commits.insert((home, class, key)))
                    .collect();
                for (snap_key, app_key) in snapshot_anchors {
                    self.blocks.anchor_snapshot(snap_key, app_key);
                }
                if commits.is_empty() {
                    if let Some(seed) = self.prefix_seed.as_mut()
                        && let Some(state) = seed.owners.get_mut(&owner)
                    {
                        state.phase = SeedOwnerPhase::Done;
                    }
                    self.detaching.insert(owner, home);
                    self.pair.submit(runtime::Request::Detach {
                        owner,
                        after: Vec::new(),
                    });
                } else {
                    let count = commits.len();
                    for (class, at, key) in commits {
                        self.pair.submit_unstamped_commit(runtime::Request::Commit {
                            owner,
                            class,
                            at,
                            key,
                            tokens,
                            after: Vec::new(),
                        });
                    }
                    if let Some(seed) = self.prefix_seed.as_mut()
                        && let Some(state) = seed.owners.get_mut(&owner)
                    {
                        state.phase = SeedOwnerPhase::Committing { remaining: count };
                    }
                }
            }
        }

        let all_owners_done = self.prefix_seed.as_ref().is_some_and(|seed| {
            seed.awaiting_lists.is_none()
                && seed
                    .owners
                    .values()
                    .all(|o| matches!(o.phase, SeedOwnerPhase::Done))
        });
        if all_owners_done {
            let (seeded_prefixes, imported_blocks, committed_blocks) = self
                .prefix_seed
                .as_ref()
                .map(|seed| {
                    let prefixes = seed
                        .owners
                        .values()
                        .filter(|o| o.committed_blocks > 0)
                        .count();
                    let imported: u64 = seed.owners.values().map(|o| o.imported_blocks).sum();
                    let committed: u64 = seed.owners.values().map(|o| o.committed_blocks).sum();
                    (prefixes, imported, committed)
                })
                .unwrap_or((0, 0, 0));

            if committed_blocks > 0 {
                // Ask the buffer pool for its updated catalogue so every target group learns the
                // newly committed appended blocks and `KeyForm::Snapshot` checkpoints BEFORE
                // `ready_promotion` returns and promotion opens. Track only this seed's own
                // `List` completion so unrelated in-flight `List` replies cannot complete early.
                self.list_catalogue_for_seed();
                if let Some(seed) = self.prefix_seed.as_mut() {
                    seed.seeded_prefixes = seeded_prefixes;
                    seed.imported_blocks = imported_blocks;
                    seed.committed_blocks = committed_blocks;
                    seed.awaiting_lists = Some(1);
                }
            } else if let Some(seed) = self.prefix_seed.take() {
                let elapsed_ms = self
                    .clock
                    .now()
                    .saturating_duration_since(seed.began)
                    .as_millis() as u64;
                tracing::info!(
                    scheduler = self.index,
                    imported_blocks,
                    committed_blocks = 0,
                    elapsed_ms,
                    "cross-layout shared prefix seeding finished with zero committed blocks"
                );
                let _ = seed.reply.send(SeedSummary {
                    prefixes: 0,
                    imported_blocks,
                    committed_blocks: 0,
                    elapsed_ms,
                });
            }
        }
        true
    }

    fn abort_prefix_seed(&mut self, seed: PrefixSeed) {
        for (_, state) in seed.owners {
            if !matches!(state.phase, SeedOwnerPhase::Done) {
                self.detaching.insert(state.owner, state.home);
                self.pair.submit(runtime::Request::Detach {
                    owner: state.owner,
                    after: Vec::new(),
                });
            }
        }
        let _ = seed.reply.send(SeedSummary {
            prefixes: seed.seeded_prefixes,
            imported_blocks: seed.imported_blocks,
            committed_blocks: seed.committed_blocks,
            elapsed_ms: self
                .clock
                .now()
                .saturating_duration_since(seed.began)
                .as_millis() as u64,
        });
    }

    /// Builds target-rooted `(class, at, target_key)` commits and `(snapshot_key, appended_key)`
    /// branch anchors for every block held by `seed_owner` after `Completion::Imported`.
    ///
    /// Appended blocks are emitted in descending block-position order (`at + count - 1` down to
    /// `at`) so leaf blocks enter `BufferPool::cache`, `list_catalogue`, and `Blocks::unheld` at
    /// the oldest LRU end ahead of block 0, preserving prefix roots under future steady-state
    /// eviction (matching `Scheduler::forget`). Overwritten boundary snapshots are anchored to the
    /// first appended context's final prefix block so `Blocks::is_shared_prefix_snapshot` protects
    /// them behind private blocks.
    fn build_target_commits(&self, home: usize, prefix: &PinnedSharedPrefix) -> TargetCommits {
        let ver = self.serving.contexts().version();
        let decls = self.serving.contexts().decls();
        let root = self.key_root(home);
        let salt = super::serving::isolation_salt(&root, prefix.isolation_key, prefix.adapter);
        let Some(chained) = Chained::new(
            salt,
            prefix.prompt_prefix.clone(),
            Vec::new(),
            self.block_size,
            ver,
            decls,
        ) else {
            return TargetCommits::default();
        };

        let block_digests = chained.block_digests();
        let anchor_app_key = self
            .first_appended()
            .and_then(|ctx| block_digests.get(ctx))
            .and_then(|digests| {
                prefix
                    .blocks
                    .checked_sub(1)
                    .and_then(|idx| digests.get(idx))
            })
            .map(|digest| Key(digest.0));
        let mut commits = Vec::new();
        let mut snapshot_anchors = Vec::new();
        for &(class, at, count) in &prefix.tables {
            let Some(ctx) = self.contexts.iter().position(|&c| c == class) else {
                continue;
            };
            if self.overwritten.contains(&class) {
                if count == 1
                    && let Some(digest) = chained.snapshot_digest(ver, ctx, prefix.blocks)
                {
                    let snap_key = Key(digest.0);
                    commits.push((class, at, snap_key));
                    if let Some(app_key) = anchor_app_key {
                        snapshot_anchors.push((snap_key, app_key));
                    }
                }
            } else if let Some(digests) = block_digests.get(ctx) {
                for offset in (0..count).rev() {
                    let pos = at.saturating_add(offset);
                    if let Some(digest) = digests.get(pos as usize) {
                        commits.push((class, pos, Key(digest.0)));
                    }
                }
            }
        }
        TargetCommits {
            commits,
            snapshot_anchors,
        }
    }

    /// Extracts up to [`MAX_SEED_PREFIXES`] deduplicated hot shared prefixes from active running
    /// requests on this predecessor scheduler, ranked by `(holders >= 2, holders * blocks, blocks)`.
    ///
    /// Within each `(home, isolation_key, adapter)` partition, prompts are sorted lexicographically
    /// so every maximal multi-request prefix branch in the trie appears as an adjacent pair's LCP
    /// (`adj_aligned[i]`) over a contiguous slice `[lo..=hi]`. This generalizes cleanly to
    /// arbitrary multi-tenant, multi-document, and hierarchical prefix workloads while strictly
    /// keeping multi-request shared prefixes at their true common boundary (never expanding into a
    /// single request's cached private suffix, which would misplace hybrid `overwritten` boundary
    /// snapshots for all other lanes sharing the prefix).
    fn extract_candidate_prefixes(&self) -> Vec<CandidatePrefix> {
        let block_size = self.block_size;
        let max_after = self
            .serving
            .contexts()
            .decls()
            .iter()
            .map(|d| d.after)
            .max()
            .unwrap_or(0);

        type PrefixPartitionKey = (usize, Option<u64>, u32);
        let mut partitions: BTreeMap<PrefixPartitionKey, Vec<&super::entry::Entry>> =
            BTreeMap::new();
        for (id, entry) in &self.cache {
            if entry.warm_up || entry.ended || entry.media.is_some() || !entry.images.is_empty() {
                continue;
            }
            if entry.prompt.len() < block_size.saturating_add(max_after) {
                continue;
            }
            let Some(&home) = self.homes.get(id) else {
                continue;
            };
            partitions
                .entry((home, entry.input.cache.isolation_key, entry.input.adapter))
                .or_default()
                .push(entry);
        }

        let mut candidates = Vec::new();
        for ((home, isolation_key, adapter), mut entries) in partitions {
            entries.sort_by(|a, b| a.prompt.as_slice().cmp(b.prompt.as_slice()));

            if entries.len() >= 2 {
                // Adjacent block-aligned LCPs (accounting for `max_after` lookahead tokens so every
                // block in `0..blocks` — including `after > 0` contexts such as MTP — agrees across
                // the entire contiguous holder range `[lo..=hi]`).
                let adj_aligned: Vec<usize> = entries
                    .windows(2)
                    .map(|pair| {
                        let lcp = common_prefix_len(&pair[0].prompt, &pair[1].prompt);
                        lcp.saturating_sub(max_after) / block_size * block_size
                    })
                    .collect();

                let mut seen_nodes: HashSet<(usize, usize, usize)> = HashSet::new();
                for (i, &depth) in adj_aligned.iter().enumerate() {
                    if depth < block_size {
                        continue;
                    }
                    let mut lo = i;
                    while lo > 0 && adj_aligned[lo - 1] >= depth {
                        lo -= 1;
                    }
                    let mut hi = i + 1;
                    while hi + 1 < entries.len() && adj_aligned[hi] >= depth {
                        hi += 1;
                    }
                    if !seen_nodes.insert((lo, hi, depth)) {
                        continue;
                    }
                    let blocks = depth / block_size;
                    let slice_len = depth.saturating_add(max_after);
                    let rep = entries[lo].prompt.as_slice();
                    if rep.len() < slice_len {
                        continue;
                    }
                    let holders = (hi - lo + 1) as u64;
                    let score = holders.saturating_mul(blocks as u64);
                    candidates.push(CandidatePrefix {
                        home,
                        prompt_prefix: rep[..slice_len].to_vec(),
                        isolation_key,
                        adapter,
                        blocks,
                        holders,
                        score,
                    });
                }

                // Isolated requests sharing `< block_size` tokens with both sorted neighbors may
                // still contribute lower-priority single-holder warm candidates without ever
                // displacing or expanding multi-request shared prefixes.
                for (idx, entry) in entries.iter().enumerate() {
                    let shares_left = idx > 0 && adj_aligned[idx - 1] >= block_size;
                    let shares_right = idx < adj_aligned.len() && adj_aligned[idx] >= block_size;
                    if shares_left || shares_right {
                        continue;
                    }
                    let cached_tokens = entry.cached as usize;
                    let depth = if cached_tokens >= block_size {
                        cached_tokens / block_size * block_size
                    } else if entry.writes {
                        entry.prompt.len().saturating_sub(max_after) / block_size * block_size
                    } else {
                        0
                    };
                    let blocks = depth / block_size;
                    let slice_len = depth.saturating_add(max_after);
                    if blocks == 0 || entry.prompt.len() < slice_len {
                        continue;
                    }
                    candidates.push(CandidatePrefix {
                        home,
                        prompt_prefix: entry.prompt[..slice_len].to_vec(),
                        isolation_key,
                        adapter,
                        blocks,
                        holders: 1,
                        score: blocks as u64,
                    });
                }
            } else if let Some(entry) = entries.first() {
                let cached_tokens = entry.cached as usize;
                let depth = if cached_tokens >= block_size {
                    cached_tokens / block_size * block_size
                } else if entry.writes {
                    entry.prompt.len().saturating_sub(max_after) / block_size * block_size
                } else {
                    0
                };
                let blocks = depth / block_size;
                let slice_len = depth.saturating_add(max_after);
                if blocks > 0 && entry.prompt.len() >= slice_len {
                    candidates.push(CandidatePrefix {
                        home,
                        prompt_prefix: entry.prompt[..slice_len].to_vec(),
                        isolation_key,
                        adapter,
                        blocks,
                        holders: 1,
                        score: blocks as u64,
                    });
                }
            }
        }

        candidates.sort_by(|a, b| {
            (b.holders >= 2)
                .cmp(&(a.holders >= 2))
                .then_with(|| b.score.cmp(&a.score))
                .then_with(|| b.blocks.cmp(&a.blocks))
        });
        candidates.truncate(MAX_SEED_PREFIXES);
        candidates
    }

    /// Resolves the deepest usable block depth `k <= max_blocks` for `chained` whose required
    /// appended blocks and overwritten boundary snapshot(s) are all present in `shared_set`
    /// (device -> `Request::Pin`) or `tier_set` (host -> `Request::Load`).
    #[allow(clippy::type_complexity)]
    fn resolve_resident_prefix_ops(
        &self,
        chained: &Chained,
        decls: &[ContextDecl],
        ver: usize,
        max_blocks: usize,
        shared_set: &HashSet<hlse_core::key::Key>,
        tier_set: &HashSet<hlse_core::key::Key>,
    ) -> Option<(
        usize,
        Vec<(u8, u32, Vec<Key>)>,
        Vec<(u8, u32, Key)>,
        Vec<(u8, u32, u32)>,
    )> {
        let block_digests = chained.block_digests();
        let has_overwritten = !self.overwritten.is_empty();

        // Walk down from `max_blocks` to find the deepest boundary where every overwritten context
        // has a resident (device or host) snapshot. For attention-only models (`!has_overwritten`),
        // `k = max_blocks` directly.
        let mut depth = max_blocks;
        while depth > 0 {
            let mut snapshots_ok = true;
            if has_overwritten {
                for (ctx, &class) in self.contexts.iter().enumerate() {
                    if !self.overwritten.contains(&class) {
                        continue;
                    }
                    let Some(snap) = chained.snapshot_digest(ver, ctx, depth) else {
                        snapshots_ok = false;
                        break;
                    };
                    let in_device = shared_set.contains(&snap);
                    let in_host = tier_set.contains(&snap)
                        && (self.hosted.contains(&class) || self.switch_hosted.contains(&class));
                    if !in_device && !in_host {
                        snapshots_ok = false;
                        break;
                    }
                }
            }
            if !snapshots_ok {
                depth -= 1;
                continue;
            }

            // Check that every appended context's required blocks at `depth` are resident on
            // device or loadable from host tier.
            let mut pin_ops: Vec<(u8, u32, Vec<Key>)> = Vec::new();
            let mut load_ops: Vec<(u8, u32, Key)> = Vec::new();
            let mut tables: Vec<(u8, u32, u32)> = Vec::new();
            let mut all_ok = true;

            for (ctx, &class) in self.contexts.iter().enumerate() {
                let Some(decl) = decls.get(ctx) else {
                    all_ok = false;
                    break;
                };
                if self.overwritten.contains(&class) {
                    let Some(snap) = chained.snapshot_digest(ver, ctx, depth) else {
                        all_ok = false;
                        break;
                    };
                    let at = u32::try_from(depth).ok()?;
                    let key = Key(snap.0);
                    if shared_set.contains(&snap) {
                        pin_ops.push((class, at, vec![key]));
                    } else if tier_set.contains(&snap)
                        && (self.hosted.contains(&class) || self.switch_hosted.contains(&class))
                    {
                        load_ops.push((class, at, key));
                    } else {
                        all_ok = false;
                        break;
                    }
                    tables.push((class, at, 1));
                    continue;
                }

                let Some(digests) = block_digests.get(ctx) else {
                    all_ok = false;
                    break;
                };
                let (start, end) =
                    appended_block_range(decl, digests.len(), depth, self.block_size);
                if end <= start {
                    all_ok = false;
                    break;
                }
                let host_allowed =
                    self.hosted.contains(&class) || self.switch_hosted.contains(&class);
                let mut cur_pin_start: Option<u32> = None;
                let mut cur_pin_keys: Vec<Key> = Vec::new();
                for (pos, digest) in digests.iter().enumerate().take(end).skip(start) {
                    let at = u32::try_from(pos).ok()?;
                    if shared_set.contains(digest) {
                        if cur_pin_start.is_none() {
                            cur_pin_start = Some(at);
                        }
                        cur_pin_keys.push(Key(digest.0));
                    } else if host_allowed && tier_set.contains(digest) {
                        if let Some(pin_start) = cur_pin_start.take() {
                            pin_ops.push((class, pin_start, std::mem::take(&mut cur_pin_keys)));
                        }
                        load_ops.push((class, at, Key(digest.0)));
                    } else {
                        all_ok = false;
                        break;
                    }
                }
                if !all_ok {
                    break;
                }
                if let Some(pin_start) = cur_pin_start {
                    pin_ops.push((class, pin_start, cur_pin_keys));
                }
                let start_u32 = u32::try_from(start).ok()?;
                let count_u32 = u32::try_from(end - start).ok()?;
                tables.push((class, start_u32, count_u32));
            }

            if all_ok && !tables.is_empty() {
                return Some((depth, pin_ops, load_ops, tables));
            }
            depth -= 1;
        }
        None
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

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::num::NonZeroU32;
    use std::sync::Arc;

    use arc_swap::ArcSwap;
    use crossbeam_channel::unbounded;
    use hlse_core::contexts::{Chained, KeyForm};
    use proto::config::{DeviceKind, SchedulerConfig, WorkerGroupConfig};
    use proto::request::{GenerationLimits, GenerationRequest, Request, RequestId};
    use storage::runtime::{
        Class, Completion, Context, Group, GroupId, Medium, Open, Opened, OwnerId, Region,
        Registers, Request as PoolRequest, RequestId as PoolRequestId, Segments, TransportCode,
        VERSIONS,
    };
    use storage::{Key, QueuePair};

    use super::*;
    use crate::batch::cache::ContextPolicy;
    use crate::batch::capacity::CapturedShapes;
    use crate::batch::{Generations, Numerics, ScheduleOutput, Shape, StepMode};
    use crate::scheduler::serving::isolation_salt;
    use crate::scheduler::tests::{built_in, capacity, tuned};
    use crate::scheduler::{Executor, Message, Scheduler};

    struct DummyExecutor {
        stamped: Arc<Mutex<Vec<PoolRequest>>>,
    }

    impl DummyExecutor {
        fn new() -> (Self, Arc<Mutex<Vec<PoolRequest>>>) {
            let stamped = Arc::new(Mutex::new(Vec::new()));
            (
                Self {
                    stamped: Arc::clone(&stamped),
                },
                stamped,
            )
        }
    }

    impl Executor for DummyExecutor {
        fn submit(&self, _batch: ScheduleOutput) {}

        fn map(
            &self,
            _group: GroupId,
            _slot: u32,
            _id: PoolRequestId,
            _request: Option<PoolRequest>,
            _completion: Completion,
        ) {
        }

        fn stamp(&self, _group: GroupId, requests: Vec<PoolRequest>) {
            lock(&self.stamped).extend(requests);
        }
    }

    fn take_stamped(stamped: &Mutex<Vec<PoolRequest>>) -> Vec<PoolRequest> {
        std::mem::take(&mut *lock(stamped))
    }

    fn cached_builtins() -> registry::Module {
        static BUILTINS: OnceLock<registry::Module> = OnceLock::new();
        BUILTINS.get_or_init(|| built_in().0).clone()
    }

    fn hybrid_scheduler(
        epoch: u64,
        session: u32,
        seed_byte: u8,
        numerics_byte: u8,
        page_scale: u64,
        host_tier: bool,
        prefix_caching: bool,
    ) -> (Scheduler, QueuePair, Arc<Mutex<Vec<PoolRequest>>>) {
        let mut pool_pair = QueuePair::create(1 << 20, 1).expect("QueuePair::create");
        let sched_pair =
            QueuePair::open(pool_pair.duplicate().expect("QueuePair::duplicate"), true)
                .expect("QueuePair::open");
        let mut scratch = Vec::new();
        while pool_pair.next_request(&mut scratch).expect("drain init") {}

        let block_size = 4u32;
        let host_region = host_tier.then_some((1u8, 1u32));
        let classes = vec![
            // Class 0: full-attention appended KV (`after = 0`)
            Class {
                units: 1,
                host: host_region,
                tensors: [1; 32],
                encoding: [seed_byte; 32],
                context: Some(Context::Appended {
                    positions: block_size,
                }),
                pages: vec![(64 * page_scale, 64)],
            },
            // Class 1: overwritten recurrent GDN state
            Class {
                units: 2,
                host: host_region,
                tensors: [2; 32],
                encoding: [seed_byte.wrapping_add(1); 32],
                context: Some(Context::Overwritten),
                pages: vec![(128 * page_scale, 64)],
            },
            // Class 2: appended MTP drafter (`after = 1`)
            Class {
                units: 1,
                host: host_region,
                tensors: [3; 32],
                encoding: [seed_byte.wrapping_add(2); 32],
                context: Some(Context::Appended {
                    positions: block_size,
                }),
                pages: vec![(64 * page_scale, 64)],
            },
            // Class 3: trajectory class (no context)
            Class {
                units: 0,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: None,
                pages: Vec::new(),
            },
        ];
        let mut regions = vec![Region {
            name: format!("kv-e{epoch}"),
            tier: Medium::Device,
            space: format!("kv-e{epoch}"),
            unit_bytes: 64,
            part_bytes: 64,
            reserved: 0,
            units: 1024,
            limit: 1024,
            segments: Vec::new(),
            memory: String::new(),
        }];
        let mut opened_regions = vec![(0u8, 1024u32)];
        let mut limits = vec![1024u32];
        if host_tier {
            regions.push(Region {
                name: format!("host-e{epoch}"),
                tier: Medium::Host,
                space: format!("host-e{epoch}"),
                unit_bytes: 64,
                part_bytes: 64,
                reserved: 0,
                units: 1024,
                limit: 1024,
                segments: Vec::new(),
                memory: String::new(),
            });
            opened_regions.push((1u8, 1024u32));
            limits.push(1024u32);
        }
        let open = Open {
            oldest: VERSIONS.oldest(),
            newest: Some(VERSIONS.newest()),
            epoch,
            trial: false,
            regions,
            classes,
            trajectory: 3,
            groups: vec![Group {
                id: GroupId(0),
                memory: format!("mem-e{epoch}"),
                slots: 16,
                regions: vec![vec![0], vec![0], vec![0], Vec::new()],
                receives: Vec::new(),
                parts: Vec::new(),
            }],
            schedulers: vec![vec![GroupId(0)]],
        };
        let opened = Opened {
            regions: opened_regions,
            segments: vec![Segments::default(); open.regions.len()],
            limits,
            registers: vec![Registers { completed: vec![0] }],
            session,
            version: Some(VERSIONS.newest()),
            transports: vec![TransportCode(0)],
        };

        let mut cap = capacity();
        cap.kv_cache = Some(Default::default());
        cap.functions.insert("prefill".to_owned(), 16);
        cap.functions.insert("decode".to_owned(), 16);
        cap.buckets = CapturedShapes::from(vec![
            Shape::decode(16, true),
            Shape::prefill(16, 64, StepMode::PREFILL_OUTPUT),
        ]);
        cap.cache_groups = vec![
            (ContextPolicy::append(), 0),
            (ContextPolicy::overwrite(), 0),
            (ContextPolicy::append().after(1), 0),
        ];
        cap.seeds = vec![
            Key([seed_byte; 32]),
            Key([seed_byte; 32]),
            Key([seed_byte; 32]),
        ];

        let group_cfg = WorkerGroupConfig::data_parallel(
            &["localhost".to_owned()],
            DeviceKind::Cpu,
            1,
            1,
            2,
            BTreeMap::new(),
        )
        .remove(0);

        let tuning_arc = tuned();
        let mut tuning = (**tuning_arc.load()).clone();
        tuning.prefix_caching = prefix_caching;
        let tuning_arc = Arc::new(ArcSwap::from_pointee(tuning));

        let builtins = cached_builtins();
        let (executor, stamped) = DummyExecutor::new();
        let (out_tx, _out_rx) = unbounded();
        let sched = Scheduler::new(
            SchedulerConfig {
                max_running_requests: 16,
                ..Default::default()
            },
            GenerationLimits::default(),
            &open,
            &opened,
            0,
            sched_pair,
            vec![(group_cfg, cap)],
            (builtins, None, Numerics(Key([numerics_byte; 32]))),
            Box::new(executor),
            out_tx,
            Arc::new(Generations::new(1, 1)),
            tuning_arc,
        )
        .expect("construct hybrid test scheduler");
        (sched, pool_pair, stamped)
    }

    fn drain_requests(pool: &mut QueuePair) -> Vec<(PoolRequestId, PoolRequest)> {
        let mut out = Vec::new();
        let mut record = Vec::new();
        while pool.next_request(&mut record).expect("next_request") {
            out.push(PoolRequest::decode(&record).expect("decode PoolRequest"));
        }
        out
    }

    fn push_completion(pool: &mut QueuePair, id: PoolRequestId, completion: Completion) {
        let mut record = Vec::new();
        completion.encode(id, &mut record);
        assert!(pool.complete(&record).expect("complete"));
    }

    fn finish_initial_list(
        sched: &mut Scheduler,
        pool: &mut QueuePair,
        keys: Vec<(Key, u8, u16, u8, u64, u64)>,
    ) {
        sched.step();
        let reqs = drain_requests(pool);
        if let Some(list_id) = reqs
            .iter()
            .find_map(|(id, req)| matches!(req, PoolRequest::List).then_some(*id))
        {
            push_completion(pool, list_id, Completion::Listing { keys });
            sched.step();
            let _ = drain_requests(pool);
        } else if !keys.is_empty() {
            sched.apply(Message::Relist);
            let reqs = drain_requests(pool);
            let list_id = reqs
                .iter()
                .find_map(|(id, req)| matches!(req, PoolRequest::List).then_some(*id))
                .expect("Relist submits Request::List");
            push_completion(pool, list_id, Completion::Listing { keys });
            sched.step();
            let _ = drain_requests(pool);
        }
    }

    /// End-to-end pure-CPU behavioral test of Class B2-A across a hybrid model (appended KV,
    /// overwritten GDN checkpoint, and `after = 1` MTP):
    /// 1. Predecessor holds 2 active requests sharing a 3-block (12-token) prefix + 1 `after`
    ///    token, with appended blocks resident on device and the boundary overwritten snapshot in
    ///    the host tier;
    /// 2. `Message::PinSharedPrefixes` deduplicates both requests into 1 helper owner, pins the
    ///    appended blocks on device, loads the overwritten snapshot from host tier (via `Copy` +
    ///    `Finish`), and returns the verified `PinnedSharedPrefix`;
    /// 3. Target (`TP2`, distinct `key_root` & `lend_root`, identical `Numerics`) receives
    ///    `Message::SeedSharedPrefixes`, submits `Import` from the predecessor helper owner,
    ///    computes target-rooted digests under target's own `key_root`, submits
    ///    `Request::Commit { after: [] }` for every appended block + overwritten `KeyForm::Snapshot`,
    ///    detaches its helper owner, and refreshes its catalogue so `target.serving.contexts()`
    ///    knows ALL seeded blocks + `KeyForm::Snapshot` BEFORE replying;
    /// 4. `Message::UnpinSharedPrefixes` detaches the predecessor helper owner cleanly.
    #[test]
    fn cross_layout_prefix_seed_pins_imports_commits_and_learns_catalogue_including_overwritten_snapshot()
     {
        // Predecessor models TP4 (`page_scale = 1`); target models TP2 (`page_scale = 2`), where
        // per-rank `ContextDecl::bytes_per_position` doubles across layouts.
        let (mut pred, mut pred_pool, pred_stamped) =
            hybrid_scheduler(1, 10, 0x11, 0xAA, 1, true, true);
        let (mut target, mut target_pool, target_stamped) =
            hybrid_scheduler(2, 20, 0x22, 0xAA, 2, false, true);
        assert_ne!(
            pred.serving.contexts().decls(),
            target.serving.contexts().decls(),
            "cross-TP target must have distinct per-rank bytes_per_position"
        );
        assert!(decls_keying_compatible(
            pred.serving.contexts().decls(),
            target.serving.contexts().decls()
        ));

        // Shared 13-token prefix (`3 * 4 + 1 = 13`, covering `blocks = 3` for both `after = 0` KV
        // and `after = 1` MTP) plus distinct per-request suffixes.
        let shared: Vec<u32> = (100..113).collect();
        let mut prompt1 = shared.clone();
        prompt1.extend([201, 202, 203, 204]);
        let mut prompt2 = shared.clone();
        prompt2.extend([301, 302, 303, 304]);

        // Pre-populate predecessor's catalogue: appended classes 0 & 2 on device (held=1, host=0),
        // overwritten class 1 boundary snapshot at k=3 in host tier (held=0, host=1).
        let pred_root = pred.key_root(0);
        let pred_salt = isolation_salt(&pred_root, Some(42), 0);
        let pred_ver = pred.serving.contexts().version();
        let pred_decls = pred.serving.contexts().decls().to_vec();
        let pred_chain = Chained::new(
            pred_salt,
            shared.clone(),
            Vec::new(),
            4,
            pred_ver,
            &pred_decls,
        )
        .expect("pred Chained");

        let mut pred_catalogue = Vec::new();
        for &d in &pred_chain.block_digests()[0] {
            pred_catalogue.push((Key(d.0), 0u8, 4u16, 0u8, 1u64, 0u64));
        }
        for &d in &pred_chain.block_digests()[2] {
            pred_catalogue.push((Key(d.0), 2u8, 4u16, 0u8, 1u64, 0u64));
        }
        let pred_snap = pred_chain
            .snapshot_digest(pred_ver, 1, 3)
            .expect("pred snapshot k=3");
        // Put the overwritten snapshot in host tier (`held = 0, hosts = 1`).
        pred_catalogue.push((Key(pred_snap.0), 1u8, 4u16, 0u8, 0u64, 1u64));
        finish_initial_list(&mut pred, &mut pred_pool, pred_catalogue);
        // Ensure `pred`'s serving contexts holds the snapshot in `tier` under `KeyForm::Snapshot`
        // regardless of current `tier.rs` Snapshot classification.
        pred.take(hlse_core::serving::Catalogue::learned(
            0,
            Vec::new(),
            vec![(pred_snap, 1, KeyForm::Snapshot)],
        ));
        pred.perform();

        // Target opens with an empty prefix catalogue (`learned = 0`), just like Stage 3/4.
        finish_initial_list(&mut target, &mut target_pool, Vec::new());
        assert_eq!(target.serving.contexts().shared_blocks(0).len(), 0);

        // Insert 2 active running requests on predecessor sharing `shared` under isolation 42.
        for (req_id, prompt) in [(1u64, prompt1), (2u64, prompt2)] {
            let mut gen_req = GenerationRequest {
                request_id: RequestId(req_id),
                trace: 0,
                prompt_token_ids: prompt,
                multimodal_inputs: Default::default(),
                sampling: Default::default(),
                max_und_tokens: 16,
                priority: 0,
                cache: Default::default(),
                generated_token_ids: Vec::new(),
                adapter: 0,
                transfer: false,
                lend: None,
                extras: Default::default(),
            };
            gen_req.cache.isolation_key = Some(42);
            pred.apply(Message::AddRequest(
                Request::Generation(Box::new(gen_req)),
                NonZeroU32::new(8).expect("non-zero"),
                Vec::new(),
            ));
            pred.homes.insert(RequestId(req_id), 0);
            if let Some(entry) = pred.cache.get_mut(&RequestId(req_id)) {
                entry.cached = 12;
            }
        }
        assert_eq!(pred.cache.len(), 2, "both predecessor requests accepted");
        // Treat both requests as already admitted & running so `pred.step()` drives only
        // `PinSharedPrefixes` without re-admitting them from `waiting`.
        pred.waiting.clear();
        let _ = drain_requests(&mut pred_pool);

        // 1. Predecessor pins/loads deduplicated shared prefix. Because `Request::Load` reserves a
        //    full ring in `Pair::response_bytes`, `Attach` + `Pin` post first and `Load` posts on
        //    the next `step()` once those completions arrive.
        let (pin_tx, pin_rx) = crossbeam_channel::bounded(1);
        pred.apply(Message::PinSharedPrefixes(pin_tx));
        pred.step();
        let mut helper_owner = None;
        let mut load_copy_id = None;
        for _round in 0..4 {
            let reqs = drain_requests(&mut pred_pool);
            if reqs.is_empty() {
                break;
            }
            for (id, req) in reqs {
                match req {
                    PoolRequest::Attach { owner, .. } => {
                        helper_owner = Some(owner);
                        push_completion(&mut pred_pool, id, Completion::Attached { slot: 5 });
                    }
                    PoolRequest::Pin { keys, .. } => {
                        let blocks = vec![vec![]; keys.len()];
                        push_completion(&mut pred_pool, id, Completion::Pinned { blocks, host: 0 });
                    }
                    PoolRequest::Load { class, at, .. } => {
                        assert_eq!(class, 1);
                        assert_eq!(at, 3);
                        load_copy_id = Some(id);
                        push_completion(
                            &mut pred_pool,
                            id,
                            Completion::Copy {
                                group: GroupId(0),
                                keys: vec![Key(pred_snap.0)],
                                from: Vec::new(),
                                to: Vec::new(),
                                encodings: None,
                                parts: Vec::new(),
                            },
                        );
                    }
                    other => panic!("unexpected predecessor request: {other:?}"),
                }
            }
            pred.step();
            if load_copy_id.is_some() {
                break;
            }
        }
        let helper_owner = helper_owner.expect("predecessor attached helper owner");
        let load_copy_id = load_copy_id.expect("predecessor issued host Load for snapshot");
        assert!(pin_rx.try_recv().is_err());

        // Complete the worker's `Request::Finish { copy }` for the snapshot host Load.
        pred.apply(Message::Submit(vec![PoolRequest::Finish {
            copy: load_copy_id,
            ok: true,
            after: Vec::new(),
        }]));
        pred.step();
        let finish_reqs = drain_requests(&mut pred_pool);
        assert_eq!(finish_reqs.len(), 1);
        assert!(matches!(finish_reqs[0].1, PoolRequest::Finish { .. }));
        push_completion(&mut pred_pool, finish_reqs[0].0, Completion::Loaded);
        pred.step();

        let pinned = pin_rx
            .try_recv()
            .expect("predecessor replied with pinned prefix");
        assert_eq!(
            pinned.len(),
            1,
            "two requests sharing prefix must deduplicate to 1"
        );
        assert_eq!(pinned[0].pred_owner, helper_owner);
        assert_eq!(pinned[0].blocks, 3);
        assert_eq!(pinned[0].prompt_prefix, shared);
        assert_eq!(pinned[0].tables, vec![(0, 0, 3), (1, 3, 1), (2, 0, 3)]);

        // 2. Target seeds from `pinned`.
        let (seed_tx, seed_rx) = crossbeam_channel::bounded(1);
        target.apply(Message::SeedSharedPrefixes(pinned.clone(), seed_tx));
        target.step();
        let reqs = drain_requests(&mut target_pool);
        let mut seed_owner = None;
        for (id, req) in reqs {
            match req {
                PoolRequest::Attach { owner, .. } => {
                    seed_owner = Some(owner);
                    push_completion(&mut target_pool, id, Completion::Attached { slot: 1 });
                }
                PoolRequest::Import {
                    owner,
                    tables,
                    lender,
                    ..
                } => {
                    assert_eq!(Some(owner), seed_owner);
                    assert_eq!(lender.session, 10);
                    assert_eq!(lender.owner, helper_owner);
                    assert_eq!(tables, vec![(0, 0, 3), (1, 3, 1), (2, 0, 3)]);
                    push_completion(
                        &mut target_pool,
                        id,
                        Completion::Imported { pages: Vec::new() },
                    );
                }
                other => panic!("unexpected target import request: {other:?}"),
            }
        }
        let seed_owner = seed_owner.expect("target attached seed_owner");
        target.step();

        // Target must now submit 7 `Request::Commit { after: [] }` under target's OWN `key_root`
        // (3 class-0 + 1 class-1 snapshot + 3 class-2 MTP).
        let target_root = target.key_root(0);
        assert_ne!(target_root, pred_root);
        let target_salt = isolation_salt(&target_root, Some(42), 0);
        let target_ver = target.serving.contexts().version();
        let target_decls = target.serving.contexts().decls().to_vec();
        let target_chain = Chained::new(
            target_salt,
            shared,
            Vec::new(),
            4,
            target_ver,
            &target_decls,
        )
        .expect("target Chained");
        let target_snap = target_chain
            .snapshot_digest(target_ver, 1, 3)
            .expect("target snapshot k=3");

        let commit_reqs = drain_requests(&mut target_pool);
        assert_eq!(commit_reqs.len(), 7);
        let mut committed_keys = BTreeSet::new();
        let mut class0_order = Vec::new();
        let mut class2_order = Vec::new();
        let mut target_catalogue = Vec::new();
        for (id, req) in commit_reqs {
            match req {
                PoolRequest::Commit {
                    owner,
                    class,
                    at,
                    key,
                    tokens,
                    after,
                } => {
                    assert_eq!(owner, seed_owner);
                    assert_eq!(tokens, 4);
                    assert!(after.is_empty(), "imported commit must carry empty `after`");
                    if class == 0 {
                        class0_order.push(at);
                    } else if class == 2 {
                        class2_order.push(at);
                    }
                    committed_keys.insert((class, at, key));
                    target_catalogue.push((key, class, tokens, 0u8, 1u64, 0u64));
                    push_completion(&mut target_pool, id, Completion::Committed);
                }
                other => panic!("expected Commit, got {other:?}"),
            }
        }
        assert_eq!(
            class0_order,
            vec![2, 1, 0],
            "seeded appended KV blocks must commit leaf-first so block 0 lands at the newest LRU end"
        );
        assert_eq!(
            class2_order,
            vec![2, 1, 0],
            "seeded appended MTP blocks must commit leaf-first so block 0 lands at the newest LRU end"
        );
        for i in 0..3 {
            assert!(committed_keys.contains(&(
                0,
                i as u32,
                Key(target_chain.block_digests()[0][i].0)
            )));
            assert!(committed_keys.contains(&(
                2,
                i as u32,
                Key(target_chain.block_digests()[2][i].0)
            )));
        }
        assert!(committed_keys.contains(&(1, 3, Key(target_snap.0))));
        target.step();

        // Target must now stamp `Detach` of `seed_owner` via executor and issue `Request::List`
        // before replying.
        assert!(
            seed_rx.try_recv().is_err(),
            "must wait for catalogue refresh before replying"
        );
        let stamped_detach = take_stamped(&target_stamped);
        assert_eq!(stamped_detach.len(), 1);
        assert!(matches!(
            stamped_detach[0],
            PoolRequest::Detach { owner, .. } if owner == seed_owner
        ));
        target.apply(Message::Submit(stamped_detach));
        target.step();

        let mut saw_detach = false;
        let mut saw_list = false;
        for _round in 0..4 {
            let finish_reqs = drain_requests(&mut target_pool);
            if finish_reqs.is_empty() {
                break;
            }
            for (id, req) in finish_reqs {
                match req {
                    PoolRequest::Detach { owner, .. } => {
                        assert_eq!(owner, seed_owner);
                        saw_detach = true;
                        push_completion(&mut target_pool, id, Completion::Done);
                    }
                    PoolRequest::List => {
                        saw_list = true;
                        push_completion(
                            &mut target_pool,
                            id,
                            Completion::Listing {
                                keys: target_catalogue.clone(),
                            },
                        );
                    }
                    other => panic!("expected Detach/List, got {other:?}"),
                }
            }
            target.step();
            if saw_detach && saw_list {
                break;
            }
        }
        assert!(saw_detach && saw_list);

        let summary = seed_rx.try_recv().expect("target replied with SeedSummary");
        assert_eq!(summary.prefixes, 1);
        assert_eq!(summary.imported_blocks, 7);
        assert_eq!(summary.committed_blocks, 7);

        // Verify target's serving machine learned ALL 7 blocks including `KeyForm::Snapshot`!
        let learned: HashMap<hlse_core::key::Key, KeyForm> = target
            .serving
            .contexts()
            .shared_blocks(0)
            .map(|(k, s)| (k, s.form))
            .collect();
        assert_eq!(learned.len(), 7);
        assert_eq!(learned.get(&target_snap), Some(&KeyForm::Snapshot));
        for i in 0..3 {
            assert_eq!(
                learned.get(&target_chain.block_digests()[0][i]),
                Some(&KeyForm::Prefix)
            );
            assert_eq!(
                learned.get(&target_chain.block_digests()[2][i]),
                Some(&KeyForm::Prefix)
            );
        }

        // Verify the seeded overwritten snapshot is anchored to the final appended prefix block
        // (`index = 2`) and that LRU eviction order gives up leaf block `2` ahead of root block `0`.
        let snap_id = target
            .blocks
            .id_of(&Key(target_snap.0))
            .expect("target tracks seeded snapshot identity");
        let last_app_key = Key(target_chain.block_digests()[0][2].0);
        assert!(
            target
                .blocks
                .is_shared_prefix_snapshot(snap_id, |k| usize::from(*k == last_app_key) * 2),
            "seeded overwritten snapshot must be anchored to final appended prefix block"
        );
        let root_id = target
            .blocks
            .id_of(&Key(target_chain.block_digests()[0][0].0))
            .expect("target tracks root block 0");
        let leaf_id = target
            .blocks
            .id_of(&last_app_key)
            .expect("target tracks leaf block 2");
        let oldest_class0: Vec<usize> = target
            .blocks
            .oldest_unheld(0, 3, |_| 0)
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        assert_eq!(
            oldest_class0.first().copied(),
            Some(leaf_id),
            "leaf block 2 must sit at the oldest LRU end ahead of root block 0"
        );
        assert_eq!(
            oldest_class0.last().copied(),
            Some(root_id),
            "root block 0 must sit at the newest LRU end behind leaf block 2"
        );

        // 3. Unpin stamps and detaches predecessor helper owner cleanly.
        pred.apply(Message::UnpinSharedPrefixes(vec![helper_owner]));
        let pred_detach = take_stamped(&pred_stamped);
        assert_eq!(pred_detach.len(), 1);
        assert!(matches!(
            pred_detach[0],
            PoolRequest::Detach { owner, .. } if owner == helper_owner
        ));
        pred.apply(Message::Submit(pred_detach));
        pred.step();
        let unpin_reqs = drain_requests(&mut pred_pool);
        assert_eq!(unpin_reqs.len(), 1);
        assert!(matches!(
            unpin_reqs[0].1,
            PoolRequest::Detach { owner, .. } if owner == helper_owner
        ));
    }

    /// When a cross-layout `Request::Import` fails/refuses (e.g. arena shortage or incompatible
    /// copy manifest), `SeedSharedPrefixes` must still detach its temporary `seed_owner` cleanly
    /// and reply `committed_blocks == 0` without leaking group slots.
    #[test]
    fn failed_seed_import_detaches_seed_owner_and_reports_zero_committed() {
        let (mut target, mut target_pool, target_stamped) =
            hybrid_scheduler(2, 20, 0x22, 0xAA, 2, false, true);
        finish_initial_list(&mut target, &mut target_pool, Vec::new());
        let held_before = target.groups[0].held;

        let pinned = PinnedSharedPrefix {
            pred_session: 10,
            pred_owner: OwnerId(99),
            pred_lend_root: [0xFF; 32],
            pred_numerics: Numerics(Key([0xAA; 32])),
            block_size: 4,
            contexts: vec![0, 1, 2],
            overwritten: vec![1],
            decls: target.serving.contexts().decls().to_vec(),
            prompt_prefix: (0..13).collect(),
            isolation_key: None,
            adapter: 0,
            blocks: 3,
            tables: vec![(0, 0, 3), (1, 3, 1), (2, 0, 3)],
        };

        let (tx, rx) = crossbeam_channel::bounded(1);
        target.apply(Message::SeedSharedPrefixes(vec![pinned], tx));
        target.step();
        let reqs = drain_requests(&mut target_pool);
        let mut seed_owner = None;
        for (id, req) in reqs {
            match req {
                PoolRequest::Attach { owner, .. } => {
                    seed_owner = Some(owner);
                    push_completion(&mut target_pool, id, Completion::Attached { slot: 1 });
                }
                PoolRequest::Import { .. } => {
                    push_completion(&mut target_pool, id, Completion::Failed);
                }
                other => panic!("unexpected request: {other:?}"),
            }
        }
        let seed_owner = seed_owner.expect("seed_owner attached");
        target.step();

        let summary = rx.try_recv().expect("replied after failed import");
        assert_eq!(summary.prefixes, 0);
        assert_eq!(summary.committed_blocks, 0);

        let stamped_detach = take_stamped(&target_stamped);
        assert_eq!(stamped_detach.len(), 1);
        assert!(matches!(
            stamped_detach[0],
            PoolRequest::Detach { owner, .. } if owner == seed_owner
        ));
        target.apply(Message::Submit(stamped_detach));
        target.step();
        let detach_reqs = drain_requests(&mut target_pool);
        assert_eq!(detach_reqs.len(), 1);
        assert!(matches!(
            detach_reqs[0].1,
            PoolRequest::Detach { owner, .. } if owner == seed_owner
        ));
        push_completion(&mut target_pool, detach_reqs[0].0, Completion::Done);
        target.step();
        assert_eq!(target.groups[0].held, held_before);
    }

    /// Same-layout (`pred_lend_root == target_lend_root`), mismatched `Numerics`, and
    /// `prefix_caching == false` must all be cleanly skipped with zero pool requests submitted.
    #[test]
    fn seed_skips_same_layout_mismatched_numerics_and_disabled_prefix_caching() {
        let (mut same_target, mut same_pool, _) =
            hybrid_scheduler(2, 20, 0x11, 0xAA, 1, false, true);
        finish_initial_list(&mut same_target, &mut same_pool, Vec::new());

        let (mut diff_num_target, mut diff_num_pool, _) =
            hybrid_scheduler(2, 21, 0x22, 0xBB, 2, false, true);
        finish_initial_list(&mut diff_num_target, &mut diff_num_pool, Vec::new());

        let (mut no_cache_target, mut no_cache_pool, _) =
            hybrid_scheduler(2, 22, 0x22, 0xAA, 2, false, false);
        finish_initial_list(&mut no_cache_target, &mut no_cache_pool, Vec::new());

        let (mut diff_after_target, mut diff_after_pool, _) =
            hybrid_scheduler(2, 23, 0x22, 0xAA, 2, false, true);
        finish_initial_list(&mut diff_after_target, &mut diff_after_pool, Vec::new());

        let pinned = PinnedSharedPrefix {
            pred_session: 10,
            pred_owner: OwnerId(99),
            pred_lend_root: same_target.lend_root(0),
            pred_numerics: Numerics(Key([0xAA; 32])),
            block_size: 4,
            contexts: vec![0, 1, 2],
            overwritten: vec![1],
            decls: same_target.serving.contexts().decls().to_vec(),
            prompt_prefix: (0..13).collect(),
            isolation_key: None,
            adapter: 0,
            blocks: 3,
            tables: vec![(0, 0, 3), (1, 3, 1), (2, 0, 3)],
        };

        let mut incompatible_after = pinned.clone();
        incompatible_after.decls[2].after = 0;

        for (label, sched, pool, item) in [
            ("same_layout", &mut same_target, &mut same_pool, &pinned),
            (
                "diff_numerics",
                &mut diff_num_target,
                &mut diff_num_pool,
                &pinned,
            ),
            (
                "no_prefix_caching",
                &mut no_cache_target,
                &mut no_cache_pool,
                &pinned,
            ),
            (
                "incompatible_after",
                &mut diff_after_target,
                &mut diff_after_pool,
                &incompatible_after,
            ),
        ] {
            let (tx, rx) = crossbeam_channel::bounded(1);
            sched.apply(Message::SeedSharedPrefixes(vec![item.clone()], tx));
            let summary = rx.try_recv().expect(label);
            assert_eq!(summary.committed_blocks, 0, "{label} must not seed");
            assert!(
                drain_requests(pool).is_empty(),
                "{label} must submit zero pool requests"
            );
        }
    }

    fn insert_active_request(
        sched: &mut Scheduler,
        req_id: u64,
        prompt: Vec<u32>,
        isolation_key: Option<u64>,
        cached: u32,
    ) {
        let mut gen_req = GenerationRequest {
            request_id: RequestId(req_id),
            trace: 0,
            prompt_token_ids: prompt,
            multimodal_inputs: Default::default(),
            sampling: Default::default(),
            max_und_tokens: 16,
            priority: 0,
            cache: Default::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: None,
            extras: Default::default(),
        };
        gen_req.cache.isolation_key = isolation_key;
        sched.apply(Message::AddRequest(
            Request::Generation(Box::new(gen_req)),
            NonZeroU32::new(8).expect("non-zero"),
            Vec::new(),
        ));
        sched.homes.insert(RequestId(req_id), 0);
        if let Some(entry) = sched.cache.get_mut(&RequestId(req_id)) {
            entry.cached = cached;
        }
    }

    /// Regression test for the two root causes found in `fig2-5d754859e5`:
    /// 1. Cross-TP (`TP4 -> TP2`) doubles per-rank `ContextDecl::bytes_per_position`, which must
    ///    be accepted by `decls_keying_compatible`;
    /// 2. When one lane's repeat request has `entry.cached` deeper into its lane-private suffix
    ///    than the cross-lane LCP (e.g. `131,008 > 126,976`) and `checkpoint_interval` places
    ///    overwritten snapshots on even blocks (`k = 2, 4`), `PinSharedPrefixes` must stay at the
    ///    true shared prefix boundary (`k = 2`) rather than advancing into lane 0's private suffix
    ///    (`k = 4`), so every other lane hits the seeded `KeyForm::Snapshot` on the target layout.
    #[test]
    fn cross_tp_multi_lane_deeper_cached_private_suffix_seeds_shared_boundary_snapshot() {
        let (mut pred, mut pred_pool, _) = hybrid_scheduler(1, 10, 0x11, 0xAA, 1, false, true);
        let (mut target, mut target_pool, target_stamped) =
            hybrid_scheduler(2, 20, 0x22, 0xAA, 2, false, true);
        assert_ne!(
            pred.serving.contexts().decls(),
            target.serving.contexts().decls()
        );

        // 3 lanes share a 13-token prefix (`3 * 4 + 1 = 13`, aligned_lcp = 12 = 3 blocks), plus
        // distinct 8-token (2-block) per-lane suffixes (`total = 21` tokens).
        let shared: Vec<u32> = (100..113).collect();
        let mut lane0 = shared.clone();
        lane0.extend(1000..1008);
        let mut lane1 = shared.clone();
        lane1.extend(2000..2008);
        let mut lane2 = shared.clone();
        lane2.extend(3000..3008);

        let pred_root = pred.key_root(0);
        let pred_salt = isolation_salt(&pred_root, None, 0);
        let pred_ver = pred.serving.contexts().version();
        let pred_decls = pred.serving.contexts().decls().to_vec();
        let lane0_chain = Chained::new(
            pred_salt,
            lane0.clone(),
            Vec::new(),
            4,
            pred_ver,
            &pred_decls,
        )
        .expect("lane0 Chained");

        // Predecessor holds all 5 appended blocks of lane0 AND overwritten snapshots only on even
        // blocks `k = 2` (inside shared prefix) and `k = 4` (inside lane0's private suffix),
        // modeling `checkpoint_interval = 128` (= 2 blocks).
        let mut pred_catalogue = Vec::new();
        for &d in &lane0_chain.block_digests()[0] {
            pred_catalogue.push((Key(d.0), 0u8, 4u16, 0u8, 1u64, 0u64));
        }
        for &d in &lane0_chain.block_digests()[2] {
            pred_catalogue.push((Key(d.0), 2u8, 4u16, 0u8, 1u64, 0u64));
        }
        let shared_snap_k2 = lane0_chain
            .snapshot_digest(pred_ver, 1, 2)
            .expect("snapshot k=2");
        let private_snap_k4 = lane0_chain
            .snapshot_digest(pred_ver, 1, 4)
            .expect("snapshot k=4");
        pred_catalogue.push((Key(shared_snap_k2.0), 1u8, 4u16, 0u8, 1u64, 0u64));
        pred_catalogue.push((Key(private_snap_k4.0), 1u8, 4u16, 0u8, 1u64, 0u64));
        finish_initial_list(&mut pred, &mut pred_pool, pred_catalogue);
        finish_initial_list(&mut target, &mut target_pool, Vec::new());

        // Lane 0 has `cached = 20` (5 full blocks, deeper than shared LCP!); lanes 1 & 2 hit only
        // the shared prefix (`cached = 8`).
        insert_active_request(&mut pred, 1, lane0, None, 20);
        insert_active_request(&mut pred, 2, lane1, None, 8);
        insert_active_request(&mut pred, 3, lane2, None, 8);
        pred.waiting.clear();
        let _ = drain_requests(&mut pred_pool);

        let (pin_tx, pin_rx) = crossbeam_channel::bounded(1);
        pred.apply(Message::PinSharedPrefixes(pin_tx));
        pred.step();
        let mut pinned_gdn_keys = Vec::new();
        for (id, req) in drain_requests(&mut pred_pool) {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut pred_pool, id, Completion::Attached { slot: 4 });
                }
                PoolRequest::Pin {
                    class, at, keys, ..
                } => {
                    if class == 1 {
                        pinned_gdn_keys.push((at, keys.clone()));
                    }
                    push_completion(
                        &mut pred_pool,
                        id,
                        Completion::Pinned {
                            blocks: vec![vec![]; keys.len()],
                            host: 0,
                        },
                    );
                }
                other => panic!("unexpected predecessor request: {other:?}"),
            }
        }
        pred.step();

        let pinned = pin_rx.try_recv().expect("predecessor replied");
        assert_eq!(pinned.len(), 1);
        assert_eq!(
            pinned[0].blocks, 2,
            "must stay at shared boundary k=2 rather than lane0's cached private suffix k=4"
        );
        assert_eq!(pinned[0].prompt_prefix, shared[..9]);
        assert_eq!(pinned[0].tables, vec![(0, 0, 2), (1, 2, 1), (2, 0, 2)]);
        assert_eq!(pinned_gdn_keys, vec![(2, vec![Key(shared_snap_k2.0)])]);

        // Seed onto TP2 target (`2x` per-rank bytes_per_position).
        let (seed_tx, seed_rx) = crossbeam_channel::bounded(1);
        target.apply(Message::SeedSharedPrefixes(pinned, seed_tx));
        target.step();
        for (id, req) in drain_requests(&mut target_pool) {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut target_pool, id, Completion::Attached { slot: 1 });
                }
                PoolRequest::Import { tables, .. } => {
                    assert_eq!(tables, vec![(0, 0, 2), (1, 2, 1), (2, 0, 2)]);
                    push_completion(
                        &mut target_pool,
                        id,
                        Completion::Imported { pages: Vec::new() },
                    );
                }
                other => panic!("unexpected target request: {other:?}"),
            }
        }
        target.step();

        let mut target_catalogue = Vec::new();
        let commits = drain_requests(&mut target_pool);
        assert_eq!(commits.len(), 5, "2 kv + 1 gdn@2 + 2 mtp commits");
        for (id, req) in commits {
            match req {
                PoolRequest::Commit {
                    class,
                    key,
                    tokens,
                    after,
                    ..
                } => {
                    assert!(after.is_empty());
                    target_catalogue.push((key, class, tokens, 0u8, 1u64, 0u64));
                    push_completion(&mut target_pool, id, Completion::Committed);
                }
                other => panic!("expected Commit, got {other:?}"),
            }
        }
        target.step();

        let stamped_detach = take_stamped(&target_stamped);
        target.apply(Message::Submit(stamped_detach));
        target.step();
        for _ in 0..3 {
            let reqs = drain_requests(&mut target_pool);
            if reqs.is_empty() {
                break;
            }
            for (id, req) in reqs {
                match req {
                    PoolRequest::Detach { .. } => {
                        push_completion(&mut target_pool, id, Completion::Done);
                    }
                    PoolRequest::List => {
                        push_completion(
                            &mut target_pool,
                            id,
                            Completion::Listing {
                                keys: target_catalogue.clone(),
                            },
                        );
                    }
                    other => panic!("unexpected request: {other:?}"),
                }
            }
            target.step();
        }

        let summary = seed_rx.try_recv().expect("target replied");
        assert_eq!(summary.prefixes, 1);
        assert_eq!(summary.imported_blocks, 5);
        assert_eq!(summary.committed_blocks, 5);

        // Verify target's serving contexts learned the target-rooted shared snapshot at k=2.
        let target_chain = Chained::new(
            isolation_salt(&target.key_root(0), None, 0),
            shared[..9].to_vec(),
            Vec::new(),
            4,
            target.serving.contexts().version(),
            target.serving.contexts().decls(),
        )
        .expect("target Chained");
        let target_snap_k2 = target_chain
            .snapshot_digest(target.serving.contexts().version(), 1, 2)
            .expect("target snapshot k=2");
        let learned: HashMap<hlse_core::key::Key, KeyForm> = target
            .serving
            .contexts()
            .shared_blocks(0)
            .map(|(k, s)| (k, s.form))
            .collect();
        assert_eq!(learned.get(&target_snap_k2), Some(&KeyForm::Snapshot));
    }

    /// Multi-group hierarchical shared-prefix workload (`[Sys + DocA]` and `[Sys + DocB]`):
    /// 1. `PinSharedPrefixes` must extract BOTH deep document branches (never collapsing them into
    ///    just the 1-block `Sys` ancestor);
    /// 2. `SeedSharedPrefixes` must wait for ALL sibling `Request::Import`s to finish before
    ///    submitting any `Request::Commit` (preventing `has_inflight_import_reuse` refusals) and
    ///    deduplicate shared ancestor block commits across sibling owners.
    #[test]
    fn multi_group_hierarchical_shared_prefixes_seed_both_branches_with_deduped_commits() {
        let (mut pred, mut pred_pool, _) = hybrid_scheduler(1, 10, 0x11, 0xAA, 1, false, true);
        let (mut target, mut target_pool, target_stamped) =
            hybrid_scheduler(2, 20, 0x22, 0xAA, 2, false, true);

        // Common 1-block system prompt (4 tokens), branching into two 3-block documents (13
        // tokens including the `after = 1` token), each shared by 2 requests with unique tails.
        let sys: Vec<u32> = vec![10, 11, 12, 13];
        let mut doc_a = sys.clone();
        doc_a.extend([100, 101, 102, 103, 104, 105, 106, 107, 108]);
        let mut doc_b = sys.clone();
        doc_b.extend([200, 201, 202, 203, 204, 205, 206, 207, 208]);

        let mut req_a1 = doc_a.clone();
        req_a1.extend([1001, 1002, 1003, 1004]);
        let mut req_a2 = doc_a.clone();
        req_a2.extend([1011, 1012, 1013, 1014]);
        let mut req_b1 = doc_b.clone();
        req_b1.extend([2001, 2002, 2003, 2004]);
        let mut req_b2 = doc_b.clone();
        req_b2.extend([2011, 2012, 2013, 2014]);

        let pred_root = pred.key_root(0);
        let pred_salt = isolation_salt(&pred_root, None, 0);
        let pred_ver = pred.serving.contexts().version();
        let pred_decls = pred.serving.contexts().decls().to_vec();

        let mut pred_catalogue = Vec::new();
        let mut inserted_keys = HashSet::new();
        for prefix in [&doc_a, &doc_b] {
            let chain = Chained::new(
                pred_salt.clone(),
                prefix.clone(),
                Vec::new(),
                4,
                pred_ver,
                &pred_decls,
            )
            .expect("doc Chained");
            for class in [0usize, 2usize] {
                for &d in &chain.block_digests()[class] {
                    let k = Key(d.0);
                    if inserted_keys.insert((class as u8, k)) {
                        pred_catalogue.push((k, class as u8, 4u16, 0u8, 1u64, 0u64));
                    }
                }
            }
            for depth in [1usize, 3usize] {
                let snap = chain.snapshot_digest(pred_ver, 1, depth).expect("snap");
                let k = Key(snap.0);
                if inserted_keys.insert((1u8, k)) {
                    pred_catalogue.push((k, 1u8, 4u16, 0u8, 1u64, 0u64));
                }
            }
        }
        finish_initial_list(&mut pred, &mut pred_pool, pred_catalogue);
        finish_initial_list(&mut target, &mut target_pool, Vec::new());

        insert_active_request(&mut pred, 1, req_a1, None, 12);
        insert_active_request(&mut pred, 2, req_a2, None, 12);
        insert_active_request(&mut pred, 3, req_b1, None, 12);
        insert_active_request(&mut pred, 4, req_b2, None, 12);
        pred.waiting.clear();
        let _ = drain_requests(&mut pred_pool);

        let (pin_tx, pin_rx) = crossbeam_channel::bounded(1);
        pred.apply(Message::PinSharedPrefixes(pin_tx));
        pred.step();
        for _ in 0..4 {
            let reqs = drain_requests(&mut pred_pool);
            if reqs.is_empty() {
                break;
            }
            for (id, req) in reqs {
                match req {
                    PoolRequest::Attach { .. } => {
                        push_completion(&mut pred_pool, id, Completion::Attached { slot: 2 });
                    }
                    PoolRequest::Pin { keys, .. } => {
                        push_completion(
                            &mut pred_pool,
                            id,
                            Completion::Pinned {
                                blocks: vec![vec![]; keys.len()],
                                host: 0,
                            },
                        );
                    }
                    other => panic!("unexpected pred request: {other:?}"),
                }
            }
            pred.step();
        }

        let pinned = pin_rx.try_recv().expect("predecessor replied");
        // Expect DocA (3 blocks, holders=2, score=6) and DocB (3 blocks, holders=2, score=6).
        // Sys alone has `lcp = 4`, which yields `(4 - 1)/4 = 0` aligned blocks under `after = 1`.
        assert_eq!(pinned.len(), 2, "must extract both DocA and DocB branches");
        let prefixes: BTreeSet<Vec<u32>> = pinned.iter().map(|p| p.prompt_prefix.clone()).collect();
        assert!(prefixes.contains(&doc_a));
        assert!(prefixes.contains(&doc_b));

        // Phase 1 barrier check: complete ONLY the first Import; verify ZERO Commits are submitted
        // while the second Import is still in flight.
        let (seed_tx, seed_rx) = crossbeam_channel::bounded(1);
        target.apply(Message::SeedSharedPrefixes(pinned, seed_tx));
        target.step();
        let mut import_ids = Vec::new();
        for (id, req) in drain_requests(&mut target_pool) {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut target_pool, id, Completion::Attached { slot: 1 });
                }
                PoolRequest::Import { .. } => {
                    import_ids.push(id);
                }
                other => panic!("unexpected target request: {other:?}"),
            }
        }
        assert_eq!(import_ids.len(), 2);

        push_completion(
            &mut target_pool,
            import_ids[0],
            Completion::Imported { pages: Vec::new() },
        );
        target.step();
        assert!(
            drain_requests(&mut target_pool).is_empty(),
            "must NOT submit Commit while sibling Import is still in flight"
        );

        // Now finish the second Import -> Phase 2 submits deduplicated Commits across both docs.
        push_completion(
            &mut target_pool,
            import_ids[1],
            Completion::Imported { pages: Vec::new() },
        );
        target.step();

        let commit_reqs = drain_requests(&mut target_pool);
        // DocA and DocB share block 0 of `kv` (4 tokens = `sys`, `after=0`), while `mtp` block 0
        // depends on token index 4 (`100` vs `200`, `after=1`) so it differs! Thus unique blocks =
        // 5 `kv` (1 shared + 2 DocA + 2 DocB) + 6 `mtp` (3 DocA + 3 DocB) + 2 `gdn` snapshots = 13.
        assert_eq!(
            commit_reqs.len(),
            13,
            "shared Sys kv block 0 must be deduplicated across DocA and DocB commits"
        );
        let mut target_catalogue = Vec::new();
        let mut seen_commit_keys = HashSet::new();
        for (id, req) in commit_reqs {
            match req {
                PoolRequest::Commit {
                    class,
                    key,
                    tokens,
                    after,
                    ..
                } => {
                    assert!(after.is_empty());
                    assert!(
                        seen_commit_keys.insert((class, key)),
                        "no duplicate Commit key across sibling seed owners"
                    );
                    target_catalogue.push((key, class, tokens, 0u8, 1u64, 0u64));
                    push_completion(&mut target_pool, id, Completion::Committed);
                }
                other => panic!("expected Commit, got {other:?}"),
            }
        }
        target.step();

        let stamped_detach = take_stamped(&target_stamped);
        assert_eq!(stamped_detach.len(), 2);
        target.apply(Message::Submit(stamped_detach));
        target.step();
        for _ in 0..4 {
            let reqs = drain_requests(&mut target_pool);
            if reqs.is_empty() {
                break;
            }
            for (id, req) in reqs {
                match req {
                    PoolRequest::Detach { .. } => {
                        push_completion(&mut target_pool, id, Completion::Done);
                    }
                    PoolRequest::List => {
                        push_completion(
                            &mut target_pool,
                            id,
                            Completion::Listing {
                                keys: target_catalogue.clone(),
                            },
                        );
                    }
                    other => panic!("unexpected finish request: {other:?}"),
                }
            }
            target.step();
        }

        let summary = seed_rx.try_recv().expect("target replied");
        assert_eq!(summary.prefixes, 2);
        assert_eq!(summary.imported_blocks, 14);
        assert_eq!(summary.committed_blocks, 13);
        assert_eq!(target.serving.contexts().shared_blocks(0).len(), 13);
    }

    /// Dropping the `PinSharedPrefixes` receiver (for example after an orchestrator timeout) must
    /// immediately detach every pinned helper owner on the predecessor so no `groups[home].held`
    /// slot or buffer-pool pin leaks (`S2-SCH-004`).
    #[test]
    fn pin_shared_prefixes_detaches_owners_when_reply_dropped() {
        let (mut pred, mut pred_pool, pred_stamped) =
            hybrid_scheduler(1, 10, 0x11, 0xAA, 1, true, true);
        let shared: Vec<u32> = (100..113).collect();
        let mut prompt1 = shared.clone();
        prompt1.extend([201, 202, 203, 204]);
        let mut prompt2 = shared.clone();
        prompt2.extend([301, 302, 303, 304]);

        let pred_root = pred.key_root(0);
        let pred_salt = isolation_salt(&pred_root, None, 0);
        let pred_ver = pred.serving.contexts().version();
        let pred_decls = pred.serving.contexts().decls().to_vec();
        let pred_chain = Chained::new(pred_salt, shared, Vec::new(), 4, pred_ver, &pred_decls)
            .expect("pred Chained");

        let mut pred_catalogue = Vec::new();
        for &d in &pred_chain.block_digests()[0] {
            pred_catalogue.push((Key(d.0), 0u8, 4u16, 0u8, 1u64, 0u64));
        }
        for &d in &pred_chain.block_digests()[2] {
            pred_catalogue.push((Key(d.0), 2u8, 4u16, 0u8, 1u64, 0u64));
        }
        let pred_snap = pred_chain
            .snapshot_digest(pred_ver, 1, 3)
            .expect("pred snapshot k=3");
        pred_catalogue.push((Key(pred_snap.0), 1u8, 4u16, 0u8, 1u64, 0u64));
        finish_initial_list(&mut pred, &mut pred_pool, pred_catalogue);
        let snap_id = pred.blocks.identity(Key(pred_snap.0), 1);
        pred.take(hlse_core::serving::Catalogue::learned(
            0,
            vec![(snap_id, pred_snap, 1, KeyForm::Snapshot)],
            Vec::new(),
        ));
        pred.perform();

        for (req_id, prompt) in [(1u64, prompt1), (2u64, prompt2)] {
            let gen_req = GenerationRequest {
                request_id: RequestId(req_id),
                trace: 0,
                prompt_token_ids: prompt,
                multimodal_inputs: Default::default(),
                sampling: Default::default(),
                max_und_tokens: 16,
                priority: 0,
                cache: Default::default(),
                generated_token_ids: Vec::new(),
                adapter: 0,
                transfer: false,
                lend: None,
                extras: Default::default(),
            };
            pred.apply(Message::AddRequest(
                Request::Generation(Box::new(gen_req)),
                NonZeroU32::new(8).expect("non-zero"),
                Vec::new(),
            ));
            pred.homes.insert(RequestId(req_id), 0);
        }
        pred.waiting.clear();
        let _ = drain_requests(&mut pred_pool);

        let (pin_tx, pin_rx) = crossbeam_channel::bounded(1);
        pred.apply(Message::PinSharedPrefixes(pin_tx));
        pred.step();
        assert_eq!(pred.groups[0].held, 1, "helper owner occupies one slot");

        // Orchestrator times out and drops `pin_rx` before the pins complete.
        drop(pin_rx);

        let mut helper_owner = None;
        for (id, req) in drain_requests(&mut pred_pool) {
            match req {
                PoolRequest::Attach { owner, .. } => {
                    helper_owner = Some(owner);
                    push_completion(&mut pred_pool, id, Completion::Attached { slot: 3 });
                }
                PoolRequest::Pin { keys, .. } => {
                    push_completion(
                        &mut pred_pool,
                        id,
                        Completion::Pinned {
                            blocks: vec![Vec::new(); keys.len()],
                            host: 0,
                        },
                    );
                }
                other => panic!("unexpected pin request: {other:?}"),
            }
        }
        pred.step();
        assert!(pred.prefix_pin.is_none());

        // `finish_prefix_pin` must immediately queue `Detach` via stamp -> `Submit`.
        let stamped = take_stamped(&pred_stamped);
        assert_eq!(stamped.len(), 1);
        assert!(matches!(
            stamped[0],
            PoolRequest::Detach { owner, .. } if Some(owner) == helper_owner
        ));
        pred.apply(Message::Submit(stamped));
        pred.step();
        for (id, req) in drain_requests(&mut pred_pool) {
            assert!(matches!(req, PoolRequest::Detach { .. }));
            push_completion(&mut pred_pool, id, Completion::Done);
        }
        pred.step();
        assert_eq!(
            pred.groups[0].held, 0,
            "dropped reply receiver must detach helper owner and release its group slot"
        );
    }

    /// An unrelated in-flight `Listing::Catalogue { seed: false }` must NOT prematurely complete
    /// `PrefixSeed` while its post-commit `seed: true` catalogue refresh is still pending
    /// (`S2-SCH-004`).
    #[test]
    fn prefix_seed_ignores_unrelated_catalogue_list_while_awaiting_seed_list() {
        let (mut target, mut target_pool, target_stamped) =
            hybrid_scheduler(2, 20, 0x22, 0xAA, 2, false, true);
        finish_initial_list(&mut target, &mut target_pool, Vec::new());

        let shared: Vec<u32> = (100..113).collect();
        let target_root = target.key_root(0);
        let target_salt = isolation_salt(&target_root, None, 0);
        let ver = target.serving.contexts().version();
        let decls = target.serving.contexts().decls().to_vec();
        let target_chain = Chained::new(target_salt, shared.clone(), Vec::new(), 4, ver, &decls)
            .expect("target Chained");
        let kv_key = Key(target_chain.block_digests()[0][0].0);

        let prefix = PinnedSharedPrefix {
            pred_session: 10,
            pred_owner: OwnerId(99),
            pred_lend_root: [0x11; 32],
            pred_numerics: target.numerics,
            block_size: 4,
            contexts: target.contexts.clone(),
            overwritten: target.overwritten.clone(),
            decls,
            prompt_prefix: shared,
            isolation_key: None,
            adapter: 0,
            blocks: 1,
            tables: vec![(0, 0, 1)],
        };

        let (seed_tx, seed_rx) = crossbeam_channel::bounded(1);
        target.apply(Message::SeedSharedPrefixes(vec![prefix], seed_tx));
        target.step();

        let mut import_seen = false;
        for (id, req) in drain_requests(&mut target_pool) {
            match req {
                PoolRequest::Attach { .. } => {
                    push_completion(&mut target_pool, id, Completion::Attached { slot: 1 });
                }
                PoolRequest::Import { .. } => {
                    import_seen = true;
                    push_completion(
                        &mut target_pool,
                        id,
                        Completion::Imported { pages: Vec::new() },
                    );
                }
                other => panic!("unexpected import-phase req: {other:?}"),
            }
        }
        assert!(import_seen, "seed Import must be posted");
        target.step();

        let commit_id = drain_requests(&mut target_pool)
            .into_iter()
            .find_map(|(id, req)| matches!(req, PoolRequest::Commit { .. }).then_some(id))
            .expect("seed Commit posted");

        // Queue an unrelated non-seed `list_catalogue(false)` BEFORE the commit finishes so
        // `target.listing` holds `[Catalogue { seed: false }, Catalogue { seed: true }]` once
        // the commit triggers `list_catalogue_for_seed()`. Because `List` needs the whole ring
        // free, the unrelated `List` posts once `commit_id` completes below.
        target.list_catalogue(false);
        push_completion(&mut target_pool, commit_id, Completion::Committed);
        target.step();
        let stamped = take_stamped(&target_stamped);
        assert_eq!(stamped.len(), 1);
        target.apply(Message::Submit(stamped));
        target.step();

        let unrelated_list_id = drain_requests(&mut target_pool)
            .into_iter()
            .find_map(|(id, req)| matches!(req, PoolRequest::List).then_some(id))
            .expect("unrelated list posted once Commit freed the ring");

        // Completing the earlier unrelated empty `List` must NOT complete `PrefixSeed`, and must
        // release ring room so `Detach` and the seed's own post-commit `List` post to the pool.
        push_completion(
            &mut target_pool,
            unrelated_list_id,
            Completion::Listing { keys: Vec::new() },
        );
        target.step();
        assert!(
            seed_rx.try_recv().is_err(),
            "unrelated pre-commit catalogue list must not prematurely resolve PrefixSeed"
        );
        assert!(target.prefix_seed.is_some());

        let mut seed_list_id = None;
        for _ in 0..4 {
            let reqs = drain_requests(&mut target_pool);
            if reqs.is_empty() {
                break;
            }
            for (id, req) in reqs {
                match req {
                    PoolRequest::Detach { .. } => {
                        push_completion(&mut target_pool, id, Completion::Done);
                    }
                    PoolRequest::List => {
                        seed_list_id = Some(id);
                    }
                    other => panic!("unexpected post-commit req: {other:?}"),
                }
            }
            if seed_list_id.is_some() {
                break;
            }
            target.step();
        }
        let seed_list_id = seed_list_id.expect("seed list posted after unrelated list completed");

        // Completing the seed's own `List` learns the seeded key and resolves `PrefixSeed`.
        push_completion(
            &mut target_pool,
            seed_list_id,
            Completion::Listing {
                keys: vec![(kv_key, 0u8, 4u16, 0u8, 1u64, 0u64)],
            },
        );
        target.step();
        let summary = seed_rx
            .try_recv()
            .expect("seed resolves once its own post-commit List completes");
        assert_eq!(summary.committed_blocks, 1);
        assert_eq!(target.serving.contexts().shared_blocks(0).len(), 1);
    }
}
