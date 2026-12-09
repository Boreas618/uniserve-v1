//! Target-side cross-layout shared-prefix import, commit, and catalogue refresh.

use std::collections::{HashMap, HashSet};

use crossbeam_channel::Sender;
use hlse_core::contexts::Chained;
use storage::Key;
use storage::runtime::{self, Completion, OwnerId};

use super::{
    PinnedSharedPrefix, PrefixSeed, SEED_TIMEOUT, SeedOwnerPhase, SeedSummary, SeedingOwner,
    TargetCommits, decls_keying_compatible,
};
use crate::scheduler::Scheduler;

impl Scheduler {
    /// catalogue before replying with [`SeedSummary`].
    pub(in crate::scheduler) fn start_seed_shared_prefixes(
        &mut self,
        prefixes: Vec<PinnedSharedPrefix>,
        reply: Sender<SeedSummary>,
    ) {
        if let Some(earlier) = self.handoff.prefix_seed.take() {
            self.abort_prefix_seed(earlier);
        }

        let began = self.clock.now();
        if !self.policy.budget.prefix_caching || prefixes.is_empty() || self.arenas.block_size == 0
        {
            tracing::info!(
                scheduler = self.policy.index,
                prefix_caching = self.policy.budget.prefix_caching,
                prefixes = prefixes.len(),
                block_size = self.arenas.block_size,
                "target cross-layout prefix seed skipped before import"
            );
            let _ = reply.send(SeedSummary::default());
            return;
        }
        let Some(&transport) = self.handoff.transports.first() else {
            tracing::warn!("cross-layout prefix seed skipped: Storage Server states no transport");
            let _ = reply.send(SeedSummary::default());
            return;
        };

        let target_decls = self.serving.contexts().decls().to_vec();
        let mut owners: HashMap<OwnerId, SeedingOwner> = HashMap::new();

        for prefix in prefixes {
            let numerics_ok = prefix.pred_numerics == self.policy.numerics;
            let block_size_ok = prefix.block_size == self.arenas.block_size;
            let contexts_ok = prefix.contexts == self.arenas.contexts;
            let overwritten_ok = prefix.overwritten == self.arenas.overwritten;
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
                    scheduler = self.policy.index,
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
                        scheduler = self.policy.index,
                        home,
                        "target cross-layout prefix seed skipped same-layout lend_root"
                    );
                    continue;
                }
                if self.groups[home].held >= self.groups[home].capacity.slots {
                    tracing::info!(
                        scheduler = self.policy.index,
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
                scheduler = self.policy.index,
                elapsed_ms,
                "target cross-layout prefix seed queued zero import owners"
            );
            let _ = reply.send(SeedSummary {
                elapsed_ms,
                ..SeedSummary::default()
            });
            return;
        }

        self.handoff.prefix_seed = Some(PrefixSeed {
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

    /// Invoked right after `self.responded` processes a `Request::List` completion so a target
    /// `PrefixSeed` waiting for its post-commit `list_catalogue(false)` completes once the serving
    /// machine has learned every seeded block.
    pub(in crate::scheduler) fn on_prefix_seed_listed(&mut self) {
        let done = if let Some(seed) = self.handoff.prefix_seed.as_mut()
            && let Some(remaining) = seed.awaiting_lists.as_mut()
        {
            *remaining = remaining.saturating_sub(1);
            *remaining == 0
        } else {
            false
        };
        if done && let Some(seed) = self.handoff.prefix_seed.take() {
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
                scheduler = self.policy.index,
                prefixes = summary.prefixes,
                imported_blocks = summary.imported_blocks,
                committed_blocks = summary.committed_blocks,
                elapsed_ms = summary.elapsed_ms,
                "cross-layout shared prefix seeding completed"
            );
            let _ = seed.reply.send(summary);
        }
    }

    /// Handles a completion targeting an active `PrefixSeed` helper owner on the target scheduler.
    pub(super) fn handle_prefix_seed_completion(
        &mut self,
        request: Option<&runtime::Request>,
        completion: &Completion,
    ) -> bool {
        let Some(seed) = self.handoff.prefix_seed.as_mut() else {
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
                    scheduler = self.policy.index,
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
                            scheduler = self.policy.index,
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
            self.exec.detaching.insert(owner, home);
            self.pair.submit(runtime::Request::Detach {
                owner,
                after: Vec::new(),
            });
        }

        // Phase 1 -> Phase 2 barrier: submit `Request::Commit { after: [] }` only once EVERY
        // sibling `seed_owner`'s `Request::Import` has finished, guaranteeing
        // `BufferPool::has_inflight_import_reuse` is false across overlapping multi-group
        // shared prefixes, and deduplicating identical `(home, class, key)` commits across owners.
        let ready_to_commit = self.handoff.prefix_seed.as_ref().is_some_and(|seed| {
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
                .handoff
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
            // Commit deeper leaf suffixes BEFORE shallower shared trunks so leaf blocks sit at the
            // oldest LRU end (evicted first under pressure) and shared trunk roots stay at the
            // newest LRU end (matching `build_target_commits` descending-position order).
            imported_owners
                .sort_by_key(|(owner, _, prefix)| (std::cmp::Reverse(prefix.blocks), owner.0));

            let tokens = u16::try_from(self.arenas.block_size).unwrap_or(u16::MAX);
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
                    self.blocks.catalogue.anchor_snapshot(snap_key, app_key);
                }
                if commits.is_empty() {
                    if let Some(seed) = self.handoff.prefix_seed.as_mut()
                        && let Some(state) = seed.owners.get_mut(&owner)
                    {
                        state.phase = SeedOwnerPhase::Done;
                    }
                    self.exec.detaching.insert(owner, home);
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
                    if let Some(seed) = self.handoff.prefix_seed.as_mut()
                        && let Some(state) = seed.owners.get_mut(&owner)
                    {
                        state.phase = SeedOwnerPhase::Committing { remaining: count };
                    }
                }
            }
        }

        let all_owners_done = self.handoff.prefix_seed.as_ref().is_some_and(|seed| {
            seed.awaiting_lists.is_none()
                && seed
                    .owners
                    .values()
                    .all(|o| matches!(o.phase, SeedOwnerPhase::Done))
        });
        if all_owners_done {
            let (seeded_prefixes, imported_blocks, committed_blocks) = self
                .handoff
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
                if let Some(seed) = self.handoff.prefix_seed.as_mut() {
                    seed.seeded_prefixes = seeded_prefixes;
                    seed.imported_blocks = imported_blocks;
                    seed.committed_blocks = committed_blocks;
                    seed.awaiting_lists = Some(1);
                }
            } else if let Some(seed) = self.handoff.prefix_seed.take() {
                let elapsed_ms = self
                    .clock
                    .now()
                    .saturating_duration_since(seed.began)
                    .as_millis() as u64;
                tracing::info!(
                    scheduler = self.policy.index,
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

    pub(super) fn abort_prefix_seed(&mut self, seed: PrefixSeed) {
        for (_, state) in seed.owners {
            if !matches!(state.phase, SeedOwnerPhase::Done) {
                self.exec.detaching.insert(state.owner, state.home);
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
        let salt =
            crate::scheduler::serving::isolation_salt(&root, prefix.isolation_key, prefix.adapter);
        let Some(chained) = Chained::new(
            salt,
            prefix.prompt_prefix.clone(),
            Vec::new(),
            self.arenas.block_size,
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
            let Some(ctx) = self.arenas.contexts.iter().position(|&c| c == class) else {
                continue;
            };
            if self.arenas.overwritten.contains(&class) {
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
}
