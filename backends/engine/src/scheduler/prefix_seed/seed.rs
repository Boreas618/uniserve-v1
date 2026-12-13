//! Target-side cross-layout shared-prefix import, commit, and catalogue refresh.

use std::collections::{HashMap, HashSet};
use std::sync::mpsc;
use std::time::Instant;

use crossbeam_channel::Sender;
use hlse_core::Machine as _;
use hlse_core::contexts::{Chained, ContextDecl};
use storage::Key;
use storage::runtime::{self, Completion, OwnerId};

use super::{
    PinnedSharedPrefix, PrefixSeed, PrefixSeedState, SeedCommitPlan, SeedSummary, SeededOwners,
    TargetCommits, decls_keying_compatible, hash_prefix_trie,
};
use crate::scheduler::Scheduler;
use crate::scheduler::handoff::{BlockRanges, ImportPhase, PendingImport, SeedStage};

/// One queued target seed owner's `(owner, salt, prompt_prefix, blocks, tables)` input to the
/// background trie commit planner.
type PrefixWarmupEntry = (OwnerId, Vec<u8>, Vec<u32>, usize, Vec<(u8, u32, u32)>);

/// Builds [`PrefixWarmupEntry`] inputs for a batch of `(owner, home, prefix)` tuples.
fn build_seed_specs<'a>(
    owners: impl IntoIterator<Item = (OwnerId, &'a PinnedSharedPrefix)>,
) -> Vec<PrefixWarmupEntry> {
    owners
        .into_iter()
        .map(|(owner, prefix)| {
            let salt =
                crate::scheduler::serving::isolation_salt(prefix.isolation_key, prefix.adapter);
            (
                owner,
                salt,
                prefix.prompt_prefix.clone(),
                prefix.blocks,
                prefix.tables.clone(),
            )
        })
        .collect()
}

/// Builds target-rooted commits and snapshot anchors for a batch of owners using trie-incremental
/// hashing ([`hash_prefix_trie`]).
fn build_target_commit_map(
    specs: Vec<PrefixWarmupEntry>,
    computation: hlse_core::key::Key,
    block_size: usize,
    decls: &[ContextDecl],
    contexts: &[u8],
    overwritten: &[u8],
    first_appended: Option<usize>,
) -> HashMap<OwnerId, TargetCommits> {
    let hash_items: Vec<(Vec<u8>, Vec<u32>)> = specs
        .iter()
        .map(|(_, salt, prompt_prefix, _, _)| (salt.clone(), prompt_prefix.clone()))
        .collect();
    let chains = hash_prefix_trie(&hash_items, block_size, computation, decls);
    let mut map = HashMap::with_capacity(specs.len());
    for ((owner, _, _, blocks, tables), chained) in specs.into_iter().zip(chains) {
        let target_commits = match chained {
            Some(chained) => target_commits_from_chained(
                &chained,
                computation,
                blocks,
                &tables,
                contexts,
                overwritten,
                first_appended,
            ),
            None => TargetCommits::default(),
        };
        map.insert(owner, target_commits);
    }
    map
}

/// Extracts target-rooted `(class, at, key)` commits (descending block position order) and
/// `(snapshot_key, appended_key)` branch anchors from one hashed [`Chained`] prefix.
fn target_commits_from_chained(
    chained: &Chained,
    computation: hlse_core::key::Key,
    blocks: usize,
    tables: &[(u8, u32, u32)],
    contexts: &[u8],
    overwritten: &[u8],
    first_appended: Option<usize>,
) -> TargetCommits {
    let block_digests = chained.block_digests();
    let anchor_app_key = first_appended
        .and_then(|ctx| block_digests.get(ctx))
        .and_then(|digests| blocks.checked_sub(1).and_then(|idx| digests.get(idx)))
        .map(|digest| Key(digest.0));
    let mut commits = Vec::new();
    let mut snapshot_anchors = Vec::new();
    for &(class, at, count) in tables {
        let Some(ctx) = contexts.iter().position(|&c| c == class) else {
            continue;
        };
        if overwritten.contains(&class) {
            if count == 1
                && let Some(digest) = chained.snapshot_digest(computation, ctx, blocks)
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

impl Scheduler {
    /// Builds a [`SeedSummary`] stamped with the elapsed milliseconds since `began`.
    fn seed_summary(
        &self,
        began: Instant,
        prefixes: usize,
        imported_blocks: u64,
        committed_blocks: u64,
    ) -> SeedSummary {
        SeedSummary {
            prefixes,
            imported_blocks,
            committed_blocks,
            elapsed_ms: self
                .clock
                .now()
                .saturating_duration_since(began)
                .as_millis() as u64,
        }
    }

    /// Imports compatible predecessor-pinned shared prefixes onto temporary target helper owners,
    /// commits each block under this target layout's `key_root`, and refreshes the target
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
        let mut seeded_owners_list: Vec<(OwnerId, usize, PinnedSharedPrefix)> = Vec::new();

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
                // Cross-layout prefix seeding applies strictly when `lend_root` differs;
                // same-layout epochs share `kv_ro` directly.
                if self.lend_root(home) == prefix.pred_lend_root {
                    tracing::info!(
                        scheduler = self.policy.index,
                        home,
                        "target cross-layout prefix seed skipped same-layout lend_root"
                    );
                    continue;
                }
                if self.group_slot_demand(home) >= self.groups[home].capacity.slots {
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
                    follow: false,
                    transport,
                    trace: 0,
                });

                self.handoff.imports.insert(
                    owner,
                    PendingImport {
                        owner,
                        home,
                        lender: Some((prefix.pred_session, prefix.pred_owner)),
                        held: BlockRanges::default(),
                        phase: ImportPhase::Seed {
                            prefix: prefix.clone(),
                            stage: SeedStage::Importing,
                            imported_blocks: 0,
                            committed_blocks: 0,
                        },
                    },
                );
                seeded_owners_list.push((owner, home, prefix.clone()));
            }
        }

        if seeded_owners_list.is_empty() {
            let summary = self.seed_summary(began, 0, 0, 0);
            tracing::info!(
                scheduler = self.policy.index,
                elapsed_ms = summary.elapsed_ms,
                "target cross-layout prefix seed queued zero import owners"
            );
            let _ = reply.send(summary);
            return;
        }

        // Kick off target-rooted trie hashing immediately on the background `chains` pool so it
        // overlaps with Phase 1 GPU `Request::Import` copies instead of stalling the scheduler
        // thread when the final `Completion::Imported` arrives.
        let computation = self.serving.contexts().computation();
        let block_size = self.arenas.block_size;
        let contexts = self.arenas.contexts.clone();
        let overwritten = self.arenas.overwritten.clone();
        let first_appended = self.first_appended();
        let specs = build_seed_specs(
            seeded_owners_list
                .iter()
                .map(|(owner, _home, prefix)| (*owner, prefix)),
        );
        let rx = self.chains.run_task(move || {
            build_target_commit_map(
                specs,
                computation,
                block_size,
                &target_decls,
                &contexts,
                &overwritten,
                first_appended,
            )
        });
        let seed_id = self.handoff.next_prefix_seed_id();
        self.handoff.prefix_seed = Some(PrefixSeed {
            state: PrefixSeedState::Active {
                seed_id,
                reply,
                began,
                commit_plan: SeedCommitPlan::Hashing { rx, computation },
                seeded_prefixes: 0,
                imported_blocks: 0,
                committed_blocks: 0,
                awaiting_lists: None,
                seeded_owners: SeededOwners::new(),
            },
        });
        self.poll_prefix_seed_hashing();
    }

    /// Whether a completed cross-layout prefix seed retained seeded owner-block keys for the
    /// upcoming pre-copy phase.
    pub(in crate::scheduler) fn has_seeded_owners(&self) -> bool {
        matches!(
            self.handoff.prefix_seed.as_ref().map(|s| &s.state),
            Some(PrefixSeedState::Seeded { owners }) if !owners.is_empty()
        )
    }

    /// Looks up a seeded target prefix-cache key for predecessor `lender = (session, owner)` at
    /// appended `(class, pos)` on `home`, verifying that the key is still resident in this
    /// target's device catalogue (`shared_entry`) so zero-copy `Request::Pin` never pins an
    /// evicted block.
    pub(in crate::scheduler) fn seeded_key_for(
        &self,
        home: usize,
        lender: (u32, u64),
        class: u8,
        pos: u32,
    ) -> Option<Key> {
        let Some(PrefixSeed {
            state: PrefixSeedState::Seeded { owners },
        }) = self.handoff.prefix_seed.as_ref()
        else {
            return None;
        };
        let key = *owners
            .get(&(home, lender.0, lender.1))?
            .get(&class)?
            .get(&pos)?;
        let hlse_key = hlse_core::key::Key(key.0);
        self.serving
            .contexts()
            .shared_entry(home, &hlse_key)
            .map(|_| key)
    }

    /// Drops stale seeded positions `[start, start + count)` for `(home, lender, class)` when a
    /// pre-copy zero-copy `Request::Pin` is refused or returns short (e.g., due to concurrent
    /// eviction before `Completion::Evicted` updates `serving.contexts()`), forcing the next
    /// pre-copy round to import those positions via `Request::Import` instead of retrying `Pin`.
    pub(in crate::scheduler) fn evict_seeded_positions(
        &mut self,
        home: usize,
        lender: (u32, u64),
        class: u8,
        start: u32,
        count: u32,
    ) -> bool {
        let Some(PrefixSeed {
            state: PrefixSeedState::Seeded { owners },
        }) = self.handoff.prefix_seed.as_mut()
        else {
            return false;
        };
        let Some(by_class) = owners.get_mut(&(home, lender.0, lender.1)) else {
            return false;
        };
        let Some(positions) = by_class.get_mut(&class) else {
            return false;
        };
        let mut removed = false;
        for offset in 0..count {
            if positions.remove(&start.saturating_add(offset)).is_some() {
                removed = true;
            }
        }
        if positions.is_empty() {
            by_class.remove(&class);
        }
        if by_class.is_empty() {
            owners.remove(&(home, lender.0, lender.1));
        }
        removed
    }

    /// Clears the passive post-seed owner index once pre-copy finishes.
    pub(in crate::scheduler) fn clear_seeded_owners(&mut self) {
        if matches!(
            self.handoff.prefix_seed.as_ref().map(|s| &s.state),
            Some(PrefixSeedState::Seeded { .. })
        ) {
            self.handoff.prefix_seed = None;
        }
    }

    /// Polls any in-flight background target-rooted trie hash for an active `PrefixSeed`,
    /// advancing Phase 2 commits as soon as both all GPU imports and the background hash finish.
    pub(super) fn poll_prefix_seed_hashing(&mut self) {
        let updated = match self.handoff.prefix_seed.as_ref().map(|s| &s.state) {
            Some(PrefixSeedState::Active {
                commit_plan: SeedCommitPlan::Hashing { rx, computation },
                ..
            }) => match rx.try_recv() {
                Ok(commits) => Some(SeedCommitPlan::Ready {
                    commits,
                    computation: *computation,
                }),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => {
                    tracing::warn!(
                        scheduler = self.policy.index,
                        "background prefix-seed trie hash disconnected; Phase 2 will recompute inline"
                    );
                    Some(SeedCommitPlan::Failed)
                }
            },
            _ => None,
        };
        if let Some(plan) = updated {
            if let Some(PrefixSeed {
                state: PrefixSeedState::Active { commit_plan, .. },
            }) = self.handoff.prefix_seed.as_mut()
            {
                *commit_plan = plan;
            }
            self.advance_prefix_seed_phase2();
            self.finish_prefix_seed_if_done();
        }
    }

    /// Invoked right after `self.responded` processes a `Request::List` completion tagged with
    /// `seed_id` so a target `PrefixSeed` waiting for its post-commit `list_catalogue_for_seed`
    /// completes once the serving machine has learned every seeded block. Stale listings from an
    /// earlier aborted seed (`seed_id != active_seed_id`) are ignored.
    pub(in crate::scheduler) fn on_prefix_seed_listed(&mut self, seed_id: u64) {
        let done = if let Some(PrefixSeed {
            state:
                PrefixSeedState::Active {
                    seed_id: active_id,
                    awaiting_lists,
                    ..
                },
        }) = self.handoff.prefix_seed.as_mut()
            && *active_id == seed_id
            && let Some(remaining) = awaiting_lists.as_mut()
        {
            *remaining = remaining.saturating_sub(1);
            *remaining == 0
        } else {
            false
        };
        if done
            && let Some(PrefixSeed {
                state:
                    PrefixSeedState::Active {
                        reply,
                        began,
                        seeded_prefixes,
                        imported_blocks,
                        committed_blocks,
                        seeded_owners,
                        ..
                    },
            }) = self.handoff.prefix_seed.take()
        {
            if !seeded_owners.is_empty() {
                self.handoff.prefix_seed = Some(PrefixSeed {
                    state: PrefixSeedState::Seeded {
                        owners: seeded_owners,
                    },
                });
            }
            let summary =
                self.seed_summary(began, seeded_prefixes, imported_blocks, committed_blocks);
            tracing::info!(
                scheduler = self.policy.index,
                prefixes = summary.prefixes,
                imported_blocks = summary.imported_blocks,
                committed_blocks = summary.committed_blocks,
                elapsed_ms = summary.elapsed_ms,
                "cross-layout shared prefix seeding completed"
            );
            let _ = reply.send(summary);
        }
    }

    /// Handles a completion targeting an active `PrefixSeed` helper owner on the target scheduler.
    pub(super) fn handle_prefix_seed_completion(
        &mut self,
        request: Option<&runtime::Request>,
        completion: &Completion,
    ) -> bool {
        if !matches!(
            self.handoff.prefix_seed.as_ref().map(|s| &s.state),
            Some(PrefixSeedState::Active { .. })
        ) {
            return false;
        }
        let Some(req) = request else {
            return false;
        };

        let mut detach_owner: Option<(OwnerId, usize)> = None;
        let mut clear_evict_key: Option<Key> = None;
        let handled = match (req, completion) {
            (runtime::Request::Import { owner, tables, .. }, Completion::Imported { .. }) => {
                if let Some(entry) = self.handoff.imports.get_mut(owner)
                    && let ImportPhase::Seed {
                        stage,
                        imported_blocks,
                        ..
                    } = &mut entry.phase
                {
                    for &(class, at, count) in tables {
                        entry.held.insert_range(class, at, count);
                    }
                    let count: u64 = tables.iter().map(|(_, _, c)| u64::from(*c)).sum();
                    *imported_blocks = count;
                    *stage = SeedStage::Imported;
                    true
                } else {
                    false
                }
            }
            (runtime::Request::Import { owner, .. }, other) => {
                if let Some(entry) = self.handoff.imports.get_mut(owner)
                    && let ImportPhase::Seed { stage, .. } = &mut entry.phase
                {
                    tracing::info!(
                        scheduler = self.policy.index,
                        owner = owner.0,
                        ?other,
                        "cross-layout prefix seed import did not land; skipping prefix"
                    );
                    *stage = SeedStage::Done;
                    detach_owner = Some((entry.owner, entry.home));
                    true
                } else {
                    false
                }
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
            ) => {
                if let Some(entry) = self.handoff.imports.get_mut(owner)
                    && let ImportPhase::Seed {
                        stage,
                        committed_blocks,
                        ..
                    } = &mut entry.phase
                {
                    let committed =
                        matches!(completion, Completion::Committed | Completion::Duplicate);
                    if committed {
                        *committed_blocks += 1;
                        clear_evict_key = Some(*key);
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
                    if let SeedStage::Committing { remaining } = stage {
                        *remaining = remaining.saturating_sub(1);
                        if *remaining == 0 {
                            *stage = SeedStage::Done;
                            detach_owner = Some((entry.owner, entry.home));
                        }
                    }
                    true
                } else {
                    false
                }
            }
            _ => false,
        };

        if !handled {
            return false;
        }
        if let Some(key) = clear_evict_key {
            self.clear_evict_retry_key(&key);
        }

        if let Some((owner, home)) = detach_owner {
            self.control
                .take(hlse_core::serving::ControlInput::StartDetach {
                    owner: owner.0,
                    home,
                });
            self.pair.submit(runtime::Request::Detach {
                owner,
                after: Vec::new(),
            });
        }

        // Poll background trie hashing first so Phase 2 submits immediately if hashing finished
        // before or alongside the final `Completion::Imported`.
        self.poll_prefix_seed_hashing();
        self.advance_prefix_seed_phase2();
        self.finish_prefix_seed_if_done();
        true
    }

    /// Advances or completes active cross-layout prefix seeding after a seed owner's
    /// `Request::Attach` failed and was removed from `self.handoff.imports`.
    pub(in crate::scheduler) fn advance_prefix_seed_after_attach_failure(&mut self) {
        if !matches!(
            self.handoff.prefix_seed.as_ref().map(|s| &s.state),
            Some(PrefixSeedState::Active { .. })
        ) {
            return;
        }
        self.poll_prefix_seed_hashing();
        self.advance_prefix_seed_phase2();
        self.finish_prefix_seed_if_done();
    }

    /// Phase 1 -> Phase 2 barrier: submits `Request::Commit { after: [] }` once EVERY sibling
    /// `seed_owner`'s `Request::Import` has finished AND the overlapped target-rooted trie commit
    /// plan is ready, guaranteeing `BufferPool::has_inflight_import_reuse` is false across
    /// overlapping multi-group shared prefixes while deduplicating identical `(home, class, key)`
    /// commits across owners.
    fn advance_prefix_seed_phase2(&mut self) {
        let ready_plan = matches!(
            self.handoff.prefix_seed.as_ref().map(|s| &s.state),
            Some(PrefixSeedState::Active {
                commit_plan: SeedCommitPlan::Ready { .. },
                ..
            })
        );
        if !ready_plan {
            return;
        }
        let mut any_importing = false;
        let mut any_imported = false;
        for entry in self.handoff.imports.values() {
            if let ImportPhase::Seed { stage, .. } = &entry.phase {
                match stage {
                    SeedStage::Importing => any_importing = true,
                    SeedStage::Imported => any_imported = true,
                    _ => {}
                }
            }
        }
        if any_importing || !any_imported {
            return;
        }
        let mut imported_owners: Vec<(OwnerId, usize, PinnedSharedPrefix)> = self
            .handoff
            .imports
            .values()
            .filter_map(|entry| match &entry.phase {
                ImportPhase::Seed {
                    prefix,
                    stage: SeedStage::Imported,
                    ..
                } => Some((entry.owner, entry.home, prefix.clone())),
                _ => None,
            })
            .collect();
        // Commit deeper leaf suffixes BEFORE shallower shared trunks so leaf blocks sit at the
        // oldest LRU end (evicted first under pressure) and shared trunk roots stay at the newest
        // LRU end (matching descending-position commit order).
        imported_owners
            .sort_by_key(|(owner, _, prefix)| (std::cmp::Reverse(prefix.blocks), owner.0));

        let current_computation = self.serving.contexts().computation();
        let precomputed = match self.handoff.prefix_seed.as_mut().map(|s| &mut s.state) {
            Some(PrefixSeedState::Active { commit_plan, .. }) => {
                match std::mem::replace(commit_plan, SeedCommitPlan::Consumed) {
                    SeedCommitPlan::Ready {
                        commits,
                        computation,
                    } if computation == current_computation => Some(commits),
                    _ => None,
                }
            }
            _ => None,
        };
        let mut commit_map = precomputed.unwrap_or_else(|| {
            let decls = self.serving.contexts().decls().to_vec();
            let specs = build_seed_specs(
                imported_owners
                    .iter()
                    .map(|(owner, _home, prefix)| (*owner, prefix)),
            );
            build_target_commit_map(
                specs,
                current_computation,
                self.arenas.block_size,
                &decls,
                &self.arenas.contexts,
                &self.arenas.overwritten,
                self.first_appended(),
            )
        });

        let tokens = self.arenas.block_tokens();
        let mut seen_commits: HashSet<(usize, u8, Key)> = HashSet::new();
        for (owner, home, prefix) in imported_owners {
            let TargetCommits {
                commits: raw_commits,
                snapshot_anchors,
            } = commit_map.remove(&owner).unwrap_or_default();

            // Record every appended block key for every predecessor active owner covered by this
            // prefix node. At `Precopy` time, `seeded_key_for` checks live catalogue residency
            // (`shared_entry`), so any block that failed to commit or was evicted falls back to
            // `Request::Import` seamlessly.
            if !prefix.covered_owners.is_empty()
                && let Some(PrefixSeed {
                    state: PrefixSeedState::Active { seeded_owners, .. },
                }) = self.handoff.prefix_seed.as_mut()
            {
                for &(class, at, key) in &raw_commits {
                    if self.arenas.overwritten.contains(&class) {
                        continue;
                    }
                    for &(pred_session, pred_owner) in &prefix.covered_owners {
                        seeded_owners
                            .entry((home, pred_session, pred_owner.0))
                            .or_default()
                            .entry(class)
                            .or_default()
                            .insert(at, key);
                    }
                }
            }

            let commits: Vec<(u8, u32, Key)> = raw_commits
                .into_iter()
                .filter(|&(class, _, key)| seen_commits.insert((home, class, key)))
                .collect();
            for (snap_key, app_key) in snapshot_anchors {
                self.blocks.catalogue.anchor_snapshot(snap_key, app_key);
            }
            if commits.is_empty() {
                if let Some(entry) = self.handoff.imports.get_mut(&owner)
                    && let ImportPhase::Seed { stage, .. } = &mut entry.phase
                {
                    *stage = SeedStage::Done;
                }
                self.control
                    .take(hlse_core::serving::ControlInput::StartDetach {
                        owner: owner.0,
                        home,
                    });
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
                if let Some(entry) = self.handoff.imports.get_mut(&owner)
                    && let ImportPhase::Seed { stage, .. } = &mut entry.phase
                {
                    *stage = SeedStage::Committing { remaining: count };
                }
            }
        }
    }

    /// Transitions a `PrefixSeed` whose owners are all `Done` into its final catalogue `List`
    /// refresh (or completes immediately if zero blocks committed).
    fn finish_prefix_seed_if_done(&mut self) {
        let waiting_lists = match self.handoff.prefix_seed.as_ref().map(|s| &s.state) {
            Some(PrefixSeedState::Active { awaiting_lists, .. }) => awaiting_lists.is_some(),
            _ => return,
        };
        if waiting_lists {
            return;
        }
        let mut all_owners_done = true;
        let mut seeded_prefixes = 0usize;
        let mut imported_blocks = 0u64;
        let mut committed_blocks = 0u64;
        let mut seed_owners = Vec::new();
        for entry in self.handoff.imports.values() {
            if let ImportPhase::Seed {
                stage,
                imported_blocks: imp,
                committed_blocks: com,
                ..
            } = &entry.phase
            {
                if !matches!(stage, SeedStage::Done) {
                    all_owners_done = false;
                    break;
                }
                seed_owners.push(entry.owner);
                if *com > 0 {
                    seeded_prefixes += 1;
                }
                imported_blocks += *imp;
                committed_blocks += *com;
            }
        }
        if !all_owners_done {
            return;
        }
        for owner in seed_owners {
            self.handoff.imports.remove(&owner);
        }

        if committed_blocks > 0 {
            let active_seed_id = match self.handoff.prefix_seed.as_ref().map(|s| &s.state) {
                Some(PrefixSeedState::Active { seed_id, .. }) => *seed_id,
                _ => return,
            };
            // Ask the buffer pool for its updated catalogue so every target group learns the
            // newly committed appended blocks and `KeyForm::Snapshot` checkpoints BEFORE
            // `ready_promotion` returns and promotion opens. Tag the `List` with `active_seed_id`
            // so unrelated or stale aborted-seed `List` replies cannot complete this seed early.
            self.list_catalogue_for_seed(active_seed_id);
            if let Some(PrefixSeed {
                state:
                    PrefixSeedState::Active {
                        seeded_prefixes: dst_prefixes,
                        imported_blocks: dst_imported,
                        committed_blocks: dst_committed,
                        awaiting_lists,
                        ..
                    },
            }) = self.handoff.prefix_seed.as_mut()
            {
                *dst_prefixes = seeded_prefixes;
                *dst_imported = imported_blocks;
                *dst_committed = committed_blocks;
                *awaiting_lists = Some(1);
            }
        } else if let Some(PrefixSeed {
            state: PrefixSeedState::Active { reply, began, .. },
        }) = self.handoff.prefix_seed.take()
        {
            let summary = self.seed_summary(began, 0, imported_blocks, 0);
            tracing::info!(
                scheduler = self.policy.index,
                imported_blocks = summary.imported_blocks,
                committed_blocks = 0,
                elapsed_ms = summary.elapsed_ms,
                "cross-layout shared prefix seeding finished with zero committed blocks"
            );
            let _ = reply.send(summary);
        }
    }

    pub(super) fn abort_prefix_seed(&mut self, seed: PrefixSeed) {
        let PrefixSeedState::Active {
            reply,
            began,
            seeded_prefixes,
            imported_blocks,
            committed_blocks,
            ..
        } = seed.state
        else {
            return;
        };
        let seed_owners: Vec<OwnerId> = self
            .handoff
            .imports
            .values()
            .filter(|entry| matches!(entry.phase, ImportPhase::Seed { .. }))
            .map(|entry| entry.owner)
            .collect();
        for owner in seed_owners {
            if let Some(entry) = self.handoff.imports.remove(&owner)
                && let ImportPhase::Seed { stage, .. } = entry.phase
                && !matches!(stage, SeedStage::Done)
            {
                self.control
                    .take(hlse_core::serving::ControlInput::StartDetach {
                        owner: entry.owner.0,
                        home: entry.home,
                    });
                self.pair.submit(runtime::Request::Detach {
                    owner: entry.owner,
                    after: Vec::new(),
                });
            }
        }
        let _ = reply.send(self.seed_summary(
            began,
            seeded_prefixes,
            imported_blocks,
            committed_blocks,
        ));
    }
}
