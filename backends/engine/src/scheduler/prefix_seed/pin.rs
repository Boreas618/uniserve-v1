//! Predecessor-side shared-prefix extraction, resolution, and pinning.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::mpsc;

use crossbeam_channel::Sender;
use hlse_core::Machine as _;
use hlse_core::contexts::{Chained, ContextDecl};
use storage::Key;
use storage::runtime::{self, Completion, OwnerId};

use super::{
    CandidatePrefix, PinnedSharedPrefix, PinningOwner, PrefixPin, PrefixPinPhase,
    appended_block_range, common_prefix_len, hash_prefix_trie,
};
use crate::scheduler::Scheduler;

/// Resolved device pin and host-tier load operations for one candidate trie prefix.
struct ResidentPrefixOps {
    blocks: usize,
    pin_ops: Vec<(u8, u32, Vec<Key>)>,
    load_ops: Vec<(u8, u32, Key)>,
    tables: Vec<(u8, u32, u32)>,
    /// Newly covered `(class, pred_digest)` blocks queued by this prefix so subsequent trie
    /// branches and leaves on the same `home` skip re-pinning and re-importing shared ancestors.
    covered: Vec<(u8, hlse_core::key::Key)>,
}

impl Scheduler {
    /// Extracts deduplicated shared prefixes from active running requests on this predecessor
    /// scheduler, pins/loads their blocks onto temporary helper owners, and replies once ready.
    pub(in crate::scheduler) fn start_pin_shared_prefixes(
        &mut self,
        reply: Sender<Vec<PinnedSharedPrefix>>,
    ) {
        // Abort any stale earlier pin request cleanly before starting a fresh one.
        if let Some(earlier) = self.handoff.prefix_pin.take() {
            self.abort_prefix_pin(earlier);
        }

        if self.arenas.block_size == 0 || self.arenas.contexts.is_empty() {
            let _ = reply.send(Vec::new());
            return;
        }

        let candidates = self.extract_candidate_prefixes();
        if candidates.is_empty() {
            tracing::info!(
                scheduler = self.policy.index,
                active_requests = self.requests.len(),
                "predecessor cross-layout prefix pin found no candidate shared prefixes"
            );
            let _ = reply.send(Vec::new());
            return;
        }

        let computation = self.serving.contexts().computation();
        let decls = self.serving.contexts().decls().to_vec();
        let block_size = self.arenas.block_size;

        let hash_items: Vec<(Vec<u8>, Vec<u32>)> = candidates
            .iter()
            .map(|candidate| {
                let salt = crate::scheduler::serving::isolation_salt(
                    candidate.isolation_key,
                    candidate.adapter,
                );
                (salt, candidate.prompt_prefix.clone())
            })
            .collect();
        let (tx, rx) = mpsc::sync_channel(1);
        let decls_bg = decls.clone();
        let work = Box::new(move || {
            let chains = hash_prefix_trie(&hash_items, block_size, computation, &decls_bg);
            let _ = tx.send(chains);
        });

        // Offload trie hashing onto the background `chains` pool so `Message::PinSharedPrefixes`
        // never blocks the live predecessor scheduler thread; run inline (still incrementally
        // through `hash_prefix_trie`) when no background threads are started (single-threaded
        // tests).
        if let Some(inline_work) = self.chains.spawn_task(work) {
            inline_work();
            let chains = rx.try_recv().unwrap_or_default();
            self.submit_prefix_pins(reply, computation, decls, candidates, chains);
        } else {
            self.handoff.prefix_pin = Some(PrefixPin {
                reply,
                phase: PrefixPinPhase::Hashing {
                    rx,
                    computation,
                    decls,
                    candidates,
                },
            });
        }
    }

    /// Polls any in-flight background trie hash for an active `PrefixPin`, submitting the resolved
    /// `Attach`/`Pin`/`Load` buffer-pool requests as soon as hashing finishes.
    pub(super) fn poll_prefix_pin_hashing(&mut self) {
        let ready = match self.handoff.prefix_pin.as_ref().map(|p| &p.phase) {
            Some(PrefixPinPhase::Hashing { rx, .. }) => match rx.try_recv() {
                Ok(chains) => Some(Ok(chains)),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => Some(Err(())),
            },
            _ => None,
        };
        let Some(result) = ready else {
            return;
        };
        let Some(pin) = self.handoff.prefix_pin.take() else {
            return;
        };
        let PrefixPin {
            reply,
            phase:
                PrefixPinPhase::Hashing {
                    computation,
                    decls,
                    candidates,
                    ..
                },
        } = pin
        else {
            return;
        };
        match result {
            Ok(chains) => {
                self.submit_prefix_pins(reply, computation, decls, candidates, chains);
            }
            Err(()) => {
                let _ = reply.send(Vec::new());
            }
        }
    }

    /// Resolves resident device/host blocks for each hashed candidate prefix and submits helper
    /// owner `Attach` + `Pin`/`Load` operations to the buffer pool.
    fn submit_prefix_pins(
        &mut self,
        reply: Sender<Vec<PinnedSharedPrefix>>,
        computation: hlse_core::key::Key,
        decls: Vec<ContextDecl>,
        candidates: Vec<CandidatePrefix>,
        chains: Vec<Option<Chained>>,
    ) {
        let current_computation = self.serving.contexts().computation();
        let (computation, decls, chains) =
            if current_computation == computation && chains.len() == candidates.len() {
                (computation, decls, chains)
            } else {
                // Computation identity changed while hashing in the background: recompute
                // incrementally under the current identity so every resolved key matches the
                // catalogue.
                let decls = self.serving.contexts().decls().to_vec();
                let hash_items: Vec<(Vec<u8>, Vec<u32>)> = candidates
                    .iter()
                    .map(|candidate| {
                        let salt = crate::scheduler::serving::isolation_salt(
                            candidate.isolation_key,
                            candidate.adapter,
                        );
                        (salt, candidate.prompt_prefix.clone())
                    })
                    .collect();
                let chains = hash_prefix_trie(
                    &hash_items,
                    self.arenas.block_size,
                    current_computation,
                    &decls,
                );
                (current_computation, decls, chains)
            };

        let mut covered_by_home: HashMap<usize, HashSet<(u8, hlse_core::key::Key)>> =
            HashMap::new();
        let mut owners: HashMap<OwnerId, PinningOwner> = HashMap::new();

        for (candidate, chained) in candidates.into_iter().zip(chains) {
            let home = candidate.home;
            if self
                .groups
                .get(home)
                .is_none_or(|g| self.group_slot_demand(home) >= g.capacity.slots)
            {
                tracing::info!(
                    scheduler = self.policy.index,
                    home,
                    candidate_blocks = candidate.blocks,
                    "predecessor cross-layout prefix pin skipped candidate: group slots full"
                );
                continue;
            }
            let Some(chained) = chained else {
                continue;
            };

            let covered = covered_by_home.entry(home).or_default();

            // Select the deepest block depth `k <= candidate.blocks` where EVERY required block
            // (appended ranges + overwritten boundary snapshot) exists in either device or host
            // tier on this predecessor, emitting only delta blocks not already covered by a
            // higher-priority trie branch on `home`.
            let Some(ResidentPrefixOps {
                blocks,
                pin_ops,
                load_ops,
                tables,
                covered: new_covered,
            }) = self.resolve_resident_prefix_ops(
                &chained,
                home,
                (&decls, computation, candidate.blocks),
                covered,
            )
            else {
                tracing::info!(
                    scheduler = self.policy.index,
                    home,
                    candidate_blocks = candidate.blocks,
                    holders = candidate.holders,
                    shared_blocks = self.serving.contexts().shared_blocks(home).len(),
                    tier_blocks = self.serving.contexts().tier_blocks().len(),
                    "predecessor cross-layout prefix pin skipped candidate: required blocks or \
                     overwritten snapshot unavailable or already covered"
                );
                continue;
            };
            covered.extend(new_covered);

            let max_after = decls.iter().map(|d| d.after).max().unwrap_or(0);
            let trimmed_len = blocks
                .saturating_mul(self.arenas.block_size)
                .saturating_add(max_after)
                .min(candidate.prompt_prefix.len());
            let prompt_prefix = candidate.prompt_prefix[..trimmed_len].to_vec();

            let owner = self.alloc_owner();
            let group = self.groups[home].id();
            self.groups[home].held += 1;
            self.pair.submit(runtime::Request::Attach { owner, group });

            let mut pending_ops = 0usize;
            for (class, at, keys) in pin_ops {
                let pin_chunk = self.pair.max_pin_keys(class);
                for (chunk_idx, chunk) in keys.chunks(pin_chunk).enumerate() {
                    let chunk_at = at.saturating_add((chunk_idx * pin_chunk) as u32);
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
                    covered_owners: candidate.covered_owners,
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
            phase: PrefixPinPhase::Pinning {
                owners,
                load_copies: HashMap::new(),
            },
        };
        if pin.is_done() {
            self.finish_prefix_pin(pin);
        } else {
            self.handoff.prefix_pin = Some(pin);
        }
    }

    /// Detaches temporary predecessor helper owners previously returned by
    /// `Message::PinSharedPrefixes`.
    pub(in crate::scheduler) fn unpin_shared_prefixes(&mut self, owners: Vec<OwnerId>) {
        for owner in owners {
            let home = self
                .pair
                .group_of(owner)
                .and_then(|group| self.group_index(group));
            if let Some(home) = home {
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
        }
    }

    /// Handles a completion targeting an active `PrefixPin` helper owner on the predecessor.
    pub(super) fn handle_prefix_pin_completion(
        &mut self,
        number: runtime::RequestId,
        request: Option<&runtime::Request>,
        completion: &Completion,
    ) -> bool {
        let Some(pin) = self.handoff.prefix_pin.as_mut() else {
            return false;
        };
        let PrefixPinPhase::Pinning {
            owners,
            load_copies,
        } = &mut pin.phase
        else {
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
            ) if owners.contains_key(owner) => {
                if let Some(state) = owners.get_mut(owner) {
                    if blocks.len() < keys.len() {
                        tracing::info!(
                            scheduler = self.policy.index,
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
            ) if owners.contains_key(owner) => {
                tracing::info!(
                    scheduler = self.policy.index,
                    owner = owner.0,
                    class,
                    at,
                    ?other,
                    "predecessor cross-layout prefix pin failed; dropping prefix"
                );
                if let Some(state) = owners.get_mut(owner) {
                    state.failed = true;
                    state.pending_ops = state.pending_ops.saturating_sub(1);
                }
                true
            }
            (Some(runtime::Request::Load { owner, .. }), Completion::Copy { group, .. })
                if owners.contains_key(owner) =>
            {
                load_copies.insert(number.0, *owner);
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
            ) if owners.contains_key(owner) => {
                follow_up_pin = Some((*owner, *class, *at, keys.clone()));
                true
            }
            (
                Some(runtime::Request::Load {
                    owner, class, at, ..
                }),
                other,
            ) if owners.contains_key(owner) => {
                tracing::info!(
                    scheduler = self.policy.index,
                    owner = owner.0,
                    class,
                    at,
                    ?other,
                    "predecessor cross-layout prefix host load failed; dropping prefix"
                );
                if let Some(state) = owners.get_mut(owner) {
                    state.failed = true;
                    state.pending_ops = state.pending_ops.saturating_sub(1);
                }
                true
            }
            (Some(runtime::Request::Finish { copy, .. }), completion)
                if load_copies.contains_key(&copy.0) =>
            {
                if let Some(owner) = load_copies.remove(&copy.0)
                    && let Some(state) = owners.get_mut(&owner)
                {
                    if !matches!(completion, Completion::Loaded | Completion::Duplicate) {
                        tracing::info!(
                            scheduler = self.policy.index,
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
            self.control
                .take(hlse_core::serving::ControlInput::MarkCarrier {
                    group: u32::from(group.0),
                    urgent: true,
                });
        }
        if let Some((owner, class, at, keys)) = follow_up_pin {
            self.pair.submit(runtime::Request::Pin {
                owner,
                class,
                at,
                keys,
            });
        }
        if self
            .handoff
            .prefix_pin
            .as_ref()
            .is_some_and(PrefixPin::is_done)
            && let Some(pin) = self.handoff.prefix_pin.take()
        {
            self.finish_prefix_pin(pin);
        }
        true
    }

    /// Completes a predecessor `PrefixPin`, detaching any failed helper owners and replying with
    /// all verified [`PinnedSharedPrefix`] descriptors.
    fn finish_prefix_pin(&mut self, pin: PrefixPin) {
        let PrefixPinPhase::Pinning { owners, .. } = pin.phase else {
            let _ = pin.reply.send(Vec::new());
            return;
        };
        let decls = self.serving.contexts().decls().to_vec();
        let mut ready = Vec::new();
        let mut ready_owners = Vec::new();
        // Emit pinned prefixes in monotonic `OwnerId` order (matching candidate priority:
        // shared internal branches first, then active request leaves) so target seeding
        // imports shared trunks first deterministically if slots or capacity tighten.
        let mut ordered: Vec<PinningOwner> = owners.into_values().collect();
        ordered.sort_by_key(|state| state.owner.0);
        for state in ordered {
            if state.failed {
                self.control
                    .take(hlse_core::serving::ControlInput::StartDetach {
                        owner: state.owner.0,
                        home: state.home,
                    });
                self.pair.submit(runtime::Request::Detach {
                    owner: state.owner,
                    after: Vec::new(),
                });
                continue;
            }
            ready_owners.push((state.owner, state.home));
            ready.push(PinnedSharedPrefix {
                pred_session: self.handoff.session,
                pred_owner: state.owner,
                pred_lend_root: state.pred_lend_root,
                pred_numerics: self.policy.numerics,
                block_size: self.arenas.block_size,
                contexts: self.arenas.contexts.clone(),
                overwritten: self.arenas.overwritten.clone(),
                decls: decls.clone(),
                prompt_prefix: state.prompt_prefix,
                isolation_key: state.isolation_key,
                adapter: state.adapter,
                blocks: state.blocks,
                tables: state.tables,
                covered_owners: state
                    .covered_owners
                    .into_iter()
                    .map(|owner| (self.handoff.session, owner))
                    .collect(),
            });
        }
        // If the orchestrator already timed out and dropped `reply`, detach every pinned helper
        // owner immediately so no predecessor `groups[home].held` slot or buffer-pool pin leaks.
        if pin.reply.send(ready).is_err() {
            for (owner, home) in ready_owners {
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
        }
    }

    pub(super) fn abort_prefix_pin(&mut self, pin: PrefixPin) {
        if let PrefixPinPhase::Pinning { owners, .. } = pin.phase {
            for (_, state) in owners {
                self.control
                    .take(hlse_core::serving::ControlInput::StartDetach {
                        owner: state.owner.0,
                        home: state.home,
                    });
                self.pair.submit(runtime::Request::Detach {
                    owner: state.owner,
                    after: Vec::new(),
                });
            }
        }
        let _ = pin.reply.send(Vec::new());
    }

    /// Extracts deduplicated prefix-trie nodes from active running requests on this predecessor
    /// scheduler, ranked by `(holders >= 2, holders * blocks, blocks)`. Actual helper-owner
    /// attachment is bounded per group by free device owner slots (`capacity.slots - held`).
    ///
    /// Within each `(home, isolation_key, adapter)` partition, prompts are sorted lexicographically
    /// so every maximal multi-request internal branch in the trie appears as an adjacent pair's LCP
    /// (`adj_aligned[i]`) over a contiguous slice `[lo..=hi]`. In addition to every shared internal
    /// branch (preserving shared `overwritten` boundary snapshots for all lanes), each active
    /// request whose prompt extends deeper than its deepest shared ancestor also emits a leaf
    /// candidate (`holders = 1`) whenever it either extends a shared branch (`shared_depth > 0`)
    /// or already hit the prefix cache on admission (`cached_aligned >= block_size`); predecessor-
    /// side delta deduplication (`covered_by_home`) then pins/imports only the uncovered suffix
    /// blocks and leaf `overwritten` snapshot without duplicating unshared zero-hit prompts across
    /// every successor replica.
    fn extract_candidate_prefixes(&self) -> Vec<CandidatePrefix> {
        let block_size = self.arenas.block_size;
        let max_after = self
            .serving
            .contexts()
            .decls()
            .iter()
            .map(|d| d.after)
            .max()
            .unwrap_or(0);

        type PrefixPartitionKey = (usize, Option<u64>, u32);
        let mut partitions: BTreeMap<PrefixPartitionKey, Vec<&crate::scheduler::entry::Entry>> =
            BTreeMap::new();
        for (id, entry) in &self.requests {
            if entry.delivery.warm_up
                || entry.delivery.ended
                || entry.media.is_some()
                || !entry.images.is_empty()
            {
                continue;
            }
            if entry.prompt.len() < block_size.saturating_add(max_after) {
                continue;
            }
            let Some(&home) = self.requests.homes.get(id) else {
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
                let covered_owners: Vec<OwnerId> = entries[lo..=hi]
                    .iter()
                    .filter_map(|e| e.owner.map(|(owner, _)| owner))
                    .collect();
                candidates.push(CandidatePrefix {
                    home,
                    prompt_prefix: rep[..slice_len].to_vec(),
                    isolation_key,
                    adapter,
                    blocks,
                    holders,
                    score,
                    covered_owners,
                });
            }

            // Active request prompt leaves extending past their deepest shared internal branch,
            // gated on demonstrated prefix reuse: emit a single-holder leaf only when it either
            // extends a multi-request shared prefix (`shared_depth > 0`) or already hit the prefix
            // cache on admission (`cached_aligned >= block_size`). Completely unshared, never-hit
            // prompts (`shared_depth == 0 && cached_aligned < block_size`) are already migrated
            // directly to their single target replica via pre-copy + handoff; broadcasting them to
            // every successor DP replica wastes `kv_rw` quota and triggers `Shortage` on zero-hit
            // workloads. When a qualifying request writes to the prefix cache, its full
            // block-aligned prompt may already be committed even if `entry.binding.cached`
            // recorded a shallower admission hit; `resolve_resident_prefix_ops` verifies exact
            // residency in `shared_set`/`tier_set`.
            for (idx, entry) in entries.iter().enumerate() {
                let left = idx.checked_sub(1).map_or(0, |prev| adj_aligned[prev]);
                let right = adj_aligned.get(idx).copied().unwrap_or(0);
                let shared_depth = left.max(right);
                let max_prompt =
                    entry.prompt.len().saturating_sub(max_after) / block_size * block_size;
                let cached_aligned = (entry.binding.cached as usize) / block_size * block_size;
                if shared_depth == 0 && cached_aligned < block_size {
                    continue;
                }
                let depth = if entry.binding.writes {
                    max_prompt
                } else {
                    cached_aligned.min(max_prompt)
                };
                if depth <= shared_depth || depth < block_size {
                    continue;
                }
                let blocks = depth / block_size;
                let slice_len = depth.saturating_add(max_after);
                if entry.prompt.len() < slice_len {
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
                    covered_owners: entry.owner.map(|(owner, _)| owner).into_iter().collect(),
                });
            }
        }

        candidates.sort_by(|a, b| {
            (b.holders >= 2)
                .cmp(&(a.holders >= 2))
                .then_with(|| b.score.cmp(&a.score))
                .then_with(|| b.blocks.cmp(&a.blocks))
        });
        candidates
    }

    /// Resolves the deepest usable block depth `k <= max_blocks` for `chained` whose required
    /// appended blocks and overwritten boundary snapshot(s) are all present on `home`'s device
    /// catalogue (`Request::Pin`) or host tier (`Request::Load`), omitting any `(class, digest)`
    /// block already queued by a higher-priority candidate in `covered`.
    fn resolve_resident_prefix_ops(
        &self,
        chained: &Chained,
        home: usize,
        (decls, computation, max_blocks): (&[ContextDecl], hlse_core::key::Key, usize),
        covered: &HashSet<(u8, hlse_core::key::Key)>,
    ) -> Option<ResidentPrefixOps> {
        let contexts = self.serving.contexts();
        let block_digests = chained.block_digests();
        let has_overwritten = !self.arenas.overwritten.is_empty();

        // Walk down from `max_blocks` to find the deepest boundary where every overwritten context
        // has a resident (device or host) snapshot. For attention-only models (`!has_overwritten`),
        // `k = max_blocks` directly.
        let mut depth = max_blocks;
        while depth > 0 {
            let mut snapshots_ok = true;
            if has_overwritten {
                for (ctx, &class) in self.arenas.contexts.iter().enumerate() {
                    if !self.arenas.overwritten.contains(&class) {
                        continue;
                    }
                    let Some(snap) = chained.snapshot_digest(computation, ctx, depth) else {
                        snapshots_ok = false;
                        break;
                    };
                    let in_device = contexts.shared_entry(home, &snap).is_some();
                    let in_host = contexts.has_tier_block(&snap)
                        && (self.tier.hosted.contains(&class)
                            || self.tier.switch_hosted.contains(&class));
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
            // device or loadable from host tier, emitting only uncovered delta blocks/runs.
            let mut pin_ops: Vec<(u8, u32, Vec<Key>)> = Vec::new();
            let mut load_ops: Vec<(u8, u32, Key)> = Vec::new();
            let mut tables: Vec<(u8, u32, u32)> = Vec::new();
            let mut new_covered: Vec<(u8, hlse_core::key::Key)> = Vec::new();
            let mut all_ok = true;

            for (ctx, &class) in self.arenas.contexts.iter().enumerate() {
                let Some(decl) = decls.get(ctx) else {
                    all_ok = false;
                    break;
                };
                if self.arenas.overwritten.contains(&class) {
                    let Some(snap) = chained.snapshot_digest(computation, ctx, depth) else {
                        all_ok = false;
                        break;
                    };
                    let in_device = contexts.shared_entry(home, &snap).is_some();
                    let in_host = !in_device
                        && contexts.has_tier_block(&snap)
                        && (self.tier.hosted.contains(&class)
                            || self.tier.switch_hosted.contains(&class));
                    if !in_device && !in_host {
                        all_ok = false;
                        break;
                    }
                    if covered.contains(&(class, snap)) {
                        continue;
                    }
                    let at = u32::try_from(depth).ok()?;
                    let key = Key(snap.0);
                    if in_device {
                        pin_ops.push((class, at, vec![key]));
                    } else {
                        load_ops.push((class, at, key));
                    }
                    tables.push((class, at, 1));
                    new_covered.push((class, snap));
                    continue;
                }

                let Some(digests) = block_digests.get(ctx) else {
                    all_ok = false;
                    break;
                };
                let (start, end) =
                    appended_block_range(decl, digests.len(), depth, self.arenas.block_size);
                if end <= start {
                    all_ok = false;
                    break;
                }
                let host_allowed =
                    self.tier.hosted.contains(&class) || self.tier.switch_hosted.contains(&class);
                let mut cur_pin_start: Option<u32> = None;
                let mut cur_pin_keys: Vec<Key> = Vec::new();
                let mut cur_table: Option<(u32, u32)> = None;
                for (pos, digest) in digests.iter().enumerate().take(end).skip(start) {
                    let at = u32::try_from(pos).ok()?;
                    let in_device = contexts.shared_entry(home, digest).is_some();
                    let in_host = !in_device && host_allowed && contexts.has_tier_block(digest);
                    if !in_device && !in_host {
                        all_ok = false;
                        break;
                    }
                    if covered.contains(&(class, *digest)) {
                        if let Some(pin_start) = cur_pin_start.take() {
                            pin_ops.push((class, pin_start, std::mem::take(&mut cur_pin_keys)));
                        }
                        if let Some((table_start, count)) = cur_table.take() {
                            tables.push((class, table_start, count));
                        }
                        continue;
                    }
                    match &mut cur_table {
                        Some((_, count)) => *count = count.saturating_add(1),
                        None => cur_table = Some((at, 1)),
                    }
                    if in_device {
                        if cur_pin_start.is_none() {
                            cur_pin_start = Some(at);
                        }
                        cur_pin_keys.push(Key(digest.0));
                    } else {
                        if let Some(pin_start) = cur_pin_start.take() {
                            pin_ops.push((class, pin_start, std::mem::take(&mut cur_pin_keys)));
                        }
                        load_ops.push((class, at, Key(digest.0)));
                    }
                    new_covered.push((class, *digest));
                }
                if !all_ok {
                    break;
                }
                if let Some(pin_start) = cur_pin_start {
                    pin_ops.push((class, pin_start, cur_pin_keys));
                }
                if let Some((table_start, count)) = cur_table {
                    tables.push((class, table_start, count));
                }
            }

            if all_ok {
                if tables.is_empty() {
                    // Every block and boundary snapshot at the deepest resident depth is already
                    // queued by a higher-priority trie branch; shallower depths are subsets of it.
                    return None;
                }
                return Some(ResidentPrefixOps {
                    blocks: depth,
                    pin_ops,
                    load_ops,
                    tables,
                    covered: new_covered,
                });
            }
            depth -= 1;
        }
        None
    }
}
