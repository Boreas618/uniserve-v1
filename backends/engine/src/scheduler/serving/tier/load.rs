//! Host-tier prefix loading and tail-copy completion.

use std::collections::{HashMap, HashSet};

use hlse_core::Machine as _;
use hlse_core::contexts::{Chained, Kind, passes, prefix_hit_depth};
use hlse_core::serving::{Load, Prefetch};
use proto::request::RequestId;
use storage::Key;
use storage::runtime::{self, Completion, OwnerId};

use crate::scheduler::Scheduler;
use crate::scheduler::serving::admit::isolation_salt;
use crate::scheduler::serving::{Loading, Places, Prefetching};

impl Scheduler {
    /// `Load`: the host tier's blocks a waiting request's start reaches are copied into its
    /// owner's pages at their positions, a `Load` per block; once every one is answered the
    /// machine learns the identities of those loaded (`Load::loaded`) and admits the request,
    /// whose map finds those positions filled. The load waits its turn behind the loads the
    /// machine gave before it ([`Scheduler::start_loads`]).
    pub(in crate::scheduler::serving) fn load(&mut self, load: Load) {
        self.tier.loads_waiting.push_back(load);
        self.start_loads();
    }

    /// Starts the waiting loads in the machine's order while the next one's group has room for
    /// its request's record ([`Scheduler::spare_positions`]), or holds no running request and
    /// no load under way; the first that does not start waits, and those behind it with it, as
    /// preempted requests resume ([`Scheduler::readmit`]).
    ///
    /// A request waiting for its loads holds the pages placed for them while it is no running
    /// request. Loads started side by side into room for one of them would each hold part of
    /// it, and a load that finds a running request holding the room would take it from a
    /// request that runs. So a load starts only into the room its group's running requests and
    /// loads under way do not still need; a load short of room anyway (a running request grew
    /// into it) gives way to its group's shortage in the schedule's order like a running request
    /// ([`Scheduler::relieve`]).
    pub(in crate::scheduler) fn start_loads(&mut self) {
        // Track blocked groups so a full/short group preserves per-group FIFO load order without
        // head-of-line blocking loads queued for other groups with spare room.
        let mut blocked_groups = HashSet::new();
        let mut index = 0;
        while index < self.tier.loads_waiting.len() {
            let id = self.tier.loads_waiting[index].request();
            let owner = self
                .requests
                .get(&id)
                .and_then(|entry| entry.owner)
                .map(|(owner, _)| owner);
            let home = self.requests.homes.get(&id).copied();
            let (Some(owner), Some(home)) = (owner, home) else {
                // The request has no owner to load into: nothing is loaded.
                let Some(load) = self.tier.loads_waiting.remove(index) else {
                    break;
                };
                self.take(load.loaded(Vec::new()));
                self.perform();
                continue;
            };
            if blocked_groups.contains(&home) {
                index += 1;
                continue;
            }
            // No load starts in a step whose decision found its group short.
            if self.control.has_shortage(home) {
                blocked_groups.insert(home);
                index += 1;
                continue;
            }
            let busy = self.loading_in(home).next().is_some()
                || self.requests.homes.iter().any(|(&request, group)| {
                    *group == home && self.serving.view(request).is_some()
                });
            if busy {
                let spare = match self.spare_positions(home) {
                    Ok(positions) => positions,
                    Err(error) => {
                        self.fail(error);
                        return;
                    }
                };
                if spare < self.waiting_record(id) {
                    blocked_groups.insert(home);
                    index += 1;
                    continue;
                }
            }
            let Some(load) = self.tier.loads_waiting.remove(index) else {
                break;
            };
            self.begin_load(load, owner);
        }
        self.start_prefetches();
    }

    /// `Prefetch`: speculatively loads host-tier blocks into a group's shared device cache using a
    /// temporary helper owner, detached once every block is answered ([`Self::start_prefetches`]).
    pub(in crate::scheduler::serving) fn prefetch(&mut self, prefetch: Prefetch) {
        if self.control.is_draining() || self.control.is_stopped() {
            self.take(prefetch.loaded(Vec::new()));
            self.perform();
            return;
        }
        self.tier.prefetches_waiting.push_back(prefetch);
        self.start_prefetches();
    }

    /// Whether `owner` is a temporary helper owner carrying an active speculative [`Prefetch`].
    pub(in crate::scheduler::serving) fn is_prefetch_owner(&self, owner: OwnerId) -> bool {
        self.tier
            .prefetching
            .iter()
            .any(|prefetching| prefetching.owner == owner)
    }

    /// Cancels all queued speculative prefetches (e.g. when a drain begins), returning empty
    /// [`Prefetch::loaded`] answers to `Serving` so no machine token leaks.
    pub(in crate::scheduler) fn abort_waiting_prefetches(&mut self) {
        while let Some(prefetch) = self.tier.prefetches_waiting.pop_front() {
            self.take(prefetch.loaded(Vec::new()));
        }
        self.perform();
    }

    /// Starts queued speculative prefetches in FIFO order per group whenever the target group has
    /// no active shortage, a free open slot for the temporary helper owner, and spare device room
    /// (or no active running requests/loads).
    fn start_prefetches(&mut self) {
        if self.tier.prefetches_waiting.is_empty() {
            return;
        }
        if self.control.is_draining() || self.control.is_stopped() {
            self.abort_waiting_prefetches();
            return;
        }
        let mut blocked_groups = HashSet::new();
        let mut index = 0;
        while index < self.tier.prefetches_waiting.len() {
            let group =
                usize::try_from(self.tier.prefetches_waiting[index].group()).unwrap_or(usize::MAX);
            if group >= self.groups.len() {
                let Some(prefetch) = self.tier.prefetches_waiting.remove(index) else {
                    break;
                };
                self.take(prefetch.loaded(Vec::new()));
                self.perform();
                continue;
            }
            if blocked_groups.contains(&group) {
                index += 1;
                continue;
            }
            if self.control.has_shortage(group)
                || self.groups[group].held >= self.groups[group].open_slots()
                || self.tier.prefetching.iter().any(|p| p.group == group)
            {
                blocked_groups.insert(group);
                index += 1;
                continue;
            }
            let busy =
                self.loading_in(group).next().is_some()
                    || self.requests.homes.iter().any(|(&request, home)| {
                        *home == group && self.serving.view(request).is_some()
                    });
            if busy {
                let needed = self.tier.prefetches_waiting[index]
                    .digests()
                    .len()
                    .saturating_mul(self.arenas.block_size.max(1));
                let spare = match self.spare_positions(group) {
                    Ok(positions) => positions,
                    Err(error) => {
                        self.fail(error);
                        return;
                    }
                };
                if spare < needed {
                    blocked_groups.insert(group);
                    index += 1;
                    continue;
                }
            }
            let Some(prefetch) = self.tier.prefetches_waiting.remove(index) else {
                break;
            };
            self.begin_prefetch(prefetch, group);
        }
    }

    /// Attaches a temporary helper owner on `group` and submits `Request::Load` for the leading
    /// prefix of `prefetch.digests()` whose context classes currently have an attached host tier.
    fn begin_prefetch(&mut self, prefetch: Prefetch, group: usize) {
        let wanted: HashSet<hlse_core::key::Key> = prefetch.digests().iter().copied().collect();
        let mut ctx_by_digest: HashMap<hlse_core::key::Key, usize> =
            HashMap::with_capacity(wanted.len());
        for (digest, shared) in self.serving.contexts().tier_blocks() {
            if wanted.contains(&digest) {
                ctx_by_digest.insert(digest, shared.ctx);
            }
        }
        let mut next_index_by_class: HashMap<u8, usize> = HashMap::new();
        let mut blocks = Vec::new();
        for digest in prefetch.digests() {
            let Some(&ctx) = ctx_by_digest.get(digest) else {
                // `Prefetch::loaded` binds identities strictly to the leading prefix of digests;
                // stop at the first digest absent from the host tier.
                break;
            };
            let Some(&class) = self.arenas.contexts.get(ctx) else {
                break;
            };
            if !self.tier.has_host_class(class) {
                break;
            }
            let next_idx = next_index_by_class.entry(class).or_insert(0);
            let at = self.position(class, *next_idx);
            *next_idx = next_idx.saturating_add(1);
            blocks.push((class, at, Key(digest.0), None));
        }
        if blocks.is_empty() {
            self.take(prefetch.loaded(Vec::new()));
            self.perform();
            return;
        }
        let owner = self.exec.alloc_owner();
        let group_id = self.groups[group].id();
        self.groups[group].held += 1;
        self.pair.submit(runtime::Request::Attach {
            owner,
            group: group_id,
        });
        for &(class, at, key, _) in &blocks {
            self.pair.submit(runtime::Request::Load {
                owner,
                class,
                at,
                keys: vec![key],
            });
        }
        self.tier.prefetching.push(Prefetching {
            prefetch,
            owner,
            group,
            blocks,
            unfilled: Vec::new(),
            started: self.clock.now(),
        });
    }

    /// Handles a failed `Request::Attach` for a temporary speculative prefetch helper owner:
    /// unwinds `held` without submitting a doomed `Detach` and answers `Prefetch::loaded([])`.
    pub(in crate::scheduler::serving) fn prefetch_attach_failed(
        &mut self,
        owner: OwnerId,
        home: Option<usize>,
    ) -> bool {
        let Some(pos) = self
            .tier
            .prefetching
            .iter()
            .position(|prefetching| prefetching.owner == owner)
        else {
            return false;
        };
        let prefetching = self.tier.prefetching.remove(pos);
        self.unwind_held(home.or(Some(prefetching.group)));
        self.take(prefetching.prefetch.loaded(Vec::new()));
        self.perform();
        self.try_finish_detach_host();
        self.respond_to_drain();
        true
    }

    /// Completes the speculative [`Prefetching`] at `position`: detaches its helper owner (leaving
    /// loaded shared blocks cached on the group's device), evicts any stray blocks past the first
    /// failure, reports the loaded leading prefix to `Serving`, and wakes waiting loads/drains.
    fn finish_prefetch(&mut self, position: usize) {
        let prefetching = self.tier.prefetching.remove(position);
        let mut ids = Vec::new();
        let mut on_device = Vec::new();
        let mut stray = Vec::new();
        let mut loaded_blocks = 0usize;
        let mut loaded_bytes = 0u64;
        // Past the first block not loaded, `Prefetch::loaded` learns none.
        let mut past = false;
        for (index, (class, _at, key, ok)) in prefetching.blocks.iter().enumerate() {
            let held = !prefetching.unfilled.contains(&index);
            match (*ok == Some(true), past) {
                (true, false) => {
                    ids.push(self.blocks.catalogue.identity(*key, *class));
                    on_device.push(*key);
                    if held {
                        self.tier.unfilled_loaded.remove(key);
                        loaded_blocks += 1;
                        loaded_bytes = loaded_bytes.saturating_add(self.class_block_bytes(*class));
                    } else {
                        self.tier.unfilled_loaded.insert(*key);
                    }
                }
                (true, true) if held => stray.push(*key),
                (true, true) => {}
                (false, _) => past = true,
            }
        }
        // Detach the temporary helper owner first so `BufferPool` unpins its references (keeping
        // every shared block cached in the group) before any stray `Evict` runs behind the detach.
        self.control
            .take(hlse_core::serving::ControlInput::StartDetach {
                owner: prefetching.owner.0,
                home: prefetching.group,
            });
        self.pair.submit(runtime::Request::Detach {
            owner: prefetching.owner,
            after: Vec::new(),
        });
        self.submit_evicts(stray);

        if loaded_blocks > 0 {
            let load_ms = self
                .clock
                .now()
                .saturating_duration_since(prefetching.started)
                .as_secs_f64()
                * 1e3;
            tracing::info!(
                phase = "prefetch",
                scheduler = self.policy.index,
                group = prefetching.group,
                blocks = loaded_blocks,
                bytes = loaded_bytes,
                load_ms,
                "prefetched cached KV blocks from host tier"
            );
        }

        self.note_cache_blocks(&ids);
        self.take(prefetching.prefetch.loaded(ids.clone()));
        self.sync_catalogue_held_ids(&ids);
        self.perform();
        self.leave_closed_host(on_device);
        self.start_loads();
        self.try_finish_detach_host();
        self.respond_to_drain();
    }

    /// Asks the pool for every block of `load` into `owner`'s pages.
    fn begin_load(&mut self, load: Load, owner: OwnerId) {
        let mut blocks = Vec::new();
        for (context, index, digest) in load.blocks() {
            let Some(&class) = self.arenas.contexts.get(*context) else {
                continue;
            };
            // Never ask the buffer pool to load from a class whose temporary host tier was
            // already detached.
            if !self.tier.has_host_class(class) {
                continue;
            }
            let at = self.position(class, *index);
            let key = Key(digest.0);
            self.pair.submit(runtime::Request::Load {
                owner,
                class,
                at,
                keys: vec![key],
            });
            blocks.push((class, at, key, None));
        }
        if blocks.is_empty() {
            self.take(load.loaded(Vec::new()));
            self.perform();
            return;
        }
        let id = load.request();
        let group = usize::try_from(load.group())
            .ok()
            .filter(|&g| g < self.groups.len())
            .or_else(|| self.requests.homes.get(&id).copied())
            .unwrap_or(0);
        let (protected_keys, protected_by_ctx) = self.loading_resident_prefix(group, id);
        for key in &protected_keys {
            if let Some(block_id) = self.blocks.catalogue.id_of(key) {
                self.blocks.catalogue.reused(block_id);
            }
            self.blocks.catalogue.protect_for_load(key);
        }
        self.tier.loading.push(Loading {
            load,
            owner,
            group,
            blocks,
            short: Vec::new(),
            yielding: false,
            unfilled: Vec::new(),
            protected_keys,
            protected_by_ctx,
            started: self.clock.now(),
        });
    }

    /// Computes every resident shared block in `group` that waiting request `id` relies on
    /// alongside its host-tier `Load` to reach its target prefix-hit depth on admission.
    ///
    /// Uses the exact reachability rule ([`prefix_hit_depth`] + [`passes`]) shared with
    /// [`hlse_core::contexts::Contexts::tier_hits`], covering unbounded `Append`, sliding-window
    /// `Append`, and `Overwrite` snapshot contexts uniformly.
    fn loading_resident_prefix(
        &self,
        group: usize,
        id: RequestId,
    ) -> (HashSet<Key>, Vec<(usize, Key)>) {
        let mut keys = HashSet::new();
        let mut by_ctx = Vec::new();
        let (Some(slot), Some(entry)) = (self.serving.slot(id), self.requests.get(&id)) else {
            return (keys, by_ctx);
        };
        let contexts = self.serving.contexts();
        let Some(req) = contexts.requests().get(slot) else {
            return (keys, by_ctx);
        };
        let b = contexts.block_size();
        let decls = contexts.decls();
        let computation = contexts.computation();
        let len = req.rec.len();
        if len == 0 || b == 0 || decls.is_empty() {
            return (keys, by_ctx);
        }
        let depths = (len - 1) / b + 1;
        if depths <= 1 {
            return (keys, by_ctx);
        }
        let Some(chained) = Chained::new(
            isolation_salt(entry.input.cache.isolation_key, entry.input.adapter),
            req.rec.clone(),
            req.inputs.clone(),
            b,
            computation,
            decls,
        ) else {
            return (keys, by_ctx);
        };

        let mut present: Vec<Vec<bool>> = Vec::with_capacity(decls.len());
        for (c, decl) in decls.iter().enumerate() {
            if matches!(decl.kind, Kind::Append) {
                let mut row = Vec::with_capacity(depths - 1);
                for k in 0..(depths - 1) {
                    let found = chained.block_digests()[c].get(k).is_some_and(|d| {
                        contexts.shared_entry(group, d).is_some() || contexts.has_tier_block(d)
                    });
                    row.push(found);
                }
                present.push(row);
            } else {
                let mut row = Vec::with_capacity(depths);
                row.push(true);
                for j in 1..depths {
                    let found = chained.snapshot_digest(computation, c, j).is_some_and(|d| {
                        contexts.shared_entry(group, &d).is_some() || contexts.has_tier_block(&d)
                    });
                    row.push(found);
                }
                present.push(row);
            }
        }
        let depth = prefix_hit_depth(decls, b, len, &present);
        let target = depth / b;
        if target == 0 {
            return (keys, by_ctx);
        }

        for (c, decl) in decls.iter().enumerate() {
            if matches!(decl.kind, Kind::Append) {
                for k in 0..target {
                    if passes(Some(k), depth, decl.window, b) {
                        continue;
                    }
                    if let Some(d) = chained.block_digests()[c].get(k)
                        && contexts.shared_entry(group, d).is_some()
                    {
                        let key = Key(d.0);
                        if keys.insert(key) {
                            by_ctx.push((c, key));
                        }
                    }
                }
            } else if let Some(d) = chained.snapshot_digest(computation, c, target)
                && contexts.shared_entry(group, &d).is_some()
            {
                let key = Key(d.0);
                if keys.insert(key) {
                    by_ctx.push((c, key));
                }
            }
        }
        (keys, by_ctx)
    }

    /// Exact count of named unheld shared blocks in `(group, ctx)` eligible for cache eviction or
    /// host demotion, excluding blocks currently covered by in-flight host-tier demotions
    /// (`eviction_demotes` / `storing.store.demotes()`) and resident prefix blocks pinned by
    /// active non-yielding host-tier [`Loading`] operations on `group`.
    pub(in crate::scheduler::serving) fn evictable_unheld_named_count(
        &self,
        group: usize,
        ctx: usize,
    ) -> usize {
        let contexts = self.serving.contexts();
        let base = contexts.unheld_named_count(group, ctx);
        if base == 0 {
            return 0;
        }
        let catalogue_evictable = self
            .arenas
            .contexts
            .get(ctx)
            .map(|&class| self.blocks.catalogue.evictable_len(class));
        if catalogue_evictable == Some(0) {
            return 0;
        }
        let effective_base = if self.groups.len() <= 1 {
            catalogue_evictable.map_or(base, |evictable| base.min(evictable))
        } else {
            base
        };
        if effective_base == 0 || self.tier.loading.is_empty() {
            return effective_base;
        }
        let active_loads: Vec<&Loading> = self
            .tier
            .loading
            .iter()
            .filter(|l| !l.yielding && l.group == group && !l.protected_by_ctx.is_empty())
            .collect();
        if active_loads.is_empty() {
            return effective_base;
        }
        let mut protected = 0usize;
        if active_loads.len() == 1 {
            for &(c, key) in &active_loads[0].protected_by_ctx {
                if c != ctx {
                    continue;
                }
                let core_key = hlse_core::key::Key(key.0);
                if contexts
                    .shared_entry(group, &core_key)
                    .is_some_and(|e| e.id.is_some())
                    && contexts.holder_count(group, &core_key) == 0
                {
                    protected += 1;
                }
            }
        } else {
            let mut seen = HashSet::new();
            for load in active_loads {
                for &(c, key) in &load.protected_by_ctx {
                    if c != ctx || !seen.insert(key) {
                        continue;
                    }
                    let core_key = hlse_core::key::Key(key.0);
                    if contexts
                        .shared_entry(group, &core_key)
                        .is_some_and(|e| e.id.is_some())
                        && contexts.holder_count(group, &core_key) == 0
                    {
                        protected += 1;
                    }
                }
            }
        }
        let unheld_unprotected = base.saturating_sub(protected);
        if self.groups.len() <= 1 {
            catalogue_evictable.map_or(unheld_unprotected, |evictable| {
                unheld_unprotected.min(evictable)
            })
        } else {
            unheld_unprotected
        }
    }

    /// Whether `(group, ctx)` holds at least one named unheld shared block eligible for eviction
    /// or host demotion (excluding active non-yielding host-tier load prefixes).
    pub(in crate::scheduler::serving) fn has_evictable_unheld_named(
        &self,
        group: usize,
        ctx: usize,
    ) -> bool {
        self.evictable_unheld_named_count(group, ctx) > 0
    }

    /// The pool found no room for the pages of `owner`'s block at `(class, at)` that a `Load`
    /// fills. The block waits, unanswered, while the request's group is relieved as for a
    /// prompt's reservation through the load's last block ([`Scheduler::relieve`]: cached
    /// blocks no request holds are reclaimed first, and the group's requests, this one among
    /// them, give way in the schedule's order): a load is the prompt's own positions, whose
    /// pages the request takes either way, and loading every block the host holds keeps what
    /// the request finds cached independent of the device's occupancy. A block of a load that
    /// gives way is not loaded.
    pub(in crate::scheduler::serving) fn load_short(&mut self, owner: OwnerId, class: u8, at: u32) {
        if let Some(position) = self
            .tier
            .prefetching
            .iter()
            .position(|prefetching| prefetching.owner == owner)
        {
            // Speculative prefetches never preempt running requests on device shortage.
            let prefetching = &mut self.tier.prefetching[position];
            if let Some(index) = prefetching
                .blocks
                .iter()
                .position(|block| block.0 == class && block.1 == at && block.3.is_none())
            {
                prefetching.blocks[index].3 = Some(false);
            }
            if prefetching.blocks.iter().all(|block| block.3.is_some()) {
                self.finish_prefetch(position);
            }
            return;
        }
        let Some(position) = self
            .tier
            .loading
            .iter()
            .position(|loading| loading.owner == owner)
        else {
            return;
        };
        let detached = !self.tier.has_host_class(class);
        let loading = &mut self.tier.loading[position];
        let Some(index) = loading
            .blocks
            .iter()
            .position(|block| block.0 == class && block.1 == at && block.3.is_none())
        else {
            return;
        };
        if loading.yielding || detached {
            loading.blocks[index].3 = Some(false);
            if loading.blocks.iter().all(|block| block.3.is_some()) {
                self.finish_load(position);
            }
            return;
        }
        // The load's blocks the pool finds short in one turn are relieved once, for all it
        // lacks: the relief asked for the first frees the room the next ones wait for, until
        // they are asked again ([`Scheduler::load_room`]).
        let relieved = !loading.short.is_empty();
        if !loading.short.contains(&index) {
            loading.short.push(index);
        }
        if relieved {
            return;
        }
        let id = loading.load.request();
        let last = loading
            .blocks
            .iter()
            .map(|block| block.1)
            .max()
            .unwrap_or(at);
        let top = (last as usize + 1).saturating_mul(self.arenas.block_size.max(1));
        let group = self
            .requests
            .get(&id)
            .and_then(|entry| entry.owner)
            .and_then(|(_, group)| self.group_index(group));
        if let Some(group) = group {
            self.relieve(
                id,
                group,
                top,
                Places::default(),
                "short of room for a host load",
            );
        }
    }

    /// Room returned to the pool (an eviction, a release, a detach or an arena's resize): the
    /// blocks whose loads found none are asked again, unless their class's host tier has since
    /// been detached.
    pub(in crate::scheduler) fn load_room(&mut self) {
        let mut loads = Vec::new();
        let mut finished = Vec::new();
        let hosted = &self.tier.hosted;
        let switch_hosted = &self.tier.switch_hosted;
        for (pos, loading) in self.tier.loading.iter_mut().enumerate() {
            for index in std::mem::take(&mut loading.short) {
                let (class, at, key, _) = loading.blocks[index];
                if hosted.contains(&class) || switch_hosted.contains(&class) {
                    loads.push(runtime::Request::Load {
                        owner: loading.owner,
                        class,
                        at,
                        keys: vec![key],
                    });
                } else {
                    loading.blocks[index].3 = Some(false);
                }
            }
            if loading.blocks.iter().all(|block| block.3.is_some()) {
                finished.push(pos);
            }
        }
        for load in loads {
            self.pair.submit(load);
        }
        for pos in finished.into_iter().rev() {
            self.finish_load(pos);
        }
        self.start_loads();
    }

    /// The pool's answer to a block's `Load` of `owner`, at `(class, at)`: loaded (`Some`), the
    /// owner's pages filled with it (`Some(true)`) or the device holding it already
    /// (`Some(false)`), or not loaded (`None`). A `Load` whose blocks are all answered ends
    /// ([`Scheduler::finish_load`]).
    pub(in crate::scheduler::serving) fn loaded(
        &mut self,
        owner: OwnerId,
        class: u8,
        at: u32,
        loaded: Option<bool>,
    ) {
        let ok = loaded.is_some();
        if let Some(position) = self.tier.prefetching.iter().position(|prefetching| {
            prefetching.owner == owner
                && prefetching
                    .blocks
                    .iter()
                    .any(|block| block.0 == class && block.1 == at && block.3.is_none())
        }) {
            let prefetching = &mut self.tier.prefetching[position];
            let touched = if let Some(index) = prefetching
                .blocks
                .iter()
                .position(|block| block.0 == class && block.1 == at && block.3.is_none())
            {
                prefetching.blocks[index].3 = Some(ok);
                if loaded == Some(false) {
                    prefetching.unfilled.push(index);
                }
                ok.then_some(prefetching.blocks[index].2)
            } else {
                None
            };
            let finished = prefetching.blocks.iter().all(|block| block.3.is_some());
            if let Some(key) = touched {
                self.touch_host_lru(key, class);
            }
            if finished {
                self.finish_prefetch(position);
            }
            return;
        }
        let Some(position) = self.tier.loading.iter().position(|loading| {
            loading.owner == owner
                && loading
                    .blocks
                    .iter()
                    .any(|block| block.0 == class && block.1 == at && block.3.is_none())
        }) else {
            return;
        };
        let (touched, all_done) = {
            let loading = &mut self.tier.loading[position];
            let touched = if let Some(index) = loading
                .blocks
                .iter()
                .position(|block| block.0 == class && block.1 == at && block.3.is_none())
            {
                loading.blocks[index].3 = Some(ok);
                if loaded == Some(false) {
                    loading.unfilled.push(index);
                }
                ok.then_some(loading.blocks[index].2)
            } else {
                None
            };
            let all_done = !loading.blocks.iter().any(|block| block.3.is_none());
            (touched, all_done)
        };
        if let Some(key) = touched {
            self.touch_host_lru(key, class);
        }
        if !all_done {
            return;
        }
        self.finish_load(position);
    }

    /// Follows the copy of a tail an admission clones: the pool answers the `Clone` (request
    /// `number`) with the copy its workers carry out with the next batch of the copy's group
    /// (a batch of no rows when the group forms none: the request it fills forms no step
    /// meanwhile), and their `Finish` of that copy with `Cloned` once the owner's pages hold the
    /// tail; the request forms steps from then on.
    ///
    /// A refusal (the pool no longer holds the tail under its key), or a copy that failed or was
    /// given up at its bound, leaves the request's prefix without the positions the machine
    /// mapped there: the tail is a miss, as a block another session evicted is for a pin
    /// ([`Scheduler::map_settled`]). The request, which formed no step meanwhile, is preempted,
    /// the machine forgets the tail (keeping its host copy when the tier holds one), and the
    /// request is resumed from the blocks its group still caches, computing the tail's positions
    /// again on this engine. A refused tail took no page of the owner's, so its positions are
    /// not released. A clone the pool answers `Shortage` (no room for the copy's page) took no
    /// page either, and the tail stays cached: the request is preempted the same way and its
    /// resumption, once its group has room for its record, maps and clones the tail again. If the
    /// tail was already forgotten from the catalogue while the clone was in flight (for example,
    /// locally reclaimed under pressure), the miss records no vanished block and still settles
    /// through [`Scheduler::map_settled`] so the request computes the tail on this engine.
    ///
    /// The clone is a run of the request's admission map until it is answered whole: a miss of
    /// another run of the map gives back what the request holds only once the copy ended
    /// ([`Scheduler::map_settled`]), so no release of the tail's position overtakes the copy
    /// that fills it.
    pub(in crate::scheduler) fn copied(
        &mut self,
        number: runtime::RequestId,
        request: Option<&runtime::Request>,
        completion: &Completion,
    ) {
        self.store_copied(number, request, completion);
        self.swap_copied(number, request, completion);
        let (tail, refused, short, failed) = match (request, completion) {
            (
                Some(runtime::Request::Clone {
                    owner,
                    class,
                    at,
                    key,
                }),
                Completion::Copy { group, .. },
            ) => {
                self.blocks
                    .cloning
                    .insert(number.0, (*owner, *class, *at, *key));
                self.control
                    .take(hlse_core::serving::ControlInput::MarkCarrier {
                        group: u32::from(group.0),
                        urgent: true,
                    });
                return;
            }
            (
                Some(runtime::Request::Clone {
                    owner,
                    class,
                    at,
                    key,
                }),
                Completion::Refused { cause },
            ) => (
                (*owner, *class, *at, *key),
                true,
                false,
                Some(format!(
                    "the buffer pool refused the request's tail: {cause:?}"
                )),
            ),
            // The pool found no room for the copy's page and gave its page set up: like a
            // refusal, it took no page at the tail's position.
            (
                Some(runtime::Request::Clone {
                    owner,
                    class,
                    at,
                    key,
                }),
                Completion::Shortage { .. },
            ) => (
                (*owner, *class, *at, *key),
                true,
                true,
                Some("the buffer pool had no room for the copy of the request's tail".to_owned()),
            ),
            (Some(runtime::Request::Finish { copy, after, .. }), completion) => {
                let Some(tail) = self.blocks.cloning.remove(&copy.0) else {
                    return;
                };
                self.note_bound_clone_finished(copy.0, after);
                // Releasing the clone's read lock on the source page lets any deferred eviction
                // of that key proceed now and wakes any compact bound or pinned-donor expansion
                // waiting on the read-only source arena.
                self.evict_kept();
                let group_idx = self
                    .request_of(tail.0)
                    .and_then(|id| self.requests.get(&id))
                    .and_then(|entry| entry.owner)
                    .and_then(|(_, group)| self.group_index(group));
                self.note_copy_released_class(group_idx, tail.1);
                let failed = (*completion != Completion::Cloned)
                    .then(|| format!("the copy of the request's tail ended {completion:?}"));
                (tail, false, false, failed)
            }
            _ => return,
        };
        let (owner, class, at, key) = tail;
        self.blocks.mapping_pins.remove(&(owner, class, at));
        let Some(id) = self.request_of(owner) else {
            return;
        };
        if let Some(entry) = self.requests.get_mut(&id) {
            entry.binding.admission.pins = entry.binding.admission.pins.saturating_sub(1);
            entry.binding.admission.unanswered =
                entry.binding.admission.unanswered.saturating_sub(1);
        }
        let Some(message) = failed else {
            // The owner's pages hold the tail: the map settles with its other runs, a miss
            // among them giving back what it holds, the tail's page with it.
            self.map_settled(owner);
            return;
        };

        // The tail is a miss the request computes here, settled with the rest of its map.
        // A request that cannot be preempted yet settles the miss once it can
        // ([`Scheduler::map_settled`]).
        tracing::warn!(
            request = id.0,
            %message,
            "a request's tail is a miss: it computes the tail again"
        );
        // A refused clone took no page at the tail's position; a copy given up holds
        // the page it was filling, which the preemption releases. A clone short of room
        // leaves the tail cached, so the machine keeps it and the resumption maps it
        // again; any other failure forgets it if the machine still knows it (a tail
        // already forgotten while the clone was in flight needs no second reclaim).
        let unpinned = if refused { at.saturating_add(1) } else { at };
        let vanished = if short {
            Vec::new()
        } else {
            self.blocks.catalogue.id_of(&key).into_iter().collect()
        };
        if let Some(entry) = self.requests.get_mut(&id) {
            entry
                .binding
                .admission
                .missing
                .push((class, at, unpinned, vanished));
        }
        self.map_settled(owner);
    }
}
