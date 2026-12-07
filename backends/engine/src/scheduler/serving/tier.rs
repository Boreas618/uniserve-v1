//! Host-tier prefix caching: listing, loading, storing, demotion, and tail-copy completion.

use std::collections::HashSet;
use std::time::Instant;

use hlse_core::contexts::KeyForm;
use hlse_core::serving::{Catalogue, Input, Load, Store};
use proto::request::RequestId;
use storage::Key;
use storage::runtime::{self, Completion, OwnerId};

use super::super::{Listing, Scheduler};
use super::{Loading, StoreEnd};

impl Scheduler {
    /// The pool's listing of the blocks it holds, the answer to the oldest `List` submitted.
    /// Returns whether waiting arrivals may be admitted now.
    ///
    /// A bound's listing ([`Listing::Shrunk`]) follows a shrink that evicted the cached blocks
    /// past the arena's new end: each group's machine forgets the blocks the listing no longer
    /// holds there ([`Scheduler::forget_unlisted`]), and no arrival is admitted by it.
    ///
    /// The catalogue's listing ([`Listing::Catalogue`]) is learned by every group's machine with
    /// no request waiting (`Catalogue`): the blocks another engine published in the regions the
    /// scheduler shares and those the host tier holds, each as an arrival's listing states it.
    /// One asked as the scheduler serves again after a hold also has each group forget the
    /// blocks the pool no longer holds there.
    ///
    /// An arrival's listing is the machine's: the blocks usable in that list's group, each by the
    /// identity the scheduler names its key by, its context and its key's form (a snapshot of an
    /// overwritten class, a tail where it holds fewer positions than a block, else by content or
    /// by prefix as its context is declared). A refusal lists nothing; the request is admitted
    /// either way.
    ///
    /// The listing of a scheduler that serves again after a drain ([`Scheduler::lists_first`])
    /// also corrects what the machine knows: each block of the group the machine knows and the
    /// pool no longer lists as held (another session evicted it meanwhile) is forgotten before
    /// the request is admitted, keeping its host copy when the tier holds one (`Demote`;
    /// `Reclaim` otherwise), without an eviction, as a map's miss forgets what it found gone.
    /// A block still committing is not yet listed and is kept.
    pub(super) fn listed(&mut self, completion: Completion) -> bool {
        let list = match self.listing.pop_front() {
            Some(Listing::Arrival(list)) => list,
            Some(Listing::Shrunk) => {
                self.forget_shrunk(completion);
                return false;
            }
            Some(Listing::Catalogue { forget, asked }) => {
                self.catalogued(completion, forget, asked);
                // The first catalogue answered, refused or not, admits the waiting requests.
                return !std::mem::replace(&mut self.catalogue_known, true);
            }
            None => return false,
        };
        let relist = std::mem::take(&mut self.relist);
        let listing = matches!(completion, Completion::Listing { .. });
        let group = list.group();
        let (blocks, tiered, held_keys) = match completion {
            Completion::Listing { keys } => self.catalogue_of(&keys, group),
            _ => Default::default(),
        };
        if relist && listing {
            self.forget_unlisted(group as usize, &held_keys);
        }
        self.take(list.listed(blocks, tiered));
        self.perform();
        relist
    }

    /// The catalogue's listing ([`Listing::Catalogue`]), asked at `asked`: every group's machine
    /// learns the blocks the pool holds there and those its host tier can load into it, and
    /// with `forget` first forgets the blocks it knows that the pool no longer holds there. A
    /// refusal teaches nothing.
    fn catalogued(&mut self, completion: Completion, forget: bool, asked: Instant) {
        let Completion::Listing { keys } = completion else {
            tracing::warn!(
                scheduler = self.index,
                ?completion,
                "the buffer pool did not list its catalogue: the scheduler's groups know only \
                 the blocks they publish"
            );
            return;
        };

        let mut learned = 0;
        for index in 0..self.groups.len() {
            let Ok(group) = u32::try_from(index) else {
                break;
            };
            let (blocks, tiered, held_keys) = self.catalogue_of(&keys, group);
            if forget {
                self.forget_unlisted(index, &held_keys);
            }
            learned += blocks.len() + tiered.len();
            self.take(Catalogue::learned(group, blocks, tiered));
        }
        self.perform();
        tracing::info!(
            scheduler = self.index,
            listed = keys.len(),
            learned,
            forget,
            ms = asked.elapsed().as_secs_f64() * 1e3,
            "the scheduler learned the buffer pool's catalogue"
        );
    }

    /// The blocks of the pool's listing `keys` usable in group `group`: the shared blocks its
    /// device holds, `(identity, digest, context, form)` each, with the keys of every block it
    /// holds there; and the blocks the host tier holds that it can load, `(digest, context,
    /// form)` each. A block the host tier holds and the group can load, of a class with a host
    /// tier, is learned as the tier's whether or not the group's device holds it too: once the
    /// device copy leaves, the host copy still serves the prefix. A tail is never stored there,
    /// and a host copy is not offered for storing again.
    #[allow(clippy::type_complexity)]
    fn catalogue_of(
        &mut self,
        keys: &[(Key, u8, u16, u8, runtime::Groups, runtime::Groups)],
        group: u32,
    ) -> (
        Vec<(usize, hlse_core::key::Key, usize, KeyForm)>,
        Vec<(hlse_core::key::Key, usize, KeyForm)>,
        HashSet<Key>,
    ) {
        let bit = 1u64.checked_shl(group).unwrap_or(0);
        let decls = self.serving.contexts().decls().to_vec();
        let mut blocks = Vec::new();
        let mut tiered = Vec::new();
        let mut held_keys = HashSet::new();
        for &(key, class, tokens, _, held, hosts) in keys {
            let loadable = hosts & bit != 0
                && (self.hosted.contains(&class) || self.switch_hosted.contains(&class))
                && usize::from(tokens) >= self.block_size;
            if let (true, Some(context)) =
                (loadable, self.contexts.iter().position(|of| *of == class))
            {
                let form = if decls.get(context).is_some_and(|decl| decl.by_content) {
                    KeyForm::Content
                } else {
                    KeyForm::Prefix
                };
                tiered.push((hlse_core::key::Key(key.0), context, form));
                self.offered.insert(key);
            }
            if held & bit == 0 {
                continue;
            }
            held_keys.insert(key);
            let Some(context) = self.contexts.iter().position(|of| *of == class) else {
                continue;
            };
            let form = if self.overwritten.contains(&class) {
                KeyForm::Snapshot
            } else if usize::from(tokens) < self.block_size {
                KeyForm::Tail
            } else if decls.get(context).is_some_and(|decl| decl.by_content) {
                KeyForm::Content
            } else {
                KeyForm::Prefix
            };
            let digest = hlse_core::key::Key(key.0);
            blocks.push((self.blocks.identity(key, class), digest, context, form));
        }
        (blocks, tiered, held_keys)
    }

    /// Asks the pool for its catalogue ([`Listing::Catalogue`]); with `forget`, its answer also
    /// has each group forget the blocks the pool no longer holds there.
    pub(in crate::scheduler) fn list_catalogue(&mut self, forget: bool) {
        self.pair.submit(runtime::Request::List);
        self.listing.push_back(Listing::Catalogue {
            forget,
            asked: Instant::now(),
        });
    }

    /// A bound's listing ([`Listing::Shrunk`]): every group forgets the blocks the listing no
    /// longer holds there ([`Self::forget_unlisted`]). A refusal lists nothing and forgets
    /// nothing.
    fn forget_shrunk(&mut self, completion: Completion) {
        let Completion::Listing { keys } = completion else {
            return;
        };
        let mut all_held: HashSet<Key> = HashSet::new();
        for group in 0..self.groups.len() {
            let bit = u32::try_from(group)
                .ok()
                .and_then(|group| 1u64.checked_shl(group))
                .unwrap_or(0);
            let held: HashSet<Key> = keys
                .iter()
                .filter(|(.., held, _)| held & bit != 0)
                .map(|(key, ..)| *key)
                .collect();
            all_held.extend(held.iter().copied());
            self.forget_unlisted(group, &held);
        }
        // Any key no longer held on any device group (for example, already evicted by a bound's
        // `Request::Resize`) cannot be evicted again; drop stale retries so `self.aside` /
        // `self.kept` never spin forever logging `kept` blocks.
        let stale: HashSet<Key> = self
            .pending_evicts
            .iter()
            .chain(self.kept.iter())
            .chain(self.aside.iter())
            .chain(self.asked_idle.iter())
            .copied()
            .filter(|key| !all_held.contains(key) && !self.committing(key))
            .collect();
        if !stale.is_empty() {
            self.pending_evicts.retain(|key| !stale.contains(key));
            self.kept.retain(|key| !stale.contains(key));
            self.aside.retain(|key| !stale.contains(key));
            self.asked_idle.retain(|key| !stale.contains(key));
        }
        self.perform();
        self.retry_drain_shrink(false);
        self.respond_to_drain();
    }

    /// Whether the scheduler tracks any published or pending/kept/aside cached block keys that a
    /// server-side shrink (`evict_past`) could have evicted without emitting `Completion::Evicted`.
    pub(in crate::scheduler) fn has_cached_evictables(&self) -> bool {
        !self.blocks.published().is_empty()
            || !self.pending_evicts.is_empty()
            || !self.kept.is_empty()
            || !self.aside.is_empty()
            || !self.asked_idle.is_empty()
    }

    /// Asks the pool for its catalogue once a bound's shrink took the cached blocks past the
    /// arena's new end that only the cache held: the machine still knows them, and the answer
    /// has it forget them ([`Listing::Shrunk`]), so no reclaim asks the pool to evict a key it
    /// no longer holds.
    pub(in crate::scheduler) fn relist_shrunk(&mut self) {
        self.pair.submit(runtime::Request::List);
        self.listing.push_back(Listing::Shrunk);
    }

    /// The machine forgets each block of group `group` it knows by an identity whose key the
    /// pool's listing does not hold there (`held`) and that no commit of this scheduler still
    /// waits for: its host copy is kept when the tier holds one (`Demote`), else it is reclaimed
    /// (`Reclaim`), without an eviction of a key the pool no longer holds. Another session's
    /// evictions during a drain and a bound's shrink leave such blocks.
    fn forget_unlisted(&mut self, group: usize, held: &std::collections::HashSet<Key>) {
        let tier: std::collections::HashSet<hlse_core::key::Key> = self
            .serving
            .contexts()
            .tier_blocks()
            .into_iter()
            .map(|(digest, _)| digest)
            .collect();
        let gone: Vec<(usize, hlse_core::key::Key)> = self
            .serving
            .contexts()
            .shared_blocks(group)
            .into_iter()
            .filter_map(|(digest, shared)| shared.id.map(|id| (id, digest)))
            .filter(|(_, digest)| {
                let key = Key(digest.0);
                !held.contains(&key) && !self.committing(&key)
            })
            .collect();
        if !gone.is_empty() {
            tracing::info!(
                group,
                forgotten = gone.len(),
                "blocks the machine knows are no longer in the pool: the machine forgets them"
            );
        }
        for (block, digest) in gone {
            self.vanished.insert(block);
            if tier.contains(&digest) {
                self.take(Input::Demote { block });
            } else {
                self.take(Input::Reclaim { block });
            }
        }
    }

    /// Whether an arrival asks the pool for its catalogue before any other does: after a drain,
    /// until the scheduler learned the catalogue again. A scheduler learns it before its first
    /// arrival ([`Scheduler::learn_catalogue`]), so no other arrival waits for a listing.
    pub(super) fn lists_first(&self) -> bool {
        self.relist
    }

    /// `Load`: the host tier's blocks a waiting request's start reaches are copied into its
    /// owner's pages at their positions, a `Load` per block; once every one is answered the
    /// machine learns the identities of those loaded (`Load::loaded`) and admits the request,
    /// whose map finds those positions filled. The load waits its turn behind the loads the
    /// machine gave before it ([`Scheduler::start_loads`]).
    pub(super) fn load(&mut self, load: Load) {
        self.loads_waiting.push_back(load);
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
        while let Some(load) = self.loads_waiting.front() {
            let id = RequestId(load.request());
            let owner = self
                .cache
                .get(&id)
                .and_then(|entry| entry.owner)
                .map(|(owner, _)| owner);
            let home = self.homes.get(&id).copied();
            let (Some(owner), Some(home)) = (owner, home) else {
                // The request has no owner to load into: nothing is loaded.
                let Some(load) = self.loads_waiting.pop_front() else {
                    break;
                };
                self.take(load.loaded(Vec::new()));
                self.perform();
                continue;
            };
            // No load starts in a step whose decision found its group short.
            if self.shortages.contains(&home) {
                return;
            }
            let busy = self.loading_in(home).next().is_some()
                || self.homes.iter().any(|(request, group)| {
                    *group == home && self.serving.view(request.0).is_some()
                });
            if busy && self.spare_positions(home) < self.waiting_record(id) {
                return;
            }
            let Some(load) = self.loads_waiting.pop_front() else {
                break;
            };
            self.begin_load(load, owner);
        }
    }

    /// Asks the pool for every block of `load` into `owner`'s pages.
    fn begin_load(&mut self, load: Load, owner: OwnerId) {
        let mut blocks = Vec::new();
        for (context, index, digest) in load.blocks() {
            let Some(&class) = self.contexts.get(*context) else {
                continue;
            };
            // Never ask the buffer pool to load from a class whose temporary host tier was
            // already detached.
            if !self.hosted.contains(&class) && !self.switch_hosted.contains(&class) {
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
        self.loading.push(Loading {
            load,
            owner,
            blocks,
            short: Vec::new(),
            yielding: false,
            unfilled: Vec::new(),
            started: Instant::now(),
        });
    }

    /// The pool found no room for the pages of `owner`'s block at `(class, at)` that a `Load`
    /// fills. The block waits, unanswered, while the request's group is relieved as for a
    /// prompt's reservation through the load's last block ([`Scheduler::relieve`]: cached
    /// blocks no request holds are reclaimed first, and the group's requests, this one among
    /// them, give way in the schedule's order): a load is the prompt's own positions, whose
    /// pages the request takes either way, and loading every block the host holds keeps what
    /// the request finds cached independent of the device's occupancy. A block of a load that
    /// gives way is not loaded.
    pub(super) fn load_short(&mut self, owner: OwnerId, class: u8, at: u32) {
        let Some(position) = self
            .loading
            .iter()
            .position(|loading| loading.owner == owner)
        else {
            return;
        };
        let loading = &mut self.loading[position];
        let Some(index) = loading
            .blocks
            .iter()
            .position(|block| block.0 == class && block.1 == at && block.3.is_none())
        else {
            return;
        };
        if loading.yielding {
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
        let id = RequestId(loading.load.request());
        let last = loading
            .blocks
            .iter()
            .map(|block| block.1)
            .max()
            .unwrap_or(at);
        let top = (last as usize + 1).saturating_mul(self.block_size.max(1));
        let group = self
            .cache
            .get(&id)
            .and_then(|entry| entry.owner)
            .and_then(|(_, group)| self.group_index(group));
        if let Some(group) = group {
            self.relieve(
                id,
                group,
                top,
                super::Places::default(),
                "short of room for a host load",
            );
        }
    }

    /// Room returned to the pool (an eviction, a release, a detach or an arena's resize): the
    /// blocks whose loads found none are asked again.
    pub(super) fn load_room(&mut self) {
        let mut loads = Vec::new();
        for loading in &mut self.loading {
            for index in std::mem::take(&mut loading.short) {
                let (class, at, key, _) = loading.blocks[index];
                loads.push(runtime::Request::Load {
                    owner: loading.owner,
                    class,
                    at,
                    keys: vec![key],
                });
            }
        }
        for load in loads {
            self.pair.submit(load);
        }
        self.start_loads();
    }

    /// The pool's answer to a block's `Load` of `owner`, at `(class, at)`: loaded (`Some`), the
    /// owner's pages filled with it (`Some(true)`) or the device holding it already
    /// (`Some(false)`), or not loaded (`None`). A `Load` whose blocks are all answered ends
    /// ([`Scheduler::finish_load`]).
    pub(super) fn loaded(&mut self, owner: OwnerId, class: u8, at: u32, loaded: Option<bool>) {
        let ok = loaded.is_some();
        let Some(position) = self.loading.iter().position(|loading| {
            loading.owner == owner
                && loading
                    .blocks
                    .iter()
                    .any(|block| block.0 == class && block.1 == at && block.3.is_none())
        }) else {
            return;
        };
        let loading = &mut self.loading[position];
        if let Some(index) = loading
            .blocks
            .iter()
            .position(|block| block.0 == class && block.1 == at && block.3.is_none())
        {
            loading.blocks[index].3 = Some(ok);
            if loaded == Some(false) {
                loading.unfilled.push(index);
            }
        }
        if loading.blocks.iter().any(|block| block.3.is_none()) {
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
    /// resumption, once its group has room for its record, maps and clones the tail again. Only
    /// a request the machine cannot preempt, or a tail it does not know, ends as migratable, to
    /// compute its prefix where the daemon submits it again.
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
                self.cloning.insert(number.0, (*owner, *class, *at, *key));
                self.pending_carriers.insert(*group, true);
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
            (Some(runtime::Request::Finish { copy, .. }), completion) => {
                let Some(tail) = self.cloning.remove(&copy.0) else {
                    return;
                };
                let failed = (*completion != Completion::Cloned)
                    .then(|| format!("the copy of the request's tail ended {completion:?}"));
                (tail, false, false, failed)
            }
            _ => return,
        };
        let (owner, class, at, key) = tail;
        self.mapping_pins.remove(&(owner, class, at));
        let Some(id) = self.request_of(owner) else {
            return;
        };
        if let Some(entry) = self.cache.get_mut(&id) {
            entry.pins = entry.pins.saturating_sub(1);
            entry.unanswered = entry.unanswered.saturating_sub(1);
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
        let block = self.blocks.id_of(&key);
        match block {
            Some(block) => {
                tracing::warn!(
                    request = id.0,
                    %message,
                    "a request's tail is a miss: it computes the tail again"
                );
                // A refused clone took no page at the tail's position; a copy given up holds
                // the page it was filling, which the preemption releases. A clone short of room
                // leaves the tail cached, so the machine keeps it and the resumption maps it
                // again; any other failure forgets it.
                let unpinned = if refused { at.saturating_add(1) } else { at };
                let vanished = if short { Vec::new() } else { vec![block] };
                if let Some(entry) = self.cache.get_mut(&id) {
                    entry.missing.push((class, at, unpinned, vanished));
                }
                self.map_settled(owner);
            }
            _ => {
                self.migrate_away(id, message);
                self.perform();
            }
        }
    }

    /// Ends request `id`, a copy for which failed (`message`), as migratable: the machine ends it
    /// as cancelled, and its terminal tells the daemon to submit it again.
    fn migrate_away(&mut self, id: RequestId, message: String) {
        tracing::warn!(request = id.0, %message, "a request's copy failed: it migrates");
        if let Some(entry) = self.cache.get_mut(&id) {
            entry
                .terminal
                .get_or_insert(super::super::types::migratable(
                    proto::request::MigrationCause::Transfer,
                ));
        }
        self.take(Input::Cancelled { request: id.0 });
    }

    /// Follows the host tier's stores: the pool answers a `Store` with the copy its workers carry
    /// out with the next batch of the group (a batch of no rows when the group forms none: a
    /// stopping engine's last blocks are copied all the same), whose `Finish` is answered `Stored`
    /// once the host holds them; with `Stored` at once when it copies nothing (the host holds the
    /// block already, another store fills it, or the pool holds no device copy to store); or with
    /// a refusal, or `Shortage` when the host region has no room. Every answer ends the store of
    /// each key it names: a key the host then holds answers the machine's `Store` of it, one the
    /// pool copied nothing for answers none and is not offered again, and one refused, short of
    /// room or whose copy failed answers none and may be offered again.
    pub(super) fn store_copied(
        &mut self,
        number: runtime::RequestId,
        request: Option<&runtime::Request>,
        completion: &Completion,
    ) {
        match (request, completion) {
            // A host-tier block's load into a waiting request's owner: copied by the group's
            // workers with their next batch, its `Finish` answered `Loaded` once the owner's
            // pages hold it.
            (
                Some(runtime::Request::Load {
                    owner, class, at, ..
                }),
                Completion::Copy { group, .. },
            ) => {
                self.load_copies.insert(number.0, (*owner, *class, *at));
                self.pending_carriers.insert(*group, true);
            }
            (
                Some(runtime::Request::Load {
                    owner, class, at, ..
                }),
                Completion::Loaded,
            ) => self.loaded(*owner, *class, *at, Some(false)),
            (
                Some(runtime::Request::Load {
                    owner, class, at, ..
                }),
                Completion::Shortage { .. },
            ) => self.load_short(*owner, *class, *at),
            (
                Some(runtime::Request::Load {
                    owner, class, at, ..
                }),
                Completion::Refused { .. } | Completion::Done,
            ) => self.loaded(*owner, *class, *at, None),
            (Some(runtime::Request::Evict { .. }), Completion::Evicted { keys })
                if !keys.is_empty() =>
            {
                self.load_room();
            }
            (
                Some(
                    runtime::Request::Release { .. }
                    | runtime::Request::Detach { .. }
                    | runtime::Request::Resize { .. },
                ),
                Completion::Done | Completion::Resized { .. },
            ) => self.load_room(),
            (Some(runtime::Request::Finish { copy, .. }), completion)
                if self.load_copies.contains_key(&copy.0) =>
            {
                if let Some((owner, class, at)) = self.load_copies.remove(&copy.0) {
                    let ok = matches!(completion, Completion::Loaded | Completion::Duplicate);
                    self.loaded(owner, class, at, ok.then_some(true));
                }
            }
            (
                Some(runtime::Request::Store { keys, .. }),
                Completion::Copy {
                    group,
                    keys: copied,
                    ..
                },
            ) => {
                if copied.len() < keys.len() {
                    let copied_set: HashSet<Key> = copied.iter().copied().collect();
                    let skipped: Vec<(Key, StoreEnd)> = keys
                        .iter()
                        .filter(|key| !copied_set.contains(key))
                        .map(|key| (*key, StoreEnd::Skipped))
                        .collect();
                    self.stored(skipped);
                }
                self.store_copies.insert(number.0, copied.clone());
                self.pending_carriers.insert(*group, true);
            }
            // Answered at once, the store copied nothing but the keys it names.
            (Some(runtime::Request::Store { keys, .. }), Completion::Stored { keys: held }) => {
                let held_set: HashSet<Key> = held.iter().copied().collect();
                self.stored(keys.iter().map(|key| {
                    let end = if held_set.contains(key) {
                        StoreEnd::Held
                    } else {
                        StoreEnd::Skipped
                    };
                    (*key, end)
                }));
            }
            // A refusal, a host region short of room, or any other answer ends the store
            // without a copy.
            (Some(runtime::Request::Store { keys, .. }), _) => {
                self.stored(keys.iter().map(|key| (*key, StoreEnd::Failed)));
            }
            (Some(runtime::Request::Finish { copy, .. }), completion) => {
                // The answer to a store's `Finish` names no key: the copy's are those of its
                // `Store`.
                if let Some(keys) = self.store_copies.remove(&copy.0) {
                    let end = if matches!(completion, Completion::Stored { .. }) {
                        StoreEnd::Held
                    } else {
                        StoreEnd::Failed
                    };
                    self.stored(keys.into_iter().map(|key| (key, end)));
                }
            }
            _ => {}
        }
    }

    /// The stores of `ended`'s keys ended as each states: the host holds a key's copy and the
    /// machine's `Store` of it is answered, or the store ended without one and the `Store` is
    /// dropped (its key offered again later only after a failure). A `Demote` whose stores all
    /// ended is replied to with the blocks it demoted, and a drain no store holds back any more
    /// is responded to.
    pub(super) fn stored(&mut self, ended: impl IntoIterator<Item = (Key, StoreEnd)>) {
        for (key, end) in ended {
            let block_bytes = self
                .store_key_bytes
                .get(&key)
                .map_or(0, |&(_, bytes)| bytes);
            if let Some((group, bytes)) = self.store_key_bytes.remove(&key)
                && let Some(in_flight) = self.store_bytes_in_flight.get_mut(&group)
            {
                *in_flight = in_flight.saturating_sub(bytes);
                if *in_flight == 0 {
                    self.store_bytes_in_flight.remove(&group);
                }
            }
            let Some(store) = self.storing.remove(&key) else {
                continue;
            };
            let class = self.blocks.class_of(store.block()).unwrap_or(0);
            let measured_bytes = if block_bytes > 0 {
                block_bytes
            } else {
                self.class_block_bytes(class)
            };
            match end {
                StoreEnd::Held => self.take(store.stored()),
                StoreEnd::Skipped => {}
                StoreEnd::Failed => {
                    self.offered.remove(&key);
                }
            }
            if let Some((_, pending, demoted)) = self.demoting.as_mut()
                && pending.remove(&key)
                && end == StoreEnd::Held
            {
                *demoted += 1;
            }
            if let Some(demote) = self.demoting_unheld.as_mut()
                && demote.pending.remove(&key)
                && end == StoreEnd::Held
            {
                demote.blocks += 1;
                demote.bytes = demote.bytes.saturating_add(measured_bytes);
                let idx = usize::from(class);
                if demote.by_class.len() <= idx {
                    demote.by_class.resize(idx + 1, 0);
                }
                demote.by_class[idx] = demote.by_class[idx].saturating_add(1);
            }
            self.bounds_stored(&key, end == StoreEnd::Failed);
        }
        // The reclaimed blocks whose stores ended give their device pages back now.
        if !self.behind_stores.is_empty() {
            let storing = &self.storing;
            let (waiting, ended): (Vec<storage::Key>, Vec<storage::Key>) =
                std::mem::take(&mut self.behind_stores)
                    .into_iter()
                    .partition(|key| storing.contains_key(key));
            self.behind_stores = waiting;
            if !ended.is_empty() {
                self.submit_evicts(ended);
            }
        }
        self.perform();
        self.flush_evicts();
        self.reply_to_demote();
        self.yield_kept();
        self.respond_to_drain();
    }

    /// Replies to the `Demote` or `DemoteUnheld` under way once every store it issued ended.
    pub(in crate::scheduler) fn reply_to_demote(&mut self) {
        if self
            .demoting
            .as_ref()
            .is_some_and(|(_, pending, _)| pending.is_empty())
            && let Some((reply, _, demoted)) = self.demoting.take()
        {
            let _ = reply.send(demoted);
        }
        if self
            .demoting_unheld
            .as_ref()
            .is_some_and(|demote| demote.pending.is_empty())
            && let Some(demote) = self.demoting_unheld.take()
        {
            let _ = demote.reply.send(super::super::types::DemotedUnheld {
                blocks: demote.blocks,
                bytes: demote.bytes,
                by_class: demote.by_class,
            });
        }
    }

    /// `Store`: queues the block for a `copy_budget`-paced host-tier `Request::Store` wave grouped
    /// by `(group, class)` ([`Scheduler::flush_stores`]).
    pub(super) fn store(&mut self, store: Store) {
        let key = Key(store.digest().0);
        // The machine names a group by its index among the scheduler's groups.
        let Some(group) = usize::try_from(store.group())
            .ok()
            .and_then(|index| self.groups.get(index))
            .map(|group| group.id())
        else {
            return;
        };
        let class = self.blocks.class_of(store.block()).unwrap_or(0);
        if let Some(issued) = self.issuing.as_mut() {
            issued.insert(key);
        }
        self.storing.insert(key, store);
        self.pending_stores
            .entry((group, class))
            .or_default()
            .push_back(key);
    }

    /// Submits batched `Request::Store` waves within each group's remaining `copy_budget` so
    /// copies start immediately on the next batch instead of queueing thousands of individual
    /// `Store` requests whose copy timeouts expire while waiting behind `copy_budget`.
    pub(in crate::scheduler) fn flush_stores(&mut self) {
        /// Upper bound on keys per batched `Request::Store` wave so a near-full host tier only
        /// rejects at most one modest wave on shortage.
        const MAX_STORE_WAVE_KEYS: usize = 64;

        if self.pending_stores.is_empty() {
            return;
        }
        let max_ring_keys = self.pair.max_store_keys();
        let buckets: Vec<(runtime::GroupId, u8)> = self.pending_stores.keys().copied().collect();
        for (group, class) in buckets {
            let block_bytes = self.class_block_bytes(class).max(1);
            let in_flight = self.store_bytes_in_flight.get(&group).copied().unwrap_or(0);
            let remaining = self.budget.copy_budget.saturating_sub(in_flight);
            let by_budget = if in_flight == 0 {
                usize::try_from(remaining / block_bytes)
                    .unwrap_or(usize::MAX)
                    .max(1)
            } else {
                usize::try_from(remaining / block_bytes).unwrap_or(usize::MAX)
            };
            let limit = by_budget.min(max_ring_keys).min(MAX_STORE_WAVE_KEYS);
            if limit == 0 {
                continue;
            }
            let mut keys = Vec::with_capacity(limit);
            let empty = if let Some(queue) = self.pending_stores.get_mut(&(group, class)) {
                while keys.len() < limit {
                    let Some(key) = queue.pop_front() else {
                        break;
                    };
                    keys.push(key);
                }
                queue.is_empty()
            } else {
                true
            };
            if empty {
                self.pending_stores.remove(&(group, class));
            }
            if !keys.is_empty() {
                let wave_bytes = (keys.len() as u64).saturating_mul(block_bytes);
                for &key in &keys {
                    self.store_key_bytes.insert(key, (group, block_bytes));
                }
                let entry = self.store_bytes_in_flight.entry(group).or_default();
                *entry = entry.saturating_add(wave_bytes);
                self.pair.submit(runtime::Request::Store {
                    group,
                    keys,
                    tier: runtime::Medium::Host,
                });
            }
        }
    }

    /// Total device bytes of one block of context class `class`.
    pub(super) fn class_block_bytes(&self, class: u8) -> u64 {
        self.layout_classes
            .get(usize::from(class))
            .map_or(0, |class| {
                class
                    .pages
                    .iter()
                    .map(|&(bytes, _)| bytes)
                    .fold(0u64, u64::saturating_add)
            })
    }
}
