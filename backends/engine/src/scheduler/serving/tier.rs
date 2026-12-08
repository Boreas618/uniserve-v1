//! Host-tier prefix caching: listing, loading, storing, demotion, and tail-copy completion.

use std::collections::{HashMap, HashSet, VecDeque};
use std::time::Instant;

use crossbeam_channel::Sender;
use hlse_core::contexts::KeyForm;
use hlse_core::serving::{Catalogue, Input, Load, Store};
use proto::request::RequestId;
use storage::Key;
use storage::runtime::{self, Completion, OwnerId};

use super::super::{Listing, Scheduler};
use super::{Loading, StoreEnd};

/// Upper bound on keys submitted in a single pre-detach Host->Device reload wave so each wave
/// fits cleanly inside `copy_budget` and any slot page table.
const MAX_RELOAD_WAVE_KEYS: usize = 64;

/// Event-driven Host->Device reload executed during `Message::DetachHost` before dropping
/// temporary switch-time host regions, restoring surviving host-only prefix blocks (prioritizing
/// overwritten `KeyForm::Snapshot` checkpoints) into free GPU cache capacity without evicting live
/// GPU blocks or preempting requests.
pub(in crate::scheduler) struct SwitchHostDetach {
    /// Original class filter passed to `Message::DetachHost` (`empty` detaches all `switch_hosted`).
    classes: Vec<u8>,
    /// Reply channel sent once reload (if any), catalogue relist, and `ForgetTier` finish.
    reply: Sender<()>,
    /// `(group_index, temporary_owner)` attached to receive `Request::Load` copies (`None` once
    /// detached).
    owner: Option<(usize, OwnerId)>,
    /// Remaining host-only `(class, key, priority_shared)` blocks to reload onto GPU
    /// (anchored shared-prefix overwritten snapshots first, then ordinary overwritten snapshots,
    /// then appended blocks).
    queue: VecDeque<(u8, Key, bool)>,
    /// Classes whose reload stopped early because the device arena filled or returned `Shortage`.
    stopped_classes: HashSet<u8>,
    /// Active wave's in-flight `Request::Load` positions: `(class, at) -> (key, settled)` where
    /// `Some(true)` indicates `owner` holds the loaded position and needs `Request::Release`, and
    /// `Some(false)` indicates `owner` holds nothing at `(class, at)`.
    in_flight: HashMap<(u8, u32), (Key, Option<bool>)>,
    /// Count of coalesced `Request::Release` RPCs still pending for the just-finished wave.
    pending_releases: usize,
    /// Remaining `Listing::Catalogue` completions before finalizing detach after reload so
    /// `Serving` learns every reloaded device block before `ForgetTier` drops the host tier.
    awaiting_catalogue: Option<usize>,
    reloaded: usize,
    skipped: usize,
    stopped_short: usize,
    started: Instant,
}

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
            Some(Listing::Catalogue {
                forget,
                asked,
                seed,
            }) => {
                self.catalogued(completion, forget, asked);
                self.switch_host_detach_catalogued();
                if seed {
                    self.flush_serving_pending();
                    self.on_prefix_seed_listed();
                }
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
        self.clear_evict_retries(&held_keys);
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
            self.clear_evict_retries(&held_keys);
            learned += blocks.len() + tiered.len();
            self.take(Catalogue::learned(group, blocks, tiered));
        }
        self.perform();
        if learned > 0 && !self.overwritten.is_empty() && !self.cache.is_empty() {
            self.shared_snapshot_anchors_dirty = true;
        }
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
                let form = if self.overwritten.contains(&class) {
                    KeyForm::Snapshot
                } else if decls.get(context).is_some_and(|decl| decl.by_content) {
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
            let block_id = self.blocks.identity(key, class);
            if usize::from(tokens) < self.block_size {
                self.blocks.mark_tail(block_id);
            }
            blocks.push((block_id, digest, context, form));
        }
        (blocks, tiered, held_keys)
    }

    /// Asks the pool for its catalogue ([`Listing::Catalogue`]); with `forget`, its answer also
    /// has each group forget the blocks the pool no longer holds there.
    pub(in crate::scheduler) fn list_catalogue(&mut self, forget: bool) {
        self.pair.submit(runtime::Request::List);
        self.listing.push_back(Listing::Catalogue {
            forget,
            asked: self.clock.now(),
            seed: false,
        });
    }

    /// Asks the pool for its catalogue on behalf of an active `PrefixSeed`, tagging the queue
    /// entry so unrelated `Request::List` completions cannot miscount seed completion.
    pub(in crate::scheduler) fn list_catalogue_for_seed(&mut self) {
        self.pair.submit(runtime::Request::List);
        self.listing.push_back(Listing::Catalogue {
            forget: false,
            asked: self.clock.now(),
            seed: true,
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
        self.blocks.has_published()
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
            .map(|(digest, _)| digest)
            .collect();
        let gone: Vec<(usize, hlse_core::key::Key)> = self
            .serving
            .contexts()
            .shared_blocks(group)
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
        let wave_cap = super::super::FORGET_WAVE_BLOCKS;
        for (idx, (block, digest)) in gone.into_iter().enumerate() {
            let is_tiered = tier.contains(&digest);
            self.vanished.insert(block);
            if idx < wave_cap {
                if is_tiered {
                    self.take(Input::Demote { block });
                } else {
                    self.take(Input::Reclaim { block });
                }
            } else {
                self.pending_forgets.push_back((block, is_tiered));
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
        // Track blocked groups so a full/short group preserves per-group FIFO load order without
        // head-of-line blocking loads queued for other groups with spare room.
        let mut blocked_groups = HashSet::new();
        let mut index = 0;
        while index < self.loads_waiting.len() {
            let id = RequestId(self.loads_waiting[index].request());
            let owner = self
                .cache
                .get(&id)
                .and_then(|entry| entry.owner)
                .map(|(owner, _)| owner);
            let home = self.homes.get(&id).copied();
            let (Some(owner), Some(home)) = (owner, home) else {
                // The request has no owner to load into: nothing is loaded.
                let Some(load) = self.loads_waiting.remove(index) else {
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
            if self.shortages.contains(&home) {
                blocked_groups.insert(home);
                index += 1;
                continue;
            }
            let busy = self.loading_in(home).next().is_some()
                || self.homes.iter().any(|(request, group)| {
                    *group == home && self.serving.view(request.0).is_some()
                });
            if busy && self.spare_positions(home) < self.waiting_record(id) {
                blocked_groups.insert(home);
                index += 1;
                continue;
            }
            let Some(load) = self.loads_waiting.remove(index) else {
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
            started: self.clock.now(),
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
        if self.switch_host_detach_short(owner, class, at) {
            return;
        }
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
        self.advance_switch_host_detach();
    }

    /// The pool's answer to a block's `Load` of `owner`, at `(class, at)`: loaded (`Some`), the
    /// owner's pages filled with it (`Some(true)`) or the device holding it already
    /// (`Some(false)`), or not loaded (`None`). A `Load` whose blocks are all answered ends
    /// ([`Scheduler::finish_load`]).
    pub(super) fn loaded(&mut self, owner: OwnerId, class: u8, at: u32, loaded: Option<bool>) {
        if self.switch_host_detach_loaded(owner, class, at, loaded) {
            return;
        }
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
            (Some(runtime::Request::Release { owner, .. }), completion) => {
                self.switch_host_detach_released(*owner);
                if matches!(completion, Completion::Done) {
                    self.load_room();
                }
            }
            (Some(runtime::Request::Detach { .. }), Completion::Done) => {
                self.load_room();
            }
            (Some(runtime::Request::Resize { .. }), Completion::Resized { .. }) => {
                self.load_room();
            }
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
                // Background D2H `Store` copies piggyback on the next real decode batch while
                // `in_flight > 0` (landing asynchronously via the runner's lander thread without
                // firing a synchronous empty carrier that blocks `Job::Stamp`), and still launch
                // an immediate empty carrier whenever the group is idle (`in_flight == 0`).
                self.pending_carriers.entry(*group).or_insert(false);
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
        let mut offload_drained = false;
        let mut completed_eviction_demotes: Vec<(usize, usize, u8)> = Vec::new();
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
                self.eviction_demotes.remove(&key);
                continue;
            };
            let block = store.block();
            let group_index = usize::try_from(store.group()).ok();
            let demotes = store.demotes();
            let class = self.blocks.class_of(block).unwrap_or(0);
            let was_eviction_demote = self.eviction_demotes.remove(&key);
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
            if was_eviction_demote {
                match end {
                    StoreEnd::Held if !demotes => {
                        // An async write-through store was already in flight when device eviction
                        // pressure picked this block; now that the host holds it, synchronously
                        // demote its device copy while keeping the host tier entry.
                        self.take(Input::Demote { block });
                    }
                    StoreEnd::Held => {}
                    StoreEnd::Skipped | StoreEnd::Failed => {
                        // Host tier skipped, is full, or refused the store; fall back to direct
                        // reclaim so device eviction pressure always makes forward progress
                        // without livelock.
                        self.take(Input::Reclaim { block });
                    }
                }
            }
            if was_eviction_demote && let Some(index) = group_index {
                completed_eviction_demotes.push((index, block, class));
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
            offload_drained |= self.bounds_stored(&key, end == StoreEnd::Failed);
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
        for (index, block, class) in completed_eviction_demotes {
            if self.blocks.key_of(block).is_some() {
                continue;
            }
            let Some(completed) = self
                .groups
                .get(index)
                .map(|group| group.submitted.saturating_sub(u64::from(group.in_flight)))
            else {
                continue;
            };
            if let Some(places) = self.eviction_places_for_class(index, class) {
                self.reserve.evicted(index, completed, &places);
            }
        }
        self.flush_evicts();
        if offload_drained {
            self.approach_bounds(None);
        }
        self.advance_demote_unheld();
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
        if self.demoting_unheld.as_ref().is_some_and(|demote| {
            demote.reclaims.is_empty() && demote.demotes.is_empty() && demote.pending.is_empty()
        }) && let Some(demote) = self.demoting_unheld.take()
        {
            let _ = demote.reply.send(super::super::types::DemotedUnheld {
                blocks: demote.blocks,
                bytes: demote.bytes,
                by_class: demote.by_class,
            });
        }
    }

    /// `Store`: queues the block for a `copy_budget`-paced host-tier `Request::Store` wave grouped
    /// by `(group, class)` ([`Scheduler::flush_stores`]), returning the queued key when accepted.
    pub(super) fn store(&mut self, store: Store) -> Option<Key> {
        let key = Key(store.digest().0);
        // The machine names a group by its index among the scheduler's groups.
        let group = usize::try_from(store.group())
            .ok()
            .and_then(|index| self.groups.get(index))
            .map(|group| group.id())?;
        let class = self.blocks.class_of(store.block()).unwrap_or(0);
        self.storing.insert(key, store);
        self.pending_stores
            .entry((group, class))
            .or_default()
            .push_back(key);
        Some(key)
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
    pub(in crate::scheduler) fn class_block_bytes(&self, class: u8) -> u64 {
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

    /// `Message::DetachHost`: when serving (not draining), reloads surviving host-only blocks of
    /// the detaching temporary switch-host classes back into free GPU cache capacity (prioritizing
    /// overwritten `KeyForm::Snapshot` checkpoints, never evicting live GPU blocks or preempting
    /// requests), refreshes the scheduler catalogue so `Serving` learns them on GPU, and then
    /// forgets the detached host tier and replies.
    pub(in crate::scheduler) fn detach_host(&mut self, classes: Vec<u8>, reply: Sender<()>) {
        if let Some(earlier) = self.detaching_host.take() {
            if let Some((home, owner)) = earlier.owner {
                self.detaching.insert(owner, home);
                self.pair.submit(runtime::Request::Detach {
                    owner,
                    after: Vec::new(),
                });
            }
            self.finalize_detach_host(&earlier.classes, earlier.reply);
        }

        let detaching: Vec<u8> = if classes.is_empty() {
            self.switch_hosted
                .iter()
                .copied()
                .filter(|c| !self.hosted.contains(c))
                .collect()
        } else {
            classes
                .iter()
                .copied()
                .filter(|c| self.switch_hosted.contains(c) && !self.hosted.contains(c))
                .collect()
        };

        if detaching.is_empty()
            || self.draining.is_some()
            || self.paused
            || self.stopped
            || self.groups.is_empty()
        {
            self.finalize_detach_host(&classes, reply);
            return;
        }

        let Some(home) = (0..self.groups.len())
            .filter(|&index| self.groups[index].held < self.slots(index))
            .max_by_key(|&index| self.slots(index) - self.groups[index].held)
        else {
            self.finalize_detach_host(&classes, reply);
            return;
        };

        self.ensure_shared_prefix_snapshots_anchored();
        let queue = self.host_only_blocks_for_detach(home, &detaching);
        if queue.is_empty() {
            self.finalize_detach_host(&classes, reply);
            return;
        }

        let owner = self.alloc_owner();
        let group = self.groups[home].id();
        self.groups[home].held += 1;
        self.pair.submit(runtime::Request::Attach { owner, group });

        self.detaching_host = Some(SwitchHostDetach {
            classes,
            reply,
            owner: Some((home, owner)),
            queue,
            stopped_classes: HashSet::new(),
            in_flight: HashMap::new(),
            pending_releases: 0,
            awaiting_catalogue: None,
            reloaded: 0,
            skipped: 0,
            stopped_short: 0,
            started: self.clock.now(),
        });
        self.advance_switch_host_detach();
    }

    /// Aborts any remaining pre-detach Host->Device reload waves once a drain begins so drain
    /// never waits behind best-effort host-tier reload.
    pub(in crate::scheduler) fn abort_switch_host_detach(&mut self) {
        let Some(detach) = self.detaching_host.as_mut() else {
            return;
        };
        detach.stopped_short = detach.stopped_short.saturating_add(detach.queue.len());
        detach.queue.clear();
        let finalize_now = detach.awaiting_catalogue.is_some()
            || (detach.in_flight.is_empty() && detach.pending_releases == 0);
        if finalize_now && let Some(mut detach) = self.detaching_host.take() {
            if let Some((home, owner)) = detach.owner.take() {
                self.detaching.insert(owner, home);
                self.pair.submit(runtime::Request::Detach {
                    owner,
                    after: Vec::new(),
                });
            }
            self.finalize_detach_host(&detach.classes, detach.reply);
        }
    }

    /// Collects host-tier blocks of `detaching` classes that are not currently resident on GPU in
    /// `home`, ordered with anchored shared-prefix overwritten snapshots first (`holders(anchor)
    /// >= 2`), then ordinary overwritten `KeyForm::Snapshot` checkpoints, then appended KV blocks.
    fn host_only_blocks_for_detach(
        &self,
        home: usize,
        detaching: &[u8],
    ) -> VecDeque<(u8, Key, bool)> {
        let contexts = self.serving.contexts();
        let resident: HashSet<hlse_core::key::Key> = contexts
            .shared_blocks(home)
            .filter_map(|(digest, shared)| shared.id.map(|_| digest))
            .collect();
        let mut seen = HashSet::new();
        let mut shared_snapshots = Vec::new();
        let mut snapshots = Vec::new();
        let mut prefixes = Vec::new();
        for (digest, shared) in contexts.tier_blocks() {
            if resident.contains(&digest) {
                continue;
            }
            let Some(&class) = self.contexts.get(shared.ctx) else {
                continue;
            };
            if !detaching.contains(&class) {
                continue;
            }
            let key = Key(digest.0);
            if !seen.insert(key) {
                continue;
            }
            if self.overwritten.contains(&class) {
                let is_shared = self.blocks.is_anchored_shared_key(&key, |anchor| {
                    self.adopted_holders
                        .effective_holder_count(contexts, home, anchor)
                });
                if is_shared {
                    shared_snapshots.push((class, key, true));
                } else {
                    snapshots.push((class, key, false));
                }
            } else {
                prefixes.push((class, key, false));
            }
        }
        let mut queue =
            VecDeque::with_capacity(shared_snapshots.len() + snapshots.len() + prefixes.len());
        queue.extend(shared_snapshots);
        queue.extend(snapshots);
        queue.extend(prefixes);
        queue
    }

    /// Bytes of free immutable-arena (`ro`) headroom reserved for active live-decode publishing on
    /// group `home` so best-effort pre-detach host reloads never fill `ro` into steady-state
    /// eviction thrashing. Returns `0` when no serving requests are active on `home`.
    fn switch_host_detach_ro_reserve(&self, home: usize, rw_arena: u32, ro_arena: u32) -> u64 {
        let has_active_requests = self
            .homes
            .iter()
            .any(|(req, &group)| group == home && self.serving.view(req.0).is_some());
        if !has_active_requests {
            return 0;
        }
        let step_reserve: u64 = self
            .immutable_class_rooms(home)
            .into_iter()
            .map(|class| {
                class
                    .places
                    .bytes()
                    .get(&ro_arena)
                    .copied()
                    .unwrap_or(0)
                    .saturating_mul(class.demand)
            })
            .fold(0u64, u64::saturating_add);
        step_reserve.max(self.dual_low_watermark_bytes(rw_arena))
    }

    /// Drives the next Host->Device reload wave for an active [`SwitchHostDetach`], bounded by
    /// exact free device allocator bytes (reserving active publish headroom in `ro` for ordinary
    /// cold blocks) and `copy_budget`, or finishes reload and submits `Detach` + `List` once all
    /// eligible blocks have been processed.
    pub(super) fn advance_switch_host_detach(&mut self) {
        let (home, owner) = match self.detaching_host.as_ref() {
            Some(detach)
                if detach.awaiting_catalogue.is_none()
                    && detach.in_flight.is_empty()
                    && detach.pending_releases == 0 =>
            {
                let Some(owner) = detach.owner else {
                    return;
                };
                owner
            }
            _ => return,
        };

        if self.draining.is_some() || self.paused || self.stopped {
            if let Some(detach) = self.detaching_host.as_mut() {
                detach.stopped_short = detach.stopped_short.saturating_add(detach.queue.len());
                detach.queue.clear();
            }
            self.finish_switch_host_detach_loads();
            return;
        }

        let max_blocks =
            (self.groups[home].capacity.max_model_len as usize / self.block_size.max(1)).max(1);
        let group_id = self.groups[home].id();
        let group_busy =
            self.groups[home].in_flight > 0 || self.pending_carriers.contains_key(&group_id);

        loop {
            let next = {
                let Some(detach) = self.detaching_host.as_mut() else {
                    return;
                };
                while let Some(&(class, _, priority_shared)) = detach.queue.front() {
                    if !priority_shared && detach.stopped_classes.contains(&class) {
                        detach.queue.pop_front();
                        detach.stopped_short += 1;
                    } else {
                        break;
                    }
                }
                detach
                    .queue
                    .front()
                    .map(|&(class, _, priority_shared)| (class, priority_shared))
            };

            let Some((class, priority_shared)) = next else {
                self.finish_switch_host_detach_loads();
                return;
            };

            let block_bytes = self.class_block_bytes(class).max(1);
            let regions = self.groups[home].regions(class);
            let Some(&rw_region) = regions.first() else {
                self.stop_detach_class(class, priority_shared);
                continue;
            };
            let rw_arena = self.arena(rw_region);
            let ro_arena = regions.get(1).map(|&region| self.arena(region));

            // In dual-arena mode, reloaded blocks publish into `ro` (`publish_block_if_dual`);
            // bound ordinary cold reloads by exact free `ro` bytes above active decode publish
            // reserve so reloading stale host blocks never triggers self-inflicted GPU eviction
            // thrashing, while anchored shared-prefix snapshots still reload whenever `ro` can
            // hold them.
            let by_ro = if let Some(ro) = ro_arena {
                let (held, capacity) = self.allocator.usage(ro);
                let free = capacity.saturating_sub(held);
                let reserve = if priority_shared {
                    0
                } else {
                    self.switch_host_detach_ro_reserve(home, rw_arena, ro)
                };
                let avail = free.saturating_sub(reserve);
                if avail < block_bytes {
                    self.stop_detach_class(class, priority_shared);
                    continue;
                }
                usize::try_from(avail / block_bytes).unwrap_or(usize::MAX)
            } else {
                usize::MAX
            };

            let (rw_held, rw_cap) = self.allocator.usage(rw_arena);
            let rw_free = rw_cap.saturating_sub(rw_held);
            if rw_free < block_bytes {
                // In dual-arena mode, a previous wave's `publish_block_if_dual` `Move` may still
                // be draining `rw -> ro` on the active/pending carrier batch; wait for its `Freed`
                // or batch completion before giving up on `class`.
                if ro_arena.is_some() && group_busy {
                    return;
                }
                self.stop_detach_class(class, priority_shared);
                continue;
            }

            let by_rw = usize::try_from(rw_free / block_bytes).unwrap_or(usize::MAX);
            let by_budget = usize::try_from(self.budget.copy_budget / block_bytes)
                .unwrap_or(usize::MAX)
                .max(1);
            let limit = by_budget
                .min(by_rw)
                .min(by_ro)
                .min(max_blocks)
                .min(MAX_RELOAD_WAVE_KEYS);

            let mut wave = Vec::with_capacity(limit);
            if let Some(detach) = self.detaching_host.as_mut() {
                while wave.len() < limit
                    && detach
                        .queue
                        .front()
                        .is_some_and(|&(c, _, p)| c == class && p == priority_shared)
                {
                    if let Some((_, key, _)) = detach.queue.pop_front() {
                        wave.push(key);
                    }
                }
            }
            if wave.is_empty() {
                continue;
            }

            // Overwritten checkpoints live at column `1..=max_blocks`; appended blocks at `0..`.
            let base_at: u32 = if self.overwritten.contains(&class) {
                1
            } else {
                0
            };
            for (offset, key) in wave.into_iter().enumerate() {
                let at = base_at.saturating_add(u32::try_from(offset).unwrap_or(u32::MAX));
                self.pair.submit(runtime::Request::Load {
                    owner,
                    class,
                    at,
                    keys: vec![key],
                });
                if let Some(detach) = self.detaching_host.as_mut() {
                    detach.in_flight.insert((class, at), (key, None));
                }
            }
            return;
        }
    }

    /// Handles `Load` / `Finish` completions for an active [`SwitchHostDetach`] reload owner.
    /// Marks `class` as stopped for further pre-detach host reloads and drops any remaining
    /// front-of-queue priority items for `class` when `priority_shared` is set.
    fn stop_detach_class(&mut self, class: u8, priority_shared: bool) {
        if let Some(detach) = self.detaching_host.as_mut() {
            detach.stopped_classes.insert(class);
            if priority_shared {
                while detach
                    .queue
                    .front()
                    .is_some_and(|&(c, _, p)| c == class && p)
                {
                    detach.queue.pop_front();
                    detach.stopped_short += 1;
                }
            }
        }
    }

    fn switch_host_detach_loaded(
        &mut self,
        owner: OwnerId,
        class: u8,
        at: u32,
        loaded: Option<bool>,
    ) -> bool {
        let wave_done = {
            let Some(detach) = self.detaching_host.as_mut() else {
                return false;
            };
            if detach.owner.map(|(_, o)| o) != Some(owner) {
                return false;
            }
            if let Some((_, settled)) = detach.in_flight.get_mut(&(class, at)) {
                match loaded {
                    Some(true) => {
                        detach.reloaded += 1;
                        *settled = Some(true);
                    }
                    Some(false) => {
                        detach.skipped += 1;
                        *settled = Some(false);
                    }
                    None => {
                        detach.stopped_short += 1;
                        *settled = Some(false);
                    }
                }
            }
            !detach.in_flight.is_empty()
                && detach
                    .in_flight
                    .values()
                    .all(|(_, settled)| settled.is_some())
        };
        if wave_done {
            self.settle_switch_host_detach_wave();
        }
        true
    }

    /// Handles `Completion::Shortage` for an active [`SwitchHostDetach`] reload owner without
    /// evicting live GPU blocks or preempting requests: stops further reload for `class`.
    fn switch_host_detach_short(&mut self, owner: OwnerId, class: u8, at: u32) -> bool {
        let wave_done = {
            let Some(detach) = self.detaching_host.as_mut() else {
                return false;
            };
            if detach.owner.map(|(_, o)| o) != Some(owner) {
                return false;
            }
            detach.stopped_classes.insert(class);
            if let Some((_, settled)) = detach.in_flight.get_mut(&(class, at)) {
                detach.stopped_short += 1;
                *settled = Some(false);
            }
            !detach.in_flight.is_empty()
                && detach
                    .in_flight
                    .values()
                    .all(|(_, settled)| settled.is_some())
        };
        if wave_done {
            self.settle_switch_host_detach_wave();
        }
        true
    }

    /// Releases positions filled by the completed reload wave so `owner`'s reference drops while
    /// newly loaded shared blocks remain cached on GPU (`refs: 2 -> 1`) and positions `0..` / `1..=`
    /// can be reused by the next wave.
    fn settle_switch_host_detach_wave(&mut self) {
        let (owner, mut positions) = {
            let Some(detach) = self.detaching_host.as_mut() else {
                return;
            };
            let Some((_, owner)) = detach.owner else {
                return;
            };
            let positions: Vec<(u8, u32)> = detach
                .in_flight
                .drain()
                .filter_map(|(pos, (_, settled))| (settled == Some(true)).then_some(pos))
                .collect();
            (owner, positions)
        };
        if positions.is_empty() {
            self.advance_switch_host_detach();
            return;
        }
        positions.sort_unstable();
        let mut runs: Vec<(u8, u32, u32)> = Vec::new();
        for (class, at) in positions {
            match runs.last_mut() {
                Some((last_class, start, count))
                    if *last_class == class && start.checked_add(*count) == Some(at) =>
                {
                    *count += 1;
                }
                _ => runs.push((class, at, 1)),
            }
        }
        if let Some(detach) = self.detaching_host.as_mut() {
            detach.pending_releases = runs.len();
        }
        for (class, at, count) in runs {
            self.pair.submit(runtime::Request::Release {
                owner,
                class,
                at,
                count,
                after: Vec::new(),
            });
        }
    }

    /// Tracks `Request::Release` completion for an active [`SwitchHostDetach`] reload owner.
    fn switch_host_detach_released(&mut self, owner: OwnerId) {
        let ready = {
            let Some(detach) = self.detaching_host.as_mut() else {
                return;
            };
            if detach.owner.map(|(_, o)| o) != Some(owner) || detach.pending_releases == 0 {
                return;
            }
            detach.pending_releases -= 1;
            detach.pending_releases == 0
        };
        if ready {
            self.advance_switch_host_detach();
        }
    }

    /// Detaches the temporary reload owner and, when any block was reloaded onto GPU while not
    /// draining, lists the pool catalogue so `Serving` learns the newly GPU-resident blocks before
    /// `ForgetTier` removes the temporary host tier.
    fn finish_switch_host_detach_loads(&mut self) {
        let (owner, reloaded, skip_catalogue) = {
            let Some(detach) = self.detaching_host.as_mut() else {
                return;
            };
            (
                detach.owner.take(),
                detach.reloaded,
                self.draining.is_some() || self.paused || self.stopped,
            )
        };
        if let Some((home, owner)) = owner {
            self.detaching.insert(owner, home);
            self.pair.submit(runtime::Request::Detach {
                owner,
                after: Vec::new(),
            });
        }
        if reloaded > 0 && !skip_catalogue {
            let prior_catalogues = self
                .listing
                .iter()
                .filter(|listing| matches!(listing, Listing::Catalogue { .. }))
                .count();
            if let Some(detach) = self.detaching_host.as_mut() {
                detach.awaiting_catalogue = Some(prior_catalogues + 1);
            }
            self.list_catalogue(false);
            return;
        }
        if let Some(detach) = self.detaching_host.take() {
            tracing::info!(
                scheduler = self.index,
                reloaded = detach.reloaded,
                skipped = detach.skipped,
                stopped_short = detach.stopped_short,
                elapsed_ms = self
                    .clock
                    .now()
                    .saturating_duration_since(detach.started)
                    .as_secs_f64()
                    * 1e3,
                "finished pre-detach switch-host reload check"
            );
            self.finalize_detach_host(&detach.classes, detach.reply);
        }
    }

    /// Called right after `catalogued(...)` completes a `Listing::Catalogue`: finalizes a waiting
    /// [`SwitchHostDetach`] once its post-reload catalogue listing has been learned.
    fn switch_host_detach_catalogued(&mut self) {
        let done = match self.detaching_host.as_mut() {
            Some(detach) => match detach.awaiting_catalogue.as_mut() {
                Some(remaining) => {
                    *remaining = remaining.saturating_sub(1);
                    *remaining == 0
                }
                None => false,
            },
            None => false,
        };
        if done && let Some(detach) = self.detaching_host.take() {
            tracing::info!(
                scheduler = self.index,
                reloaded = detach.reloaded,
                skipped = detach.skipped,
                stopped_short = detach.stopped_short,
                elapsed_ms = self
                    .clock
                    .now()
                    .saturating_duration_since(detach.started)
                    .as_secs_f64()
                    * 1e3,
                "reloaded switch-host blocks to GPU before detaching temporary host tier"
            );
            self.finalize_detach_host(&detach.classes, detach.reply);
        }
    }

    /// Drops `classes` (or all classes when empty) from `self.switch_hosted`, emits
    /// `Input::ForgetTier` for tier blocks whose classes no longer have a host tier, clears stale
    /// offer tracking, and replies to `Message::DetachHost`.
    fn finalize_detach_host(&mut self, classes: &[u8], reply: Sender<()>) {
        if classes.is_empty() {
            self.switch_hosted.clear();
        } else {
            self.switch_hosted.retain(|c| !classes.contains(c));
        }
        // Abort any unsubmitted queued stores for classes that no longer have an attached host
        // tier so pending eviction-demotions fall back immediately instead of targeting a detached
        // host region.
        let detached_buckets: Vec<(runtime::GroupId, u8)> = self
            .pending_stores
            .keys()
            .copied()
            .filter(|(_, class)| {
                !self.hosted.contains(class) && !self.switch_hosted.contains(class)
            })
            .collect();
        let mut aborted_stores = Vec::new();
        for bucket in detached_buckets {
            if let Some(queue) = self.pending_stores.remove(&bucket) {
                aborted_stores.extend(queue);
            }
        }
        if !aborted_stores.is_empty() {
            self.stored(
                aborted_stores
                    .into_iter()
                    .map(|key| (key, StoreEnd::Failed)),
            );
        }
        // Drop every host-tier block belonging to a class that no longer has any attached host
        // tier (`hosted` or `switch_hosted`), so future arrivals never try to `Load` from a
        // detached host region and subsequent switches actually store recomputed blocks into their
        // fresh host region.
        let digests: Vec<hlse_core::key::Key> = self
            .serving
            .contexts()
            .tier_blocks()
            .filter(|(_, shared)| {
                self.contexts.get(shared.ctx).is_some_and(|class| {
                    !self.hosted.contains(class) && !self.switch_hosted.contains(class)
                })
            })
            .map(|(digest, _)| digest)
            .collect();
        for digest in &digests {
            let key = storage::Key(digest.0);
            self.offered.remove(&key);
            self.unfilled_loaded.remove(&key);
        }
        if !digests.is_empty() {
            self.take(Input::ForgetTier { digests });
            self.perform();
        }
        // If steady-state `hosted` is empty, forget remaining offered keys so a later switch can
        // re-offload blocks into a fresh temporary host region.
        if self.hosted.is_empty() && self.switch_hosted.is_empty() {
            self.offered.clear();
            self.unfilled_loaded.clear();
        }
        let _ = reply.send(());
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::num::NonZeroU32;
    use std::sync::{Arc, Mutex};
    use std::time::Instant;

    use hlse_core::contexts::KeyForm;
    use proto::config::{DeviceKind, KvCacheConfig, SchedulerConfig, WorkerGroupConfig};
    use proto::request::{
        CachePolicy, GenerationFeatures, GenerationLimits, GenerationRequest, MigrationCause,
        MultimodalInputs, Request, RequestId as ProtoRequestId, SamplingParams,
    };
    use storage::runtime::{
        Class, Completion, Context, Group, GroupId, Medium, Open, Opened, Page, Region, Registers,
        Request as PoolRequest, RequestId as PoolRequestId, Segments,
    };
    use storage::{Key, QueuePair};

    use crate::batch::cache::ContextPolicy;
    use crate::batch::capacity::CapturedShapes;
    use crate::batch::{
        BatchOutput, CallOutput, CallStatus, Generations, ScheduleOutput, Shape, StepMode,
        TimingCounters,
    };
    use crate::scheduler::types::tests::{built_in, capacity, tuned};
    use crate::scheduler::{Executor, Message, Scheduler};

    const PAGE: u64 = 4096;

    #[derive(Default)]
    struct TestExecutor {
        submitted: Arc<Mutex<Vec<ScheduleOutput>>>,
        stamped: Arc<Mutex<Vec<PoolRequest>>>,
    }

    impl Executor for TestExecutor {
        fn submit(&self, batch: ScheduleOutput) {
            self.submitted.lock().unwrap().push(batch);
        }

        fn map(&self, _: GroupId, _: u32, _: PoolRequestId, _: Option<PoolRequest>, _: Completion) {
        }

        fn stamp(&self, _: GroupId, requests: Vec<PoolRequest>) {
            self.stamped.lock().unwrap().extend(requests);
        }
    }

    type TestHarness = (
        Scheduler,
        QueuePair,
        Arc<Mutex<Vec<ScheduleOutput>>>,
        Arc<Mutex<Vec<PoolRequest>>>,
    );

    /// Hybrid scheduler with class 0 (`Appended`, arena 0) + class 1 (`Overwritten`, arena 1),
    /// matching hybrid attention + GDN state-checkpoint deployments with `host_tier = false`.
    fn make_hybrid_scheduler() -> TestHarness {
        let mut pool = QueuePair::create(1 << 20, 1).unwrap();
        let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
        let mut scratch = Vec::new();
        while pool.next_request(&mut scratch).unwrap() {}

        let group_id = GroupId(0);
        let layout = Open {
            oldest: storage::runtime::VERSIONS.oldest(),
            newest: Some(storage::runtime::VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: vec![
                Region {
                    name: "kv-appended".to_owned(),
                    tier: Medium::Device,
                    space: "kv-appended".to_owned(),
                    unit_bytes: PAGE,
                    part_bytes: PAGE,
                    reserved: 0,
                    units: 8,
                    limit: 8,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                Region {
                    name: "kv-state".to_owned(),
                    tier: Medium::Device,
                    space: "kv-state".to_owned(),
                    unit_bytes: PAGE,
                    part_bytes: PAGE,
                    reserved: 0,
                    units: 8,
                    limit: 8,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                Region {
                    name: "slots".to_owned(),
                    tier: Medium::Device,
                    space: "slots".to_owned(),
                    unit_bytes: 256,
                    part_bytes: 256,
                    reserved: 0,
                    units: 4,
                    limit: 4,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![
                Class {
                    units: 1,
                    host: None,
                    tensors: [0; 32],
                    encoding: [0; 32],
                    context: Some(Context::Appended { positions: 16 }),
                    pages: vec![(PAGE, 64)],
                },
                Class {
                    units: 1,
                    host: None,
                    tensors: [0; 32],
                    encoding: [0; 32],
                    context: Some(Context::Overwritten),
                    pages: vec![(PAGE, 64)],
                },
                Class {
                    units: 0,
                    host: None,
                    tensors: [0; 32],
                    encoding: [0; 32],
                    context: None,
                    pages: Vec::new(),
                },
            ],
            trajectory: 1,
            groups: vec![Group {
                id: group_id,
                memory: "memory".to_owned(),
                slots: 16,
                regions: vec![vec![0], vec![1], Vec::new()],
                receives: Vec::new(),
                parts: Vec::new(),
            }],
            schedulers: vec![vec![group_id]],
        };
        let opened = Opened {
            regions: vec![(0, 8), (1, 8), (2, 4)],
            segments: vec![
                Segments::default(),
                Segments::default(),
                Segments::default(),
            ],
            limits: vec![8, 8, 4],
            registers: vec![Registers { completed: vec![0] }],
            session: 1,
            version: Some(storage::runtime::VERSIONS.newest()),
            transports: Vec::new(),
        };

        let mut cap = capacity();
        cap.kv_cache = Some(KvCacheConfig {
            block_size: NonZeroU32::new(16),
            host_tier: false,
            ..KvCacheConfig::default()
        });
        cap.cache_groups = vec![
            (ContextPolicy::append(), 16),
            (ContextPolicy::overwrite(), 16),
        ];
        cap.functions.insert("prefill".to_owned(), 16);
        cap.functions.insert("decode".to_owned(), 16);
        cap.buckets = CapturedShapes::from(vec![
            Shape::prefill(16, 64, StepMode::PREFILL_GREEDY),
            Shape::prefill(16, 64, StepMode::PREFILL_WRITE),
            Shape::prefill(16, 64, StepMode::PREFILL_OUTPUT),
            Shape::decode(16, true),
            Shape::decode(16, false),
        ]);
        let group_cfg = WorkerGroupConfig::data_parallel(
            &["localhost".to_owned()],
            DeviceKind::Cpu,
            1,
            1,
            2,
            BTreeMap::new(),
        )
        .remove(0);

        let executor = TestExecutor::default();
        let submitted = Arc::clone(&executor.submitted);
        let stamped = Arc::clone(&executor.stamped);
        let (out_tx, _out_rx) = crossbeam_channel::unbounded();
        let sched = Scheduler::new(
            SchedulerConfig::default(),
            GenerationLimits {
                features: GenerationFeatures::UNDERSTANDING,
                ..GenerationLimits::default()
            },
            &layout,
            &opened,
            0,
            engine,
            vec![(group_cfg, cap)],
            built_in(),
            Box::new(executor),
            out_tx,
            Arc::new(Generations::new(1, 1)),
            tuned(),
        )
        .expect("hybrid scheduler builds on CPU");
        (sched, pool, submitted, stamped)
    }

    fn flush_stamped(sched: &mut Scheduler, stamped: &Arc<Mutex<Vec<PoolRequest>>>) {
        let reqs: Vec<PoolRequest> = std::mem::take(&mut *stamped.lock().unwrap());
        if !reqs.is_empty() {
            sched.apply(Message::Submit(reqs));
            sched.step();
        }
    }

    fn drain_requests(pool: &mut QueuePair) -> Vec<(PoolRequestId, PoolRequest)> {
        let mut out = Vec::new();
        let mut record = Vec::new();
        while pool.next_request(&mut record).unwrap() {
            out.push(PoolRequest::decode(&record).unwrap());
        }
        out
    }

    fn push_completion(pool: &mut QueuePair, id: PoolRequestId, completion: Completion) {
        let mut record = Vec::new();
        completion.encode(id, &mut record);
        assert!(pool.complete(&record).unwrap());
    }

    fn finish_listing(
        sched: &mut Scheduler,
        pool: &mut QueuePair,
        keys: Vec<(Key, u8, u16, u8, u64, u64)>,
    ) {
        sched.step();
        for (id, req) in drain_requests(pool) {
            if matches!(req, PoolRequest::List) {
                push_completion(pool, id, Completion::Listing { keys: keys.clone() });
            }
        }
        sched.step();
        let _ = drain_requests(pool);
    }

    fn gen_request(id: u64, prompt: Vec<u32>) -> Request {
        Request::Generation(Box::new(GenerationRequest {
            request_id: ProtoRequestId(id),
            trace: 0,
            prompt_token_ids: prompt,
            multimodal_inputs: MultimodalInputs::default(),
            sampling: SamplingParams::default(),
            max_und_tokens: 8,
            priority: 0,
            cache: CachePolicy::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: None,
            extras: Default::default(),
        }))
    }

    /// Discovers the exact prefix (class 0) and overwritten snapshot (class 1) block keys that
    /// `Serving` derives for `prompt` (24 tokens -> block 0 of 16 tokens) by running one prefill
    /// step on a scratch hybrid scheduler.
    fn derive_hybrid_block_keys(prompt: &[u32]) -> (Key, Key) {
        let (mut sched, mut pool, submitted, stamped) = make_hybrid_scheduler();
        finish_listing(&mut sched, &mut pool, Vec::new());

        sched.apply(Message::AddRequest(
            gen_request(1, prompt.to_vec()),
            NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
        let mut seen = Vec::new();
        let batch = loop {
            sched.step();
            if let Some(batch) = submitted.lock().unwrap().pop() {
                break batch;
            }
            let reqs = drain_requests(&mut pool);
            let mut progressed = false;
            for (id, req) in reqs {
                seen.push(req.clone());
                match req {
                    PoolRequest::Attach { .. } => {
                        push_completion(&mut pool, id, Completion::Attached { slot: 0 });
                        progressed = true;
                    }
                    PoolRequest::Grow { items, .. } => {
                        for (owner, reaches) in items {
                            let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                            let blocks: Vec<(u8, u32, Vec<Page>)> = reaches
                                .iter()
                                .flat_map(|&(class, through)| {
                                    (0..through).map(move |at| {
                                        (
                                            class,
                                            at,
                                            vec![Page {
                                                arena: u32::from(class),
                                                offset: u64::from(at) * PAGE,
                                                bytes: PAGE,
                                            }],
                                        )
                                    })
                                })
                                .collect();
                            push_completion(
                                &mut pool,
                                id,
                                Completion::Place {
                                    owner,
                                    through,
                                    blocks,
                                },
                            );
                        }
                        progressed = true;
                    }
                    _ => {}
                }
            }
            assert!(
                progressed,
                "prefill batch submitted; saw pool requests {seen:?}"
            );
        };
        sched.apply(Message::Output(
            batch,
            Ok(BatchOutput {
                calls: vec![CallOutput {
                    status: CallStatus::Ok,
                    error_code: None,
                    error_message: None,
                    tokens: vec![77],
                    committed: 24,
                    token_logprobs: Vec::new(),
                    prompt_logprobs: Vec::new(),
                    media_output: None,
                }],
                timing: TimingCounters::default(),
                forward_stats: None,
            }),
        ));
        sched.step();
        flush_stamped(&mut sched, &stamped);
        let reqs = drain_requests(&mut pool);
        let key_prefix = reqs
            .iter()
            .find_map(|(_, req)| match *req {
                PoolRequest::Commit { class: 0, key, .. } => Some(key),
                _ => None,
            })
            .expect("class 0 prefix commit");
        let key_snapshot = reqs
            .iter()
            .find_map(|(_, req)| match *req {
                PoolRequest::Commit { class: 1, key, .. } => Some(key),
                _ => None,
            })
            .expect("class 1 overwritten snapshot commit");
        (key_prefix, key_snapshot)
    }

    #[test]
    fn catalogue_learns_overwritten_host_tier_blocks_as_snapshot_and_matches_arrival() {
        let prompt: Vec<u32> = (100..124).collect();
        let (key_prefix, key_snapshot) = derive_hybrid_block_keys(&prompt);

        let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
        finish_listing(&mut sched, &mut pool, Vec::new());

        // Attach temporary switch host tier for both appended (0) and overwritten (1) classes.
        let (tx, rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::AttachHost(vec![0, 1], None, tx));
        sched.step();
        assert_eq!(rx.try_recv(), Ok(()));

        // Relist catalogue where BOTH blocks exist ONLY on the host tier (`held = 0, hosts = 1`).
        sched.apply(Message::Relist);
        finish_listing(
            &mut sched,
            &mut pool,
            vec![(key_prefix, 0, 16, 0, 0, 1), (key_snapshot, 1, 16, 0, 0, 1)],
        );

        let snapshot_entry = sched
            .serving
            .contexts()
            .tier_blocks()
            .find(|(digest, _)| digest.0 == key_snapshot.0)
            .expect("overwritten host block learned in tier_blocks");
        assert_eq!(
            snapshot_entry.1.form,
            KeyForm::Snapshot,
            "overwritten host-tier block must be tagged KeyForm::Snapshot, not KeyForm::Prefix"
        );

        // Admit an arrival with the matching prompt: answer `Attach` and each `Request::Load`
        // (`Pair::post` serializes `Request::Load` one at a time against the completion ring
        // budget) and verify BOTH class 0 and overwritten class 1 are loaded from the host tier.
        sched.apply(Message::AddRequest(
            gen_request(2, prompt),
            NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
        let mut loaded_classes: Vec<(u8, Key)> = Vec::new();
        for _ in 0..4 {
            sched.step();
            let batch = drain_requests(&mut pool);
            let mut progressed = false;
            for (id, req) in batch {
                match req {
                    PoolRequest::Attach { .. } => {
                        push_completion(&mut pool, id, Completion::Attached { slot: 0 });
                        progressed = true;
                    }
                    PoolRequest::Load { class, keys, .. } => {
                        loaded_classes.push((class, keys[0]));
                        push_completion(&mut pool, id, Completion::Loaded);
                        progressed = true;
                    }
                    _ => {}
                }
            }
            if !progressed {
                break;
            }
        }
        assert!(
            loaded_classes.contains(&(0, key_prefix)),
            "arrival must load appended prefix block from host tier: {loaded_classes:?}"
        );
        assert!(
            loaded_classes.contains(&(1, key_snapshot)),
            "arrival must match and load overwritten snapshot from host tier: {loaded_classes:?}"
        );
    }

    #[test]
    fn detach_host_reloads_snapshots_then_prefixes_relists_and_forgets_tier() {
        let (mut sched, mut pool, _, stamped) = make_hybrid_scheduler();
        finish_listing(&mut sched, &mut pool, Vec::new());

        let (tx, rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::AttachHost(vec![0, 1], None, tx));
        sched.step();
        assert_eq!(rx.try_recv(), Ok(()));

        let key_prefix = Key([0x11; 32]);
        let key_snapshot = Key([0x22; 32]);
        sched.apply(Message::Relist);
        finish_listing(
            &mut sched,
            &mut pool,
            vec![(key_prefix, 0, 16, 0, 0, 1), (key_snapshot, 1, 16, 0, 0, 1)],
        );

        // Begin `Message::DetachHost`: must reload host-only blocks (overwritten snapshot class 1
        // FIRST, then appended prefix class 0) before replying.
        let (detach_tx, detach_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::DetachHost(vec![0, 1], detach_tx));
        sched.step();
        assert!(
            detach_rx.try_recv().is_err(),
            "DetachHost must wait until pre-detach GPU reload and relist finish"
        );

        // Wave 1: temporary owner attaches first, then `Pair` releases Wave 1's `Request::Load`
        // for overwritten snapshot (class 1, at = 1) ahead of appended prefix (class 0).
        let mut wave1 = drain_requests(&mut pool);
        let temp_owner = wave1
            .iter()
            .find_map(|(id, req)| match *req {
                PoolRequest::Attach { owner, .. } => {
                    push_completion(&mut pool, *id, Completion::Attached { slot: 0 });
                    Some(owner)
                }
                _ => None,
            })
            .expect("DetachHost attaches temporary reload owner");
        sched.step();
        wave1.extend(drain_requests(&mut pool));
        let snap_load_id = wave1
            .iter()
            .find_map(|(id, req)| match req {
                PoolRequest::Attach { .. } => None,
                PoolRequest::Load {
                    owner,
                    class: 1,
                    at: 1,
                    keys,
                } if *owner == temp_owner && *keys == vec![key_snapshot] => Some(*id),
                other => panic!("unexpected wave 1 request before snapshot loads: {other:?}"),
            })
            .expect("Wave 1 must prioritize overwritten KeyForm::Snapshot block");

        // Complete snapshot H2D copy (`Copy` -> `Finish -> Loaded`).
        push_completion(
            &mut pool,
            snap_load_id,
            Completion::Copy {
                group: GroupId(0),
                keys: vec![key_snapshot],
                from: Vec::new(),
                to: Vec::new(),
                encodings: None,
                parts: Vec::new(),
            },
        );
        sched.step();
        let _ = drain_requests(&mut pool);
        sched.apply(Message::Submit(vec![PoolRequest::Finish {
            copy: snap_load_id,
            ok: true,
            after: Vec::new(),
        }]));
        sched.step();
        let finish_id = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(id, req)| matches!(req, PoolRequest::Finish { .. }).then_some(id))
            .expect("Finish submitted for snapshot load");
        push_completion(&mut pool, finish_id, Completion::Loaded);
        sched.step();
        flush_stamped(&mut sched, &stamped);

        // Wave 1 releases `(temp_owner, class=1, at=1, count=1)` keeping the block cached on GPU.
        let rel1_id = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(id, req)| {
                matches!(
                    req,
                    PoolRequest::Release {
                        owner,
                        class: 1,
                        at: 1,
                        count: 1,
                        ..
                    } if owner == temp_owner
                )
                .then_some(id)
            })
            .expect("Wave 1 releases reloaded snapshot position");
        push_completion(&mut pool, rel1_id, Completion::Done);
        sched.step();

        // Wave 2: loads appended prefix block (`class = 0, at = 0`).
        let pref_load_id = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(id, req)| {
                matches!(
                    req,
                    PoolRequest::Load {
                        owner,
                        class: 0,
                        at: 0,
                        ref keys,
                    } if owner == temp_owner && *keys == vec![key_prefix]
                )
                .then_some(id)
            })
            .expect("Wave 2 loads appended prefix block");
        push_completion(
            &mut pool,
            pref_load_id,
            Completion::Copy {
                group: GroupId(0),
                keys: vec![key_prefix],
                from: Vec::new(),
                to: Vec::new(),
                encodings: None,
                parts: Vec::new(),
            },
        );
        sched.step();
        let _ = drain_requests(&mut pool);
        sched.apply(Message::Submit(vec![PoolRequest::Finish {
            copy: pref_load_id,
            ok: true,
            after: Vec::new(),
        }]));
        sched.step();
        let finish2_id = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(id, req)| matches!(req, PoolRequest::Finish { .. }).then_some(id))
            .expect("Finish submitted for prefix load");
        push_completion(&mut pool, finish2_id, Completion::Loaded);
        sched.step();
        flush_stamped(&mut sched, &stamped);
        let rel2_id = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(id, req)| {
                matches!(
                    req,
                    PoolRequest::Release {
                        owner,
                        class: 0,
                        at: 0,
                        count: 1,
                        ..
                    } if owner == temp_owner
                )
                .then_some(id)
            })
            .expect("Wave 2 releases reloaded prefix position");
        push_completion(&mut pool, rel2_id, Completion::Done);
        sched.step();
        flush_stamped(&mut sched, &stamped);

        // After all waves: scheduler submits `Request::List` before `ForgetTier` (which consumes
        // the completion ring budget while outstanding, holding the stamped `Request::Detach` in
        // `Pair::held` until `Completion::Listing` completes).
        let finalize_reqs = drain_requests(&mut pool);
        let list_id = finalize_reqs
            .iter()
            .find_map(|(id, req)| matches!(req, PoolRequest::List).then_some(*id))
            .expect("DetachHost lists catalogue before ForgetTier");
        push_completion(
            &mut pool,
            list_id,
            Completion::Listing {
                keys: vec![(key_prefix, 0, 16, 0, 1, 1), (key_snapshot, 1, 16, 0, 1, 1)],
            },
        );
        sched.step();
        flush_stamped(&mut sched, &stamped);

        let after_list_reqs = drain_requests(&mut pool);
        let detach_id = finalize_reqs
            .iter()
            .chain(after_list_reqs.iter())
            .find_map(|(id, req)| {
                matches!(req, PoolRequest::Detach { owner, .. } if *owner == temp_owner)
                    .then_some(*id)
            })
            .unwrap_or_else(|| {
                panic!(
                    "DetachHost detaches temporary reload owner {temp_owner:?}; \
                     finalize_reqs={finalize_reqs:?}, after_list_reqs={after_list_reqs:?}"
                )
            });
        push_completion(&mut pool, detach_id, Completion::Done);
        sched.step();

        assert_eq!(
            detach_rx.try_recv(),
            Ok(()),
            "DetachHost replies once post-reload catalogue has been learned and tier forgotten"
        );
        assert_eq!(
            sched.groups[0].held, 0,
            "temporary reload owner's slot must be returned after Detach completes"
        );
        assert!(sched.switch_hosted.is_empty());
        assert_eq!(
            sched.serving.contexts().tier_blocks().len(),
            0,
            "host tier blocks must be forgotten after DetachHost"
        );
        let gpu_keys: Vec<Key> = sched
            .serving
            .contexts()
            .shared_blocks(0)
            .filter_map(|(digest, shared)| shared.id.map(|_| Key(digest.0)))
            .collect();
        assert!(
            gpu_keys.contains(&key_snapshot) && gpu_keys.contains(&key_prefix),
            "both reloaded blocks must remain learned on GPU after DetachHost: {gpu_keys:?}"
        );
    }

    #[test]
    fn detach_host_stops_cleanly_on_shortage_and_skips_reload_when_draining() {
        // (a) Shortage stops reload cleanly without evicting GPU cache or hanging.
        let (mut sched, mut pool, _, stamped) = make_hybrid_scheduler();
        finish_listing(&mut sched, &mut pool, Vec::new());

        let (tx, rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::AttachHost(vec![0], None, tx));
        sched.step();
        assert_eq!(rx.try_recv(), Ok(()));

        let k1 = Key([0x31; 32]);
        let k2 = Key([0x32; 32]);
        sched.apply(Message::Relist);
        finish_listing(
            &mut sched,
            &mut pool,
            vec![(k1, 0, 16, 0, 0, 1), (k2, 0, 16, 0, 0, 1)],
        );

        let (detach_tx, detach_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::DetachHost(vec![0], detach_tx));
        sched.step();
        let mut temp_owner = None;
        for (id, req) in drain_requests(&mut pool) {
            if let PoolRequest::Attach { owner, .. } = req {
                temp_owner = Some(owner);
                push_completion(&mut pool, id, Completion::Attached { slot: 0 });
            }
        }
        let temp_owner = temp_owner.expect("temporary owner attached");
        // Wave 1 may contain multiple `Request::Load`s (up to `copy_budget` / free capacity);
        // answer every load in the wave with `Shortage` and confirm no second wave is issued.
        let mut saw_load = 0usize;
        let mut cleanup = Vec::new();
        for _ in 0..4 {
            sched.step();
            flush_stamped(&mut sched, &stamped);
            let batch = drain_requests(&mut pool);
            let mut answered_load = false;
            for (id, req) in batch {
                if let PoolRequest::Load { owner, .. } = req {
                    saw_load += 1;
                    answered_load = true;
                    push_completion(&mut pool, id, Completion::Shortage { owner: Some(owner) });
                } else {
                    cleanup.push((id, req));
                }
            }
            if !answered_load && !cleanup.is_empty() {
                break;
            }
        }
        assert!(
            saw_load > 0,
            "expected at least one pre-detach Request::Load"
        );
        assert!(
            cleanup.iter().any(
                |(_, req)| matches!(req, PoolRequest::Detach { owner, .. } if *owner == temp_owner)
            ),
            "Shortage must immediately detach temporary owner: {cleanup:?}"
        );
        assert!(
            !cleanup
                .iter()
                .any(|(_, req)| matches!(req, PoolRequest::Evict { .. })),
            "pre-detach reload Shortage must never evict existing GPU blocks: {cleanup:?}"
        );
        assert_eq!(detach_rx.try_recv(), Ok(()));
        assert!(sched.switch_hosted.is_empty());
        assert_eq!(sched.serving.contexts().tier_blocks().len(), 0);

        // (b) When draining, `DetachHost` skips reload completely and replies at once.
        let (mut sched2, mut pool2, _, _) = make_hybrid_scheduler();
        finish_listing(&mut sched2, &mut pool2, Vec::new());

        let (tx2, rx2) = crossbeam_channel::bounded(1);
        sched2.apply(Message::AttachHost(vec![0], None, tx2));
        sched2.step();
        assert_eq!(rx2.try_recv(), Ok(()));

        sched2.apply(Message::Relist);
        finish_listing(&mut sched2, &mut pool2, vec![(k1, 0, 16, 0, 0, 1)]);

        let (drain_tx, _drain_rx) = crossbeam_channel::bounded(1);
        sched2.apply(Message::Drain(
            MigrationCause::Drain,
            Some(Instant::now()),
            false,
            false,
            drain_tx,
        ));
        sched2.step();
        let _ = drain_requests(&mut pool2);

        let (detach_tx2, detach_rx2) = crossbeam_channel::bounded(1);
        sched2.apply(Message::DetachHost(vec![0], detach_tx2));
        sched2.step();
        let drain_reqs = drain_requests(&mut pool2);
        assert!(
            !drain_reqs.iter().any(|(_, req)| matches!(
                req,
                PoolRequest::Attach { .. } | PoolRequest::Load { .. }
            )),
            "draining scheduler must skip pre-detach host reload: {drain_reqs:?}"
        );
        assert_eq!(detach_rx2.try_recv(), Ok(()));
        assert!(sched2.switch_hosted.is_empty());
        assert_eq!(sched2.serving.contexts().tier_blocks().len(), 0);
    }

    #[test]
    fn eviction_demotes_unheld_blocks_to_switch_host_and_falls_back_on_shortage() {
        use super::super::reserve::EvictOutcome;
        let prompt_a: Vec<u32> = (100..124).collect();
        let prompt_b: Vec<u32> = (200..224).collect();
        let prompt_c: Vec<u32> = (300..324).collect();
        let (prefix_a, snap_a) = derive_hybrid_block_keys(&prompt_a);
        let (_prefix_b, snap_b) = derive_hybrid_block_keys(&prompt_b);
        let (_prefix_c, snap_c) = derive_hybrid_block_keys(&prompt_c);

        let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
        finish_listing(&mut sched, &mut pool, Vec::new());

        // Attach temporary switch host tier for classes 0 and 1.
        let (tx, rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::AttachHost(vec![0, 1], None, tx));
        sched.step();
        assert_eq!(rx.try_recv(), Ok(()));

        // Seed all blocks as device-only (`held = 1, hosts = 0`).
        sched.apply(Message::Relist);
        finish_listing(
            &mut sched,
            &mut pool,
            vec![
                (prefix_a, 0, 16, 0, 1, 0),
                (snap_a, 1, 16, 0, 1, 0),
                (snap_b, 1, 16, 0, 1, 0),
                (snap_c, 1, 16, 0, 1, 0),
            ],
        );

        let id_snap_a = sched.blocks.id_of(&snap_a).expect("snap_a tracked");
        let id_snap_b = sched.blocks.id_of(&snap_b).expect("snap_b tracked");
        let id_snap_c = sched.blocks.id_of(&snap_c).expect("snap_c tracked");

        // (1) Non-superseded full snapshot demotes to temporary switch host instead of direct
        // `Request::Evict`: `Request::Store` is emitted and `returning()` stays true while in
        // flight.
        assert_eq!(
            sched.evict_or_demote_block(id_snap_a),
            EvictOutcome::Demoting
        );
        // Repeating on the same in-flight key stays `Demoting` without submitting a duplicate store.
        assert_eq!(
            sched.evict_or_demote_block(id_snap_a),
            EvictOutcome::Demoting
        );
        sched.flush_stores();
        sched.flush_evicts();
        sched.step();
        assert!(sched.returning());
        let reqs = drain_requests(&mut pool);
        let store_a = reqs
            .iter()
            .find_map(|(id, req)| match req {
                PoolRequest::Store { keys, tier, .. }
                    if *tier == Medium::Host && keys.contains(&snap_a) =>
                {
                    Some(*id)
                }
                _ => None,
            })
            .expect("eviction must offload unheld snapshot via Request::Store");
        assert!(
            !reqs.iter().any(
                |(_, req)| matches!(req, PoolRequest::Evict { keys } if keys.contains(&snap_a))
            ),
            "must not evict from device before host store completes: {reqs:?}"
        );

        // Once the pool reports `Stored`, the block stays in the host tier and evicts from GPU.
        push_completion(
            &mut pool,
            store_a,
            Completion::Stored { keys: vec![snap_a] },
        );
        sched.step();
        let evict_reqs = drain_requests(&mut pool);
        assert!(
            evict_reqs.iter().any(
                |(_, req)| matches!(req, PoolRequest::Evict { keys } if keys.contains(&snap_a))
            ),
            "device copy must evict after host store lands: {evict_reqs:?}"
        );
        assert!(
            sched
                .serving
                .contexts()
                .tier_blocks()
                .any(|(digest, _)| digest.0 == snap_a.0),
            "host tier must preserve demoted snapshot"
        );
        assert!(sched.blocks.id_of(&snap_a).is_none());

        // (2) When the host tier is full (`Completion::Shortage`), eviction-demotion falls back to
        // direct `Request::Evict` so GPU eviction always makes forward progress without livelock.
        assert_eq!(
            sched.evict_or_demote_block(id_snap_b),
            EvictOutcome::Demoting
        );
        sched.flush_stores();
        sched.step();
        let reqs_b = drain_requests(&mut pool);
        let store_b = reqs_b
            .iter()
            .find_map(|(id, req)| match req {
                PoolRequest::Store { keys, .. } if keys.contains(&snap_b) => Some(*id),
                _ => None,
            })
            .expect("snap_b store submitted");
        push_completion(&mut pool, store_b, Completion::Shortage { owner: None });
        sched.step();
        let fallback_reqs = drain_requests(&mut pool);
        assert!(
            fallback_reqs.iter().any(
                |(_, req)| matches!(req, PoolRequest::Evict { keys } if keys.contains(&snap_b))
            ),
            "host-full Shortage must fall back to direct device Evict: {fallback_reqs:?}"
        );
        assert!(sched.blocks.id_of(&snap_b).is_none());

        // (3) Superseded decode checkpoints bypass host offload and reclaim directly via Evict.
        sched.blocks.supersede(id_snap_c);
        assert_eq!(
            sched.evict_or_demote_block(id_snap_c),
            EvictOutcome::Evicted
        );
        sched.flush_stores();
        sched.flush_evicts();
        sched.step();
        let reqs_c = drain_requests(&mut pool);
        assert!(
            !reqs_c.iter().any(
                |(_, req)| matches!(req, PoolRequest::Store { keys, .. } if keys.contains(&snap_c))
            ),
            "superseded decode checkpoint must not waste host tier bandwidth: {reqs_c:?}"
        );
        assert!(
            reqs_c.iter().any(
                |(_, req)| matches!(req, PoolRequest::Evict { keys } if keys.contains(&snap_c))
            ),
            "superseded decode checkpoint must evict directly: {reqs_c:?}"
        );
    }

    /// Background D2H `Request::Store` copies (`Completion::Copy`) must piggyback on active decode
    /// batches while `in_flight > 0` (avoiding synchronous empty-carrier waits that block
    /// `Job::Stamp` on the worker thread), and must emit an empty carrier immediately once the
    /// group becomes idle (`in_flight == 0`) so offload/drain never deadlocks.
    #[test]
    fn background_store_copy_piggybacks_on_active_decode_and_carries_when_idle() {
        let (mut sched, mut pool, submitted, _stamped) = make_hybrid_scheduler();
        sched.groups[0].config.queue_depth = 2;
        finish_listing(&mut sched, &mut pool, Vec::new());

        let (host_tx, host_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::AttachHost(vec![0], None, host_tx));
        sched.step();
        assert_eq!(host_rx.try_recv(), Ok(()));

        // Learn one cached block in class 0 and trigger a host-tier `DemoteUnheld` store.
        let key = Key([0x42; 32]);
        sched.apply(Message::Relist);
        sched.step();
        let list_id = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(id, req)| matches!(req, PoolRequest::List).then_some(id))
            .expect("Relist submits Request::List");
        push_completion(
            &mut pool,
            list_id,
            Completion::Listing {
                keys: vec![(key, 0, 16, 0, 1, 0)],
            },
        );
        sched.step();
        let _ = drain_requests(&mut pool);

        let (demote_tx, _demote_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::DemoteUnheld(0, vec![key], demote_tx));
        sched.step();
        let store_id = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(id, req)| {
                matches!(
                    req,
                    PoolRequest::Store {
                        ref keys,
                        tier: Medium::Host,
                        ..
                    } if keys.contains(&key)
                )
                .then_some(id)
            })
            .expect("DemoteUnheld submits Request::Store");

        // (1) While a real decode batch is in flight (`in_flight == 1 < depth == 2`), answering
        //     `Request::Store` with `Completion::Copy` must NOT launch an empty carrier batch.
        sched.groups[0].in_flight = 1;
        submitted.lock().unwrap().clear();
        push_completion(
            &mut pool,
            store_id,
            Completion::Copy {
                group: GroupId(0),
                keys: vec![key],
                from: Vec::new(),
                to: Vec::new(),
                encodings: None,
                parts: Vec::new(),
            },
        );
        sched.step();
        assert!(
            submitted.lock().unwrap().is_empty(),
            "background Store copy must piggyback while in_flight > 0 instead of launching an empty carrier"
        );
        assert_eq!(
            sched.pending_carriers.get(&GroupId(0)),
            Some(&false),
            "pending_carriers must stay non-urgent while waiting for next real batch or idle"
        );

        // (2) Once the group becomes idle (`in_flight == 0`), the very next step launches one
        //     empty carrier batch so background host stores drain with zero deadlock.
        sched.groups[0].in_flight = 0;
        sched.step();
        let batches = submitted.lock().unwrap();
        assert_eq!(
            batches.len(),
            1,
            "idle group must immediately launch one empty carrier batch for pending Store copy"
        );
        assert_eq!(batches[0].shape.rows, 0);
        assert!(!sched.pending_carriers.contains_key(&GroupId(0)));
    }

    /// Slab-granularity (`2 MiB`) page size for dual-arena tests so the built-in `slab` allocator
    /// models exact whole-slab room on `kv-rw` and `kv-ro`.
    const DUAL_SEG: u64 = 2 << 20;

    /// Dual-arena hybrid scheduler where both class 0 (`Appended`) and class 1 (`Overwritten`)
    /// share dual arenas `[kv-rw (0), kv-ro (1)]` of `rw_units` / `ro_units` 2 MiB slabs each,
    /// with `host_tier = false`.
    fn make_dual_hybrid_scheduler(rw_units: u32, ro_units: u32) -> TestHarness {
        let mut pool = QueuePair::create(1 << 20, 1).unwrap();
        let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
        let mut scratch = Vec::new();
        while pool.next_request(&mut scratch).unwrap() {}

        let group_id = GroupId(0);
        let limit = rw_units.saturating_add(ro_units).max(16);
        let layout = Open {
            oldest: storage::runtime::VERSIONS.oldest(),
            newest: Some(storage::runtime::VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: vec![
                Region {
                    name: "kv-rw".to_owned(),
                    tier: Medium::Device,
                    space: "kv".to_owned(),
                    unit_bytes: DUAL_SEG,
                    part_bytes: DUAL_SEG,
                    reserved: 0,
                    units: rw_units,
                    limit,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                Region {
                    name: "kv-ro".to_owned(),
                    tier: Medium::Device,
                    space: "kv".to_owned(),
                    unit_bytes: DUAL_SEG,
                    part_bytes: DUAL_SEG,
                    reserved: 0,
                    units: ro_units,
                    limit,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                Region {
                    name: "slots".to_owned(),
                    tier: Medium::Device,
                    space: "slots".to_owned(),
                    unit_bytes: 256,
                    part_bytes: 256,
                    reserved: 0,
                    units: 4,
                    limit: 4,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![
                Class {
                    units: 1,
                    host: None,
                    tensors: [0; 32],
                    encoding: [0; 32],
                    context: Some(Context::Appended { positions: 16 }),
                    pages: vec![(DUAL_SEG, 64)],
                },
                Class {
                    units: 1,
                    host: None,
                    tensors: [1; 32],
                    encoding: [1; 32],
                    context: Some(Context::Overwritten),
                    pages: vec![(DUAL_SEG, 64)],
                },
                Class {
                    units: 0,
                    host: None,
                    tensors: [0; 32],
                    encoding: [0; 32],
                    context: None,
                    pages: Vec::new(),
                },
            ],
            trajectory: 1,
            groups: vec![Group {
                id: group_id,
                memory: "memory".to_owned(),
                slots: 16,
                regions: vec![vec![0, 1], vec![0, 1], Vec::new()],
                receives: Vec::new(),
                parts: Vec::new(),
            }],
            schedulers: vec![vec![group_id]],
        };
        let opened = Opened {
            regions: vec![(0, rw_units), (1, ro_units), (2, 4)],
            segments: vec![
                Segments::default(),
                Segments::default(),
                Segments::default(),
            ],
            limits: vec![limit, limit, 4],
            registers: vec![Registers { completed: vec![0] }],
            session: 1,
            version: Some(storage::runtime::VERSIONS.newest()),
            transports: Vec::new(),
        };

        let mut cap = capacity();
        cap.kv_cache = Some(KvCacheConfig {
            block_size: NonZeroU32::new(16),
            host_tier: false,
            ..KvCacheConfig::default()
        });
        cap.cache_groups = vec![
            (ContextPolicy::append(), 16),
            (ContextPolicy::overwrite(), 16),
        ];
        cap.functions.insert("prefill".to_owned(), 16);
        cap.functions.insert("decode".to_owned(), 16);
        cap.buckets = CapturedShapes::from(vec![
            Shape::prefill(16, 64, StepMode::PREFILL_GREEDY),
            Shape::prefill(16, 64, StepMode::PREFILL_WRITE),
            Shape::prefill(16, 64, StepMode::PREFILL_OUTPUT),
            Shape::decode(16, true),
            Shape::decode(16, false),
        ]);
        let group_cfg = WorkerGroupConfig::data_parallel(
            &["localhost".to_owned()],
            DeviceKind::Cpu,
            1,
            1,
            2,
            BTreeMap::new(),
        )
        .remove(0);

        let executor = TestExecutor::default();
        let submitted = Arc::clone(&executor.submitted);
        let stamped = Arc::clone(&executor.stamped);
        let (out_tx, _out_rx) = crossbeam_channel::unbounded();
        let sched = Scheduler::new(
            SchedulerConfig::default(),
            GenerationLimits {
                features: GenerationFeatures::UNDERSTANDING,
                ..GenerationLimits::default()
            },
            &layout,
            &opened,
            0,
            engine,
            vec![(group_cfg, cap)],
            built_in(),
            Box::new(executor),
            out_tx,
            Arc::new(Generations::new(1, 1)),
            tuned(),
        )
        .expect("dual hybrid scheduler builds on CPU");
        (sched, pool, submitted, stamped)
    }

    fn chain_for_prompt(sched: &Scheduler, prompt: &[u32]) -> hlse_core::contexts::Chained {
        let contexts = sched.serving.contexts();
        hlse_core::contexts::Chained::new(
            sched.key_root(0).to_vec(),
            prompt.to_vec(),
            Vec::new(),
            sched.block_size,
            contexts.version(),
            contexts.decls(),
        )
        .expect("chained digests for hybrid prompt")
    }

    /// Registers an active in-place adopted continuation holding `shared_blocks` in context 0 so
    /// tests can exercise post-import eviction and detach paths before any new arrival arrives.
    fn register_adopted_continuation(
        sched: &mut Scheduler,
        id: u64,
        prompt: Vec<u32>,
        shared_blocks: &[Key],
    ) {
        let req_id = ProtoRequestId(id);
        let Request::Generation(req) = gen_request(id, prompt) else {
            unreachable!();
        };
        let mut entry = crate::scheduler::entry::Entry::new(*req, 1, Instant::now(), 16, false);
        for (idx, &key) in shared_blocks.iter().enumerate() {
            entry.shared.insert((0, idx), key);
        }
        sched.cache.insert(req_id, entry);
        sched.homes.insert(req_id, 0);
        let entries: Vec<(usize, usize, Key)> = shared_blocks
            .iter()
            .enumerate()
            .map(|(idx, &key)| (0, idx, key))
            .collect();
        sched.track_adopted_holders(req_id, 0, &entries);
    }

    /// A resident overwritten snapshot shallower than the exact shared-prefix branch boundary
    /// (e.g. `k = 2` inside a 4-block shared prefix) must be anchored on both lazy post-import
    /// eviction (`AdoptedHolders`, before any new arrival) and host-tier arrival anchoring, so
    /// LRU eviction recycles ordinary cold snapshots first and subsequent arrivals still hit the
    /// shared prefix instead of dropping to `0`.
    #[test]
    fn non_boundary_shared_prefix_snapshot_anchored_and_preserved_across_eviction() {
        use super::super::reserve::{ClassRoom, Places};

        let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
        finish_listing(&mut sched, &mut pool, Vec::new());

        let shared_prefix: Vec<u32> = (100..164).collect();
        let mut prompt_a = shared_prefix.clone();
        prompt_a.extend(1000..1024);
        let mut prompt_b = shared_prefix.clone();
        prompt_b.extend(2000..2024);
        let mut prompt_c = shared_prefix.clone();
        prompt_c.extend(3000..3024);
        let cold_1: Vec<u32> = (5000..5024).collect();
        let cold_2: Vec<u32> = (6000..6024).collect();

        let chain_a = chain_for_prompt(&sched, &prompt_a);
        let chain_c = chain_for_prompt(&sched, &prompt_c);
        let chain_cold_1 = chain_for_prompt(&sched, &cold_1);
        let chain_cold_2 = chain_for_prompt(&sched, &cold_2);
        let ver = sched.serving.contexts().version();

        let app_shared: Vec<Key> = chain_a.block_digests()[0][..4]
            .iter()
            .map(|d| Key(d.0))
            .collect();
        // Only the shallower snapshot `k = 2` (32 tokens) is resident; exact branch `k = 4` (64
        // tokens) and `k = 3` (48 tokens) do not exist.
        let snap_shared_k2 = Key(chain_a
            .snapshot_digest(ver, 1, 2)
            .expect("k = 2 shared snapshot digest")
            .0);
        let snap_cold_1 = Key(chain_cold_1
            .snapshot_digest(ver, 1, 1)
            .expect("cold_1 snapshot digest")
            .0);
        let snap_cold_2 = Key(chain_cold_2
            .snapshot_digest(ver, 1, 1)
            .expect("cold_2 snapshot digest")
            .0);

        // Catalogue `snap_shared_k2` FIRST (oldest in `Blocks::unheld[class=1]`), ahead of cold
        // snapshots, reproducing `BufferPool::list`'s `DenseMap` slot-0 warmup ordering.
        let mut listed = vec![(snap_shared_k2, 1, 16, 0, 1, 0)];
        for &app_key in &app_shared {
            listed.push((app_key, 0, 16, 0, 1, 0));
        }
        listed.push((snap_cold_1, 1, 16, 0, 1, 0));
        listed.push((snap_cold_2, 1, 16, 0, 1, 0));
        sched.apply(Message::Relist);
        finish_listing(&mut sched, &mut pool, listed);

        // (1) Post-import `AdoptedHolders` window BEFORE any brand-new arrival arrives: two
        //     continuations share `app_shared[0..4]`. Evicting 2 overwritten blocks must lazily
        //     anchor `snap_shared_k2` to `app_shared[1]` and recycle `snap_cold_1` + `snap_cold_2`
        //     while preserving `snap_shared_k2`.
        register_adopted_continuation(&mut sched, 10, prompt_a.clone(), &app_shared);
        register_adopted_continuation(&mut sched, 11, prompt_b.clone(), &app_shared);
        assert!(sched.shared_snapshot_anchors_dirty);

        let mut class1_page = Places::default();
        class1_page.add((1, PAGE, 64), 1);
        let wanted = class1_page.times(2);
        let rooms = vec![ClassRoom {
            class: 1,
            places: class1_page,
            demand: 2,
        }];
        let evicted = sched.evict_in(0, &wanted, &rooms, 0);
        assert_eq!(evicted, 2);
        sched.flush_evicts();
        sched.step();
        let reqs = drain_requests(&mut pool);
        let mut evicted_keys: Vec<Key> = Vec::new();
        for (id, req) in reqs {
            if let PoolRequest::Evict { keys } = req {
                evicted_keys.extend(keys.iter().copied());
                push_completion(&mut pool, id, Completion::Evicted { keys });
            }
        }
        sched.step();
        let _ = drain_requests(&mut pool);
        assert!(
            evicted_keys.contains(&snap_cold_1) && evicted_keys.contains(&snap_cold_2),
            "eviction must recycle ordinary cold snapshots first: {evicted_keys:?}"
        );
        assert!(
            !evicted_keys.contains(&snap_shared_k2),
            "eviction must preserve non-boundary shared snapshot k = 2: {evicted_keys:?}"
        );
        assert!(sched.blocks.id_of(&snap_shared_k2).is_some());
        assert!(sched.blocks.id_of(&snap_cold_1).is_none());
        assert!(sched.blocks.id_of(&snap_cold_2).is_none());

        // (2) Observable hit check: a brand-new arrival sharing `shared_prefix` matches and loads
        //     the surviving `snap_shared_k2` and `app_shared[0..2]` (32 tokens hit instead of 0).
        sched.apply(Message::AddRequest(
            gen_request(12, prompt_c.clone()),
            NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
        let mut pinned: Vec<(u8, Key)> = Vec::new();
        for _ in 0..8 {
            sched.step();
            let batch = drain_requests(&mut pool);
            let mut progressed = false;
            for (id, req) in batch {
                match req {
                    PoolRequest::Attach { .. } => {
                        push_completion(&mut pool, id, Completion::Attached { slot: 0 });
                        progressed = true;
                    }
                    PoolRequest::Pin { class, keys, .. } => {
                        let count = keys.len();
                        for key in keys {
                            pinned.push((class, key));
                        }
                        push_completion(
                            &mut pool,
                            id,
                            Completion::Pinned {
                                blocks: vec![Vec::new(); count],
                                host: 0,
                            },
                        );
                        progressed = true;
                    }
                    PoolRequest::Load { class, keys, .. } => {
                        for key in keys {
                            pinned.push((class, key));
                        }
                        push_completion(&mut pool, id, Completion::Loaded);
                        progressed = true;
                    }
                    _ => {}
                }
            }
            if !progressed {
                break;
            }
        }
        assert!(
            pinned.contains(&(1, snap_shared_k2)),
            "new arrival must hit preserved non-boundary shared snapshot k = 2: {pinned:?}"
        );
        assert!(
            pinned.contains(&(0, app_shared[0])) && pinned.contains(&(0, app_shared[1])),
            "new arrival must hit shared appended prefix blocks 0..2: {pinned:?}"
        );

        // (3) Host-tier non-boundary snapshot anchoring: when `snap_shared_k2` resides ONLY on the
        //     host tier (`held = 0, hosts = 1`), `anchor_shared_prefix_snapshots` still discovers
        //     and anchors it to `app_shared[1]`.
        let (mut sched_host, mut pool_host, _, _) = make_hybrid_scheduler();
        finish_listing(&mut sched_host, &mut pool_host, Vec::new());
        let (htx, hrx) = crossbeam_channel::bounded(1);
        sched_host.apply(Message::AttachHost(vec![0, 1], None, htx));
        sched_host.step();
        assert_eq!(hrx.try_recv(), Ok(()));

        let mut host_listed = vec![(snap_shared_k2, 1, 16, 0, 0, 1)];
        for &app_key in &app_shared {
            host_listed.push((app_key, 0, 16, 0, 1, 0));
        }
        sched_host.apply(Message::Relist);
        finish_listing(&mut sched_host, &mut pool_host, host_listed);
        register_adopted_continuation(&mut sched_host, 20, prompt_a, &app_shared);
        register_adopted_continuation(&mut sched_host, 21, prompt_b, &app_shared);
        sched_host.anchor_shared_prefix_snapshots(0, &chain_c);
        assert!(
            sched_host
                .blocks
                .is_anchored_shared_key(&snap_shared_k2, |anchor| {
                    sched_host.adopted_holders.effective_holder_count(
                        sched_host.serving.contexts(),
                        0,
                        anchor,
                    )
                }),
            "host-tier non-boundary shared snapshot k = 2 must be anchored to shared prefix"
        );
    }

    /// During `Message::DetachHost` on a dual-arena hybrid scheduler with active serving requests,
    /// anchored shared-prefix overwritten snapshots must reload strictly FIRST (even when listed
    /// after ordinary cold snapshots), and ordinary cold host blocks must stop without breaching
    /// active `ro` publish reserve or evicting live GPU cache. When the group is idle, ordinary
    /// cold host blocks may still use the full free `ro` room (`reserve == 0`).
    #[test]
    fn detach_host_prioritizes_anchored_shared_snapshot_and_preserves_active_ro_reserve() {
        let (mut sched, mut pool, _, stamped) = make_dual_hybrid_scheduler(32, 32);
        finish_listing(&mut sched, &mut pool, Vec::new());

        let (tx, rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::AttachHost(vec![0, 1], None, tx));
        sched.step();
        assert_eq!(rx.try_recv(), Ok(()));

        // Admit one active running request on group 0 and satisfy its `Attach` + `Grow` so it is
        // actively running (`in_flight == 1`, `serving.view(1).is_some()`) with zero pending pool
        // requests blocking `QueuePair`.
        let active_req = GenerationRequest {
            request_id: ProtoRequestId(1),
            trace: 0,
            prompt_token_ids: vec![7; 24],
            multimodal_inputs: MultimodalInputs::default(),
            sampling: SamplingParams::default(),
            max_und_tokens: 8,
            priority: 0,
            cache: CachePolicy {
                read: false,
                write: false,
                ..CachePolicy::default()
            },
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: None,
            extras: Default::default(),
        };
        sched.apply(Message::AddRequest(
            Request::Generation(Box::new(active_req)),
            NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
        for _ in 0..4 {
            sched.step();
            let batch = drain_requests(&mut pool);
            let mut progressed = false;
            for (id, req) in batch {
                match req {
                    PoolRequest::Attach { .. } => {
                        push_completion(&mut pool, id, Completion::Attached { slot: 0 });
                        progressed = true;
                    }
                    PoolRequest::Grow { items, .. } => {
                        for (owner, reaches) in items {
                            let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                            let blocks: Vec<(u8, u32, Vec<Page>)> = reaches
                                .iter()
                                .flat_map(|&(class, through)| {
                                    (0..through).map(move |at| {
                                        (
                                            class,
                                            at,
                                            vec![Page {
                                                arena: 0,
                                                offset: u64::from(at) * DUAL_SEG,
                                                bytes: DUAL_SEG,
                                            }],
                                        )
                                    })
                                })
                                .collect();
                            push_completion(
                                &mut pool,
                                id,
                                Completion::Place {
                                    owner,
                                    through,
                                    blocks,
                                },
                            );
                        }
                        progressed = true;
                    }
                    PoolRequest::Instance | PoolRequest::Lease { .. } => {
                        push_completion(&mut pool, id, Completion::Done);
                        progressed = true;
                    }
                    _ => {}
                }
            }
            if !progressed {
                break;
            }
        }
        assert!(sched.serving.view(1).is_some());
        assert!(
            !sched.pair.owes(),
            "setup must settle all pool requests before DetachHost"
        );

        let shared_prefix: Vec<u32> = (100..164).collect();
        let mut prompt_a = shared_prefix.clone();
        prompt_a.extend(1000..1024);
        let mut prompt_b = shared_prefix.clone();
        prompt_b.extend(2000..2024);
        let chain_a = chain_for_prompt(&sched, &prompt_a);
        let ver = sched.serving.contexts().version();
        let app_shared: Vec<Key> = chain_a.block_digests()[0][..4]
            .iter()
            .map(|d| Key(d.0))
            .collect();
        let snap_shared = Key(chain_a
            .snapshot_digest(ver, 1, 2)
            .expect("shared k = 2 snapshot digest")
            .0);
        let snap_cold = Key([0xC1; 32]);
        let prefix_cold = Key([0xC2; 32]);

        // List ordinary `snap_cold` and `prefix_cold` BEFORE `snap_shared` on the host tier,
        // and adopt two active continuations holding `app_shared[0..4]` before tightening `kv_ro`.
        let mut listed = vec![
            (snap_cold, 1, 16, 0, 0, 1),
            (prefix_cold, 0, 16, 0, 0, 1),
            (snap_shared, 1, 16, 0, 0, 1),
        ];
        for &app_key in &app_shared {
            listed.push((app_key, 0, 16, 0, 1, 0));
        }
        sched.apply(Message::Relist);
        finish_listing(&mut sched, &mut pool, listed);
        register_adopted_continuation(&mut sched, 10, prompt_a, &app_shared);
        register_adopted_continuation(&mut sched, 11, prompt_b, &app_shared);

        let ro_reserve = sched.switch_host_detach_ro_reserve(0, 0, 1);
        let (_, ro_cap) = sched.allocator.usage(1);
        assert!(
            ro_reserve >= 2 * DUAL_SEG && ro_cap >= ro_reserve + 2 * DUAL_SEG,
            "expected positive active ro_reserve={ro_reserve} inside ro_cap={ro_cap}"
        );

        // Leave exactly `ro_reserve + DUAL_SEG` free in `kv_ro` (arena 1): enough for 1 priority
        // shared snapshot to reload, after which `ro_free == ro_reserve` must stop ordinary cold
        // host blocks from breaching active publish reserve.
        let initial_held_pages = ((ro_cap - ro_reserve - DUAL_SEG) / DUAL_SEG) as usize;
        let held_pages: Vec<Page> = (0..initial_held_pages)
            .map(|i| Page {
                arena: 1,
                offset: (i as u64) * DUAL_SEG,
                bytes: DUAL_SEG,
            })
            .collect();
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Upcall {
                question: 1,
                migrate: false,
                arena: Some(1),
                demands: Vec::new(),
                held: Some(held_pages.clone()),
            },
        );
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            if matches!(req, PoolRequest::Instance | PoolRequest::Lease { .. }) {
                push_completion(&mut pool, id, Completion::Done);
            }
        }
        sched.step();
        let _ = drain_requests(&mut pool);
        assert_eq!(
            sched.allocator.usage(1),
            ((initial_held_pages as u64) * DUAL_SEG, ro_cap)
        );
        assert!(
            !sched.pair.owes(),
            "pool queue must have zero outstanding requests before DetachHost"
        );

        // Start `DetachHost`: Wave 1 must lazily anchor `snap_shared` and reload ONLY
        // `snap_shared` FIRST, ahead of `snap_cold` and `prefix_cold`.
        let (detach_tx, detach_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::DetachHost(vec![0, 1], detach_tx));
        sched.step();

        let mut wave1 = drain_requests(&mut pool);
        let temp_owner = wave1
            .iter()
            .find_map(|(id, req)| match *req {
                PoolRequest::Attach { owner, .. } => {
                    push_completion(&mut pool, *id, Completion::Attached { slot: 1 });
                    Some(owner)
                }
                _ => None,
            })
            .expect("DetachHost attaches temporary reload owner");
        sched.step();
        wave1.extend(drain_requests(&mut pool));
        let loads: Vec<(PoolRequestId, u8, u32, Vec<Key>)> = wave1
            .iter()
            .filter_map(|(id, req)| match req {
                PoolRequest::Load {
                    owner,
                    class,
                    at,
                    keys,
                } if *owner == temp_owner => Some((*id, *class, *at, keys.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(
            loads.len(),
            1,
            "Wave 1 must load only the homogeneous priority-shared snapshot batch: {loads:?}"
        );
        assert_eq!(loads[0].1, 1);
        assert_eq!(loads[0].3, vec![snap_shared]);
        let snap_load_id = loads[0].0;

        // Complete Wave 1 load and record its published page in `kv_ro` (`ro_free == ro_reserve`).
        push_completion(
            &mut pool,
            snap_load_id,
            Completion::Copy {
                group: GroupId(0),
                keys: vec![snap_shared],
                from: Vec::new(),
                to: Vec::new(),
                encodings: None,
                parts: Vec::new(),
            },
        );
        sched.step();
        let _ = drain_requests(&mut pool);
        let mut held_after_wave1 = held_pages;
        held_after_wave1.push(Page {
            arena: 1,
            offset: (initial_held_pages as u64) * DUAL_SEG,
            bytes: DUAL_SEG,
        });
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Upcall {
                question: 2,
                migrate: false,
                arena: Some(1),
                demands: Vec::new(),
                held: Some(held_after_wave1),
            },
        );
        sched.apply(Message::Submit(vec![PoolRequest::Finish {
            copy: snap_load_id,
            ok: true,
            after: Vec::new(),
        }]));
        sched.step();
        let mut finish_id = None;
        for (id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Finish { .. } => finish_id = Some(id),
                PoolRequest::Instance | PoolRequest::Lease { .. } => {
                    push_completion(&mut pool, id, Completion::Done);
                }
                _ => {}
            }
        }
        let finish_id = finish_id.expect("Finish submitted for shared snapshot load");
        push_completion(&mut pool, finish_id, Completion::Loaded);
        sched.step();
        flush_stamped(&mut sched, &stamped);

        let rel_id = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(id, req)| {
                matches!(
                    req,
                    PoolRequest::Release { owner, class: 1, at: 1, count: 1, .. }
                        if owner == temp_owner
                )
                .then_some(id)
            })
            .expect("Wave 1 releases reloaded shared snapshot position");
        push_completion(&mut pool, rel_id, Completion::Done);
        sched.step();
        flush_stamped(&mut sched, &stamped);

        // Now `ro_free == ro_reserve`: ordinary cold blocks (`snap_cold`, `prefix_cold`) must NOT
        // load and ZERO GPU evictions may be emitted; scheduler moves straight to `List` + `Detach`.
        let post_wave1 = drain_requests(&mut pool);
        assert!(
            !post_wave1
                .iter()
                .any(|(_, req)| matches!(req, PoolRequest::Load { .. })),
            "ordinary cold host blocks must not breach active ro_reserve: {post_wave1:?}"
        );
        assert!(
            !post_wave1
                .iter()
                .any(|(_, req)| matches!(req, PoolRequest::Evict { .. })),
            "pre-detach reload must never evict GPU cache: {post_wave1:?}"
        );
        let list_id = post_wave1
            .iter()
            .find_map(|(id, req)| matches!(req, PoolRequest::List).then_some(*id))
            .expect("DetachHost proceeds to catalogue List once reserve stops cold blocks");
        push_completion(
            &mut pool,
            list_id,
            Completion::Listing {
                keys: vec![
                    (snap_shared, 1, 16, 0, 1, 1),
                    (snap_cold, 1, 16, 0, 0, 1),
                    (prefix_cold, 0, 16, 0, 0, 1),
                ],
            },
        );
        sched.step();
        flush_stamped(&mut sched, &stamped);
        let after_list = drain_requests(&mut pool);
        let detach_id = post_wave1
            .iter()
            .chain(after_list.iter())
            .find_map(|(id, req)| {
                matches!(req, PoolRequest::Detach { owner, .. } if *owner == temp_owner)
                    .then_some(*id)
            })
            .expect("DetachHost detaches temporary owner");
        push_completion(&mut pool, detach_id, Completion::Done);
        sched.step();
        assert_eq!(detach_rx.try_recv(), Ok(()));

        // Idle check: with no active serving requests on group 0, `ro` publish reserve is `0` so
        // ordinary cold host blocks can reload down to the last free `ro` page.
        let (mut idle_sched, mut idle_pool, _, _) = make_dual_hybrid_scheduler(8, 12);
        finish_listing(&mut idle_sched, &mut idle_pool, Vec::new());
        assert_eq!(idle_sched.switch_host_detach_ro_reserve(0, 0, 1), 0);
    }

    /// `Message::InspectTail` must exclude superseded decode checkpoints and sub-block tails from
    /// `tail_by_class` (so switch reclaim does not size/attach host RAM for them), and
    /// `Message::DemoteUnheld` must directly reclaim superseded/tail blocks via `Request::Evict`
    /// even when no host tier is attached while offloading only live full blocks via
    /// `Request::Store`.
    #[test]
    fn demote_unheld_and_inspect_tail_filter_superseded_and_tail_blocks() {
        // (a) With temporary switch host attached: only live full block counts in `tail_by_class`
        //     and copies to host; superseded checkpoint and sub-block tail evict directly.
        let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
        finish_listing(&mut sched, &mut pool, Vec::new());

        let (tx, rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::AttachHost(vec![0, 1], None, tx));
        sched.step();
        assert_eq!(rx.try_recv(), Ok(()));

        let snap_live = Key([0x51; 32]);
        let snap_superseded = Key([0x52; 32]);
        let kv_tail = Key([0x53; 32]);

        sched.apply(Message::Relist);
        finish_listing(
            &mut sched,
            &mut pool,
            vec![
                (snap_live, 1, 16, 0, 1, 0),
                (snap_superseded, 1, 16, 0, 1, 0),
                // `tokens = 8 < block_size (16)` marks `kv_tail` as a sub-block tail.
                (kv_tail, 0, 8, 0, 1, 0),
            ],
        );
        let id_superseded = sched
            .blocks
            .id_of(&snap_superseded)
            .expect("snap_superseded tracked");
        let id_tail = sched.blocks.id_of(&kv_tail).expect("kv_tail tracked");
        sched.blocks.supersede(id_superseded);
        assert!(sched.blocks.is_superseded(id_superseded));
        assert!(sched.blocks.is_tail(id_tail));

        let (inspect_tx, inspect_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::InspectTail(
            0,
            0,
            vec![snap_live, snap_superseded, kv_tail],
            inspect_tx,
        ));
        sched.step();
        let tail_state = inspect_rx
            .try_recv()
            .expect("InspectTail replies immediately");
        assert_eq!(
            tail_state.tail_by_class.get(1).copied(),
            Some(1),
            "only live full snapshot should count in tail_by_class[1]: {:?}",
            tail_state.tail_by_class
        );
        assert_eq!(
            tail_state.tail_by_class.first().copied(),
            Some(0),
            "sub-block tail must be excluded from tail_by_class[0]: {:?}",
            tail_state.tail_by_class
        );

        let (demote_tx, demote_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::DemoteUnheld(
            0,
            vec![snap_live, snap_superseded, kv_tail],
            demote_tx,
        ));
        sched.step();
        let reqs = drain_requests(&mut pool);
        let mut stored_keys = Vec::new();
        let mut evicted_keys = Vec::new();
        let mut store_id = None;
        for (id, req) in reqs {
            match req {
                PoolRequest::Store {
                    keys,
                    tier: Medium::Host,
                    ..
                } => {
                    stored_keys.extend(keys);
                    store_id = Some(id);
                }
                PoolRequest::Evict { keys } => {
                    evicted_keys.extend(keys);
                }
                _ => {}
            }
        }
        assert_eq!(
            stored_keys,
            vec![snap_live],
            "DemoteUnheld must offload only live full blocks to host tier"
        );
        assert!(
            evicted_keys.contains(&snap_superseded) && evicted_keys.contains(&kv_tail),
            "DemoteUnheld must immediately Evict superseded and tail blocks: {evicted_keys:?}"
        );
        assert!(
            !evicted_keys.contains(&snap_live),
            "live full block must not evict before host Store completes"
        );

        push_completion(
            &mut pool,
            store_id.expect("Store submitted for snap_live"),
            Completion::Stored {
                keys: vec![snap_live],
            },
        );
        sched.step();
        let demoted = demote_rx
            .try_recv()
            .expect("DemoteUnheld replies once live host store finishes");
        assert_eq!(demoted.blocks, 1);
        assert_eq!(demoted.bytes, PAGE);
        assert!(
            sched
                .serving
                .contexts()
                .tier_blocks()
                .any(|(digest, _)| digest.0 == snap_live.0),
            "live snapshot must reside on host tier after DemoteUnheld"
        );
        assert!(
            !sched
                .serving
                .contexts()
                .tier_blocks()
                .any(|(digest, _)| digest.0 == snap_superseded.0 || digest.0 == kv_tail.0),
            "superseded checkpoint and sub-block tail must never enter host tier"
        );

        // (b) Without any attached host tier (`hosted` and `switch_hosted` empty): `DemoteUnheld`
        //     still directly reclaims superseded/tail blocks via `Request::Evict` and leaves live
        //     full blocks untouched, replying with `blocks == 0`.
        let (mut sched_nohost, mut pool_nohost, _, _) = make_hybrid_scheduler();
        finish_listing(&mut sched_nohost, &mut pool_nohost, Vec::new());

        let snap_live_2 = Key([0x61; 32]);
        let snap_superseded_2 = Key([0x62; 32]);
        sched_nohost.apply(Message::Relist);
        finish_listing(
            &mut sched_nohost,
            &mut pool_nohost,
            vec![
                (snap_live_2, 1, 16, 0, 1, 0),
                (snap_superseded_2, 1, 16, 0, 1, 0),
            ],
        );
        let id_sup_2 = sched_nohost
            .blocks
            .id_of(&snap_superseded_2)
            .expect("snap_superseded_2 tracked");
        sched_nohost.blocks.supersede(id_sup_2);

        let (demote_tx2, demote_rx2) = crossbeam_channel::bounded(1);
        sched_nohost.apply(Message::DemoteUnheld(
            0,
            vec![snap_live_2, snap_superseded_2],
            demote_tx2,
        ));
        sched_nohost.step();
        let nohost_reqs = drain_requests(&mut pool_nohost);
        assert!(
            !nohost_reqs
                .iter()
                .any(|(_, req)| matches!(req, PoolRequest::Store { .. })),
            "unhosted scheduler must never emit Request::Store: {nohost_reqs:?}"
        );
        let nohost_evicts: Vec<Key> = nohost_reqs
            .into_iter()
            .filter_map(|(_, req)| match req {
                PoolRequest::Evict { keys } => Some(keys),
                _ => None,
            })
            .flatten()
            .collect();
        assert_eq!(
            nohost_evicts,
            vec![snap_superseded_2],
            "unhosted DemoteUnheld must reclaim superseded block directly and keep live block"
        );
        let demoted2 = demote_rx2
            .try_recv()
            .expect("unhosted DemoteUnheld replies immediately");
        assert_eq!(demoted2.blocks, 0);
        assert_eq!(demoted2.bytes, 0);
        assert!(sched_nohost.blocks.id_of(&snap_live_2).is_some());
        assert!(sched_nohost.blocks.id_of(&snap_superseded_2).is_none());
    }

    /// Regression for P0-5 (batched superseded decode checkpoint reclamation): superseded
    /// checkpoints buffer until `SUPERSEDED_RECLAIM_BATCH` accumulate (avoiding 1-by-1 RPCs),
    /// then evict in one batch, skip reused checkpoints (`blocks.reused`), and force-flush any
    /// remaining `< SUPERSEDED_RECLAIM_BATCH` checkpoints immediately on `Message::InspectTail`.
    #[test]
    fn superseded_decode_checkpoints_reclaim_in_batch_and_before_inspect_tail() {
        let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
        finish_listing(&mut sched, &mut pool, Vec::new());

        let make_key = |i: u16| {
            let mut b = [0u8; 32];
            b[0] = 0xA1;
            b[1] = (i >> 8) as u8;
            b[2] = (i & 0xFF) as u8;
            Key(b)
        };
        let keys: Vec<Key> = (0..20u16).map(make_key).collect();
        sched.apply(Message::Relist);
        finish_listing(
            &mut sched,
            &mut pool,
            keys.iter()
                .map(|&k| (k, 1u8, 16u16, 0u8, 1u64, 0u64))
                .collect(),
        );

        // Queue 15 (< SUPERSEDED_RECLAIM_BATCH = 16) superseded checkpoints: non-forced flush
        // must defer so we batch into a single `Request::Evict`.
        for &k in &keys[..15] {
            let id = sched.blocks.id_of(&k).expect("tracked");
            sched.blocks.supersede(id);
            sched.pending_superseded_reclaims.push(id);
        }
        sched.flush_superseded_reclaims(false);
        sched.pair.post().unwrap();
        let before_batch = drain_requests(&mut pool);
        assert!(
            before_batch
                .iter()
                .all(|(_, r)| !matches!(r, PoolRequest::Evict { .. })),
            "fewer than SUPERSEDED_RECLAIM_BATCH checkpoints should buffer: {before_batch:?}"
        );

        // Mark key[0] reused (another request mapped it as a prefix) before the 16th arrives.
        let reused_id = sched.blocks.id_of(&keys[0]).expect("tracked");
        sched.blocks.reused(reused_id);

        // 16th superseded checkpoint triggers one batched `Request::Evict` for the 15 still
        // superseded checkpoints, leaving `keys[0]` intact.
        let id15 = sched.blocks.id_of(&keys[15]).expect("tracked");
        sched.blocks.supersede(id15);
        sched.pending_superseded_reclaims.push(id15);
        sched.flush_superseded_reclaims(false);
        sched.pair.post().unwrap();
        let batch_reqs = drain_requests(&mut pool);
        let evicted: Vec<Key> = batch_reqs
            .into_iter()
            .filter_map(|(_, r)| match r {
                PoolRequest::Evict { keys } => Some(keys),
                _ => None,
            })
            .flatten()
            .collect();
        assert_eq!(
            evicted.len(),
            15,
            "expected 15 non-reused superseded keys evicted"
        );
        assert!(
            !evicted.contains(&keys[0]),
            "reused checkpoint must not be evicted"
        );
        assert!(sched.blocks.id_of(&keys[0]).is_some());

        // Queue 2 more (< 16) and send `Message::InspectTail`: must force-flush before
        // inspecting tail so zero dead checkpoints survive into `InspectTail` or Epoch 2.
        for &k in &keys[16..18] {
            let id = sched.blocks.id_of(&k).expect("tracked");
            sched.blocks.supersede(id);
            sched.pending_superseded_reclaims.push(id);
        }
        let (inspect_tx, inspect_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::InspectTail(
            0,
            0,
            keys[16..20].to_vec(),
            inspect_tx,
        ));
        sched.step();
        let tail_state = inspect_rx.try_recv().expect("InspectTail replies");
        assert_eq!(
            tail_state.tail_by_class.get(1).copied(),
            Some(2),
            "only the 2 live snapshots (18, 19) should count in tail_by_class[1]: {:?}",
            tail_state.tail_by_class
        );
        let inspect_evicts: Vec<Key> = drain_requests(&mut pool)
            .into_iter()
            .filter_map(|(_, r)| match r {
                PoolRequest::Evict { keys } => Some(keys),
                _ => None,
            })
            .flatten()
            .collect();
        assert!(
            inspect_evicts.contains(&keys[16]) && inspect_evicts.contains(&keys[17]),
            "InspectTail must force-evict buffered superseded checkpoints: {inspect_evicts:?}"
        );
    }

    /// Regression for P0-5 (`DemoteUnheld` wave streaming): offloading 150 unheld blocks must
    /// stream in bounded `<= 64`-block waves rather than freezing one scheduler tick, keep the
    /// reply pending until the final wave's stores complete, and report all 150 blocks offloaded.
    #[test]
    fn demote_unheld_streams_large_batch_in_bounded_waves() {
        let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
        finish_listing(&mut sched, &mut pool, Vec::new());

        let (tx, rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::AttachHost(vec![0, 1], None, tx));
        sched.step();
        assert_eq!(rx.try_recv(), Ok(()));

        let keys: Vec<Key> = (0..150u16)
            .map(|i| {
                let mut b = [0u8; 32];
                b[0] = 0xB2;
                b[1] = (i >> 8) as u8;
                b[2] = (i & 0xFF) as u8;
                Key(b)
            })
            .collect();
        sched.apply(Message::Relist);
        finish_listing(
            &mut sched,
            &mut pool,
            keys.iter()
                .map(|&k| (k, 0u8, 16u16, 0u8, 1u64, 0u64))
                .collect(),
        );

        let (demote_tx, demote_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::DemoteUnheld(0, keys.clone(), demote_tx));

        // First wave emitted inside `apply(DemoteUnheld)` must stay bounded (`<= 64` blocks)
        // with remaining blocks queued and reply still pending.
        let queued_after_wave1 = sched
            .demoting_unheld
            .as_ref()
            .map(|d| d.reclaims.len() + d.demotes.len())
            .expect("demoting_unheld active");
        assert_eq!(
            queued_after_wave1, 86,
            "150 - 64 = 86 blocks should remain queued after wave 1"
        );
        assert!(
            demote_rx.try_recv().is_err(),
            "DemoteUnheld must not reply before all waves and stores complete"
        );

        // Drive all remaining waves and `Completion::Stored` completions.
        let mut total_stored = 0usize;
        for _ in 0..32 {
            sched.step();
            let reqs = drain_requests(&mut pool);
            for (id, req) in reqs {
                if let PoolRequest::Store { keys: batch, .. } = req {
                    total_stored += batch.len();
                    push_completion(&mut pool, id, Completion::Stored { keys: batch });
                }
            }
            if let Ok(done) = demote_rx.try_recv() {
                assert_eq!(done.blocks, 150);
                assert_eq!(total_stored, 150);
                return;
            }
        }
        panic!("DemoteUnheld wave stream did not complete within 32 steps (stored={total_stored})");
    }

    /// Regression for P0-5 (`forget_unlisted` wave streaming): forgetting 300 vanished blocks
    /// after a `Listing::Shrunk` catalogue reconciliation must bound each tick to
    /// `FORGET_WAVE_BLOCKS` (128), queue the remainder in `pending_forgets`, emit zero `Evict`s,
    /// and drain cleanly across subsequent ticks.
    #[test]
    fn forget_unlisted_streams_large_shrunk_listing_in_bounded_waves() {
        let (mut sched, mut pool, _, _) = make_hybrid_scheduler();
        finish_listing(&mut sched, &mut pool, Vec::new());

        let keys: Vec<Key> = (0..300u16)
            .map(|i| {
                let mut b = [0u8; 32];
                b[0] = 0xC3;
                b[1] = (i >> 8) as u8;
                b[2] = (i & 0xFF) as u8;
                Key(b)
            })
            .collect();
        sched.apply(Message::Relist);
        finish_listing(
            &mut sched,
            &mut pool,
            keys.iter()
                .map(|&k| (k, 0u8, 16u16, 0u8, 1u64, 0u64))
                .collect(),
        );
        assert_eq!(sched.blocks.published().len(), 300);

        // Trigger `Listing::Shrunk` and answer with empty catalogue (all 300 vanished).
        sched.relist_shrunk();
        sched.pair.post().unwrap();
        let reqs = drain_requests(&mut pool);
        let list_id = reqs
            .iter()
            .find_map(|(id, r)| matches!(r, PoolRequest::List).then_some(*id))
            .expect("relist_shrunk submits Request::List");
        push_completion(&mut pool, list_id, Completion::Listing { keys: Vec::new() });

        // First `step()` runs `forget_shrunk` (128 blocks) + `advance_pending_forgets` (128 blocks)
        // leaving 44 queued (never forgetting all 300 in one synchronous burst!).
        sched.step();
        assert_eq!(
            sched.pending_forgets.len(),
            44,
            "300 vanished blocks must stream across bounded 128-block waves"
        );
        let wave_reqs = drain_requests(&mut pool);
        assert!(
            wave_reqs
                .iter()
                .all(|(_, r)| !matches!(r, PoolRequest::Evict { .. })),
            "vanished blocks must never emit Request::Evict: {wave_reqs:?}"
        );

        // Next `step()` finishes the remaining 44 blocks with zero Evicts.
        sched.step();
        assert!(sched.pending_forgets.is_empty());
        assert!(sched.blocks.published().is_empty());
        let final_reqs = drain_requests(&mut pool);
        assert!(
            final_reqs
                .iter()
                .all(|(_, r)| !matches!(r, PoolRequest::Evict { .. })),
            "vanished blocks must never emit Request::Evict: {final_reqs:?}"
        );
    }
}
