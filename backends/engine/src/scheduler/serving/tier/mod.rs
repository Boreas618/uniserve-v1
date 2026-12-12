//! Host-tier prefix caching: catalogue listing, loading, storing, demotion, and switch-host detach.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::time::Instant;

use crossbeam_channel::Sender;
use hlse_core::contexts::KeyForm;
use hlse_core::serving::{Catalogue, Input, Load, Store};
use storage::Key;
use storage::runtime::{self, Completion, GroupId, OwnerId};

use crate::scheduler::Scheduler;
use crate::scheduler::catalogue::FastBuildHasher;
use crate::scheduler::serving::{Loading, StoreEnd};
use crate::scheduler::types::DemotedUnheld;

mod load;
mod store;
#[cfg(test)]
mod tests;

/// One wire record from `Completion::Listing`.
type ListingKey = (Key, u8, u16, u8, runtime::Groups, runtime::Groups);

/// A `List` the scheduler submitted; within each lane (`Lane::Hot` for `Arrival`/`Catalogue`,
/// `Lane::Cold` for `Shrunk`), the pool answers them in the order submitted.
pub(in crate::scheduler) enum Listing {
    /// The machine's, for an arrival: its answer is the catalogue the arrival maps
    /// (`Scheduler::listed`).
    Arrival(hlse_core::serving::List),
    /// A bound's, after a shrink that may have evicted cached blocks the machine knows: its
    /// answer has the machine forget the blocks the pool no longer holds (`Scheduler::listed`).
    Shrunk,
    /// The scheduler's own, asked at `asked` with no request waiting: every group's machine
    /// learns the blocks the pool holds there (`Catalogue`), having first forgotten, with
    /// `forget`, those it knows that the pool no longer holds (`Scheduler::listed`).
    Catalogue {
        forget: bool,
        asked: Instant,
        seed: bool,
    },
}

/// One queued live unheld full block waiting for its incremental `DemoteUnheld` store wave.
pub(super) struct QueuedDemote {
    pub(super) group_idx: usize,
    pub(super) block: usize,
    pub(super) key: Key,
}

/// In-flight `DemoteUnheld` offload tracking: feeds superseded/sub-block reclaims and unheld full
/// block demotions incrementally within existing ring (`Pair::max_evict_keys` /
/// `Pair::max_store_keys`) and `copy_budget` limits, and replies with [`DemotedUnheld`] once all
/// queued and issued host stores settle.
pub(in crate::scheduler) struct DemoteUnheld {
    pub(super) reply: Sender<DemotedUnheld>,
    /// Pending host-store keys awaited by this region's `DemoteUnheld`, mapped to the exact
    /// `Contexts` block identity on this region to demote or reclaim once the shared host store
    /// settles.
    pub(super) pending: HashMap<Key, usize>,
    /// Remaining superseded checkpoints and sub-block tail blocks queued for incremental
    /// `Input::Reclaim` slices bounded by `Pair::max_evict_keys()`.
    pub(super) queued_reclaims: VecDeque<usize>,
    /// Remaining live unheld full blocks queued per `(group, class)` for incremental
    /// `Input::Demote` waves bounded by `copy_budget` and `Pair::max_store_keys()`.
    pub(super) queued_demotes: BTreeMap<(GroupId, u8), VecDeque<QueuedDemote>>,
    /// `(group, class)` buckets whose host store failed (e.g. `Completion::Shortage` on a full
    /// host region), fast-circuited directly to `Input::Reclaim` without emitting extra `Store`
    /// RPCs.
    pub(super) failed_buckets: HashSet<(GroupId, u8)>,
    pub(super) blocks: u32,
    pub(super) bytes: u64,
    pub(super) by_class: Vec<u32>,
}

/// Owns host-tier attachment, catalogue listing queues, host-tier store pacing, and host-tier
/// loads.
pub(in crate::scheduler) struct TierState {
    /// Context classes the session permanently gives a host tier.
    pub(in crate::scheduler) hosted: Vec<u8>,
    /// Context classes temporarily attached to a switch-time host region when `host_tier = false`.
    pub(in crate::scheduler) switch_hosted: Vec<u8>,
    /// The classes of `switch_hosted` whose host region takes no more stores
    /// (`Message::CloseHost`): the switch that attached it ended while it still held blocks.
    /// A hit loads such a block back, and the block leaves the host tier once the device holds
    /// it again, so the cache the scheduler serves from is the steady state's.
    pub(in crate::scheduler) closed: Vec<u8>,
    /// The keys of the blocks the closed classes' host regions still hold. A
    /// `Message::CloseHost` is answered once none is left.
    pub(in crate::scheduler) closed_keys: HashSet<Key>,
    /// The `Message::CloseHost` replies not yet sent: `true` once the closed regions hold no
    /// block of this scheduler, `false` when the regions are stored to again or detached first.
    pub(in crate::scheduler) pending_closes: Vec<Sender<bool>>,
    /// Calibrated host-link transfer rate (`bytes/s`) for load-phase lower-bound logging.
    pub(in crate::scheduler) host_link_bytes_per_second: Option<u64>,
    /// Keys the write policy offered to the host tier, each once.
    pub(in crate::scheduler) offered: HashSet<Key>,
    /// Keys admitted into `Contexts.shared` after an immediate `Completion::Loaded` with no copy.
    pub(in crate::scheduler) unfilled_loaded: HashSet<Key>,
    /// Machine `Store`s not yet answered by the pool, by the digest key they copy.
    pub(in crate::scheduler) storing: HashMap<Key, Store>,
    /// Queued host-tier store keys waiting to be submitted within `copy_budget`.
    pub(in crate::scheduler) pending_stores: BTreeMap<(GroupId, u8), VecDeque<Key>>,
    /// Total device bytes of host-tier `Request::Store` batches currently in flight per group.
    pub(in crate::scheduler) store_bytes_in_flight: HashMap<GroupId, u64>,
    /// `(group, block_bytes)` accounted in `store_bytes_in_flight` for each submitted store key.
    pub(in crate::scheduler) store_key_bytes: HashMap<Key, (GroupId, u64)>,
    /// Keys of each host-tier store's copy the workers carry out, by `Store` request number,
    /// paired with the copy's `(group, class)` so `Message::DetachHost` can expedite and drain
    /// in-flight copies for detached classes.
    pub(in crate::scheduler) store_copies: HashMap<u64, (GroupId, u8, Vec<Key>)>,
    /// Keys of granted reclaims whose block a host-tier store still copies.
    pub(in crate::scheduler) behind_stores: Vec<Key>,
    /// Keys whose host-tier store was triggered (or joined) by device eviction pressure.
    pub(in crate::scheduler) eviction_demotes: HashSet<Key>,
    /// `List`s submitted in FIFO order.
    pub(in crate::scheduler) listing: VecDeque<Listing>,
    /// Whether the startup catalogue listing has been answered.
    pub(in crate::scheduler) catalogue_known: bool,
    /// Whether the scheduler drained since it last learned the pool's catalogue.
    pub(in crate::scheduler) relist: bool,
    /// Machine `Load`s whose blocks the pool has not all answered.
    pub(in crate::scheduler) loading: Vec<Loading>,
    /// Machine `Load`s waiting for group room before starting.
    pub(in crate::scheduler) loads_waiting: VecDeque<Load>,
    /// Group, owner, class, and block position each host-tier load's copy fills, by `Load`
    /// request number.
    pub(in crate::scheduler) load_copies: HashMap<u64, (GroupId, OwnerId, u8, u32)>,
    /// Deferred `Message::DetachHost` replies waiting for in-flight `Store`/`Load` copies of
    /// detached classes to finish before the caller unregisters the host memory region.
    pub(in crate::scheduler) pending_detaches: Vec<(Vec<u8>, Sender<()>)>,
    /// Active `Message::Demote` reply and pending store keys.
    pub(in crate::scheduler) demoting: Option<(Sender<u32>, HashSet<Key>, u32)>,
    /// Active `Message::DemoteUnheld` offload state, keyed by device region number so concurrent
    /// per-region demotions on multi-group schedulers never clobber one another.
    pub(in crate::scheduler) demoting_unheld: HashMap<u8, DemoteUnheld>,
}

impl TierState {
    pub(in crate::scheduler) fn new(hosted: Vec<u8>) -> Self {
        Self {
            hosted,
            switch_hosted: Vec::new(),
            closed: Vec::new(),
            closed_keys: HashSet::new(),
            pending_closes: Vec::new(),
            host_link_bytes_per_second: None,
            offered: HashSet::new(),
            unfilled_loaded: HashSet::new(),
            storing: HashMap::new(),
            pending_stores: BTreeMap::new(),
            store_bytes_in_flight: HashMap::new(),
            store_key_bytes: HashMap::new(),
            store_copies: HashMap::new(),
            behind_stores: Vec::new(),
            eviction_demotes: HashSet::new(),
            listing: VecDeque::new(),
            catalogue_known: false,
            relist: false,
            loading: Vec::new(),
            loads_waiting: VecDeque::new(),
            load_copies: HashMap::new(),
            pending_detaches: Vec::new(),
            demoting: None,
            demoting_unheld: HashMap::new(),
        }
    }

    /// Whether `class` has either a permanent or switch-time host tier attached.
    pub(in crate::scheduler) fn has_host_class(&self, class: u8) -> bool {
        self.hosted.contains(&class) || self.switch_hosted.contains(&class)
    }

    /// Whether a block of `class` may be stored to a host tier now: the session's permanent
    /// tier, or a switch-time host region that is not closed. Loads ask
    /// [`Self::has_host_class`] instead, which a closed region still answers.
    pub(in crate::scheduler) fn stores_class(&self, class: u8) -> bool {
        self.hosted.contains(&class)
            || (self.switch_hosted.contains(&class) && !self.closed.contains(&class))
    }

    /// Whether any class may be stored to a host tier now ([`Self::stores_class`]).
    pub(in crate::scheduler) fn stores_any(&self) -> bool {
        !self.hosted.is_empty()
            || self
                .switch_hosted
                .iter()
                .any(|class| !self.closed.contains(class))
    }

    /// Attaches switch-time host offload/load for `classes` and records an optional calibrated
    /// host-link transfer rate (`bytes/s`). An attach during a switch reclaim opens every closed
    /// region to stores again, which answers the closes waiting on them with `false`.
    pub(in crate::scheduler) fn attach_switch_host(&mut self, classes: Vec<u8>, bps: Option<u64>) {
        for class in classes {
            if !self.hosted.contains(&class) && !self.switch_hosted.contains(&class) {
                self.switch_hosted.push(class);
            }
        }
        if bps.is_some() {
            self.host_link_bytes_per_second = bps;
        }
        self.closed.clear();
        self.end_closes();
    }

    /// Answers the pending closes with `false` once no class is closed any more: the regions
    /// were opened to stores again or detached, so their blocks are not the closes' to wait for.
    fn end_closes(&mut self) {
        if !self.closed.is_empty() {
            return;
        }
        self.closed_keys.clear();
        for reply in self.pending_closes.drain(..) {
            let _ = reply.send(false);
        }
    }
}

/// Usable device blocks, loadable host-tier blocks, and held device keys for one group's catalogue.
#[derive(Default)]
struct GroupCatalogue {
    blocks: Vec<(usize, hlse_core::key::Key, usize, KeyForm)>,
    tiered: Vec<(hlse_core::key::Key, usize, KeyForm)>,
    held_keys: HashSet<Key, FastBuildHasher>,
}

/// Precomputed O(1) class/context lookup tables for [`Scheduler::catalogue_slice_into`].
struct CatalogueTables {
    class_to_ctx: [Option<usize>; 256],
    class_overwritten: [bool; 256],
    class_hosted: [bool; 256],
    ctx_by_content: Vec<bool>,
    block_size: usize,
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
        // Background maintenance listings (`relist_shrunk` and non-seed startup/retirement
        // `list_catalogue`) travel on `Lane::Cold`, whereas waiting `Arrival` and prefix-seed
        // listings travel on `Lane::Hot`. Because a `Lane::Hot` listing can complete ahead of an
        // in-flight `Lane::Cold` listing, match the completion to the oldest pending entry from
        // the lane that produced it.
        let is_cold = self.pair.last_completion_lane() == Some(storage::queue::Lane::Cold);
        let entry = self
            .tier
            .listing
            .iter()
            .position(|entry| {
                matches!(
                    entry,
                    Listing::Shrunk | Listing::Catalogue { seed: false, .. }
                ) == is_cold
            })
            .and_then(|index| self.tier.listing.remove(index));
        let list = match entry {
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
                if seed {
                    self.on_prefix_seed_listed();
                }
                // The first catalogue answered, refused or not, admits the waiting requests.
                return !std::mem::replace(&mut self.tier.catalogue_known, true);
            }
            None => return false,
        };
        let relist = std::mem::take(&mut self.tier.relist);
        let listing = matches!(completion, Completion::Listing { .. });
        let group = list.group() as usize;
        let need_held = (relist && listing) || self.has_evict_retries();
        let GroupCatalogue {
            blocks,
            tiered,
            held_keys,
        } = match completion {
            Completion::Listing { keys } => self.catalogue_of(&keys, group, need_held),
            _ => GroupCatalogue::default(),
        };
        if relist && listing {
            self.forget_unlisted(group, &held_keys);
        }
        if need_held {
            self.clear_evict_retries(&held_keys);
        }
        let request = list.request();
        self.take(list.listed(blocks, tiered));
        self.requests.mark_record_dirty(request);
        self.perform();
        relist
    }

    /// Whether any pending eviction queue is non-empty and therefore needs `held_keys` filtering.
    fn has_evict_retries(&self) -> bool {
        !self.blocks.evicts.pending_evicts.is_empty()
            || !self.blocks.evicts.kept.is_empty()
            || self.pair.has_held_evicts()
    }

    /// Precomputes O(1) class-to-context and class-flag lookup tables for catalogue ingestion.
    fn catalogue_tables(&self) -> CatalogueTables {
        let mut class_to_ctx = [None; 256];
        for (ctx, &class) in self.arenas.contexts.iter().enumerate() {
            let slot = &mut class_to_ctx[usize::from(class)];
            if slot.is_none() {
                *slot = Some(ctx);
            }
        }
        let mut class_overwritten = [false; 256];
        for &class in &self.arenas.overwritten {
            class_overwritten[usize::from(class)] = true;
        }
        let mut class_hosted = [false; 256];
        for &class in self.tier.hosted.iter().chain(&self.tier.switch_hosted) {
            class_hosted[usize::from(class)] = true;
        }
        let ctx_by_content: Vec<bool> = self
            .serving
            .contexts()
            .decls()
            .iter()
            .map(|decl| decl.by_content)
            .collect();
        CatalogueTables {
            class_to_ctx,
            class_overwritten,
            class_hosted,
            ctx_by_content,
            block_size: self.arenas.block_size,
        }
    }

    /// Drops `classes` (or all classes when empty) from `self.tier.switch_hosted`, aborts queued
    /// host-tier stores and waiting short loads for classes that no longer have an attached host
    /// tier, forgets their tier blocks via `Input::ForgetTier`, expedites any in-flight D2H/H2D
    /// host copies for those classes, and replies to `Message::DetachHost` only once all
    /// in-flight `Store` and `Load` operations targeting the detached classes have completed.
    pub(in crate::scheduler) fn detach_host(&mut self, classes: Vec<u8>, reply: Sender<()>) {
        if classes.is_empty() {
            self.tier.switch_hosted.clear();
        } else {
            self.tier.switch_hosted.retain(|c| !classes.contains(c));
        }
        let TierState {
            closed,
            switch_hosted,
            ..
        } = &mut self.tier;
        closed.retain(|class| switch_hosted.contains(class));
        self.tier.end_closes();

        self.abort_unstorable();

        // Abort any paused `loading.short` entries for detached classes so they cannot stall
        // detach waiting for future device room or submit `Request::Load` after detach.
        let mut finished_loads = Vec::new();
        let hosted = &self.tier.hosted;
        let switch_hosted = &self.tier.switch_hosted;
        for (pos, loading) in self.tier.loading.iter_mut().enumerate() {
            let mut kept_short = Vec::new();
            for index in std::mem::take(&mut loading.short) {
                let class = loading.blocks[index].0;
                if hosted.contains(&class) || switch_hosted.contains(&class) {
                    kept_short.push(index);
                } else {
                    loading.blocks[index].3 = Some(false);
                }
            }
            loading.short = kept_short;
            if loading.blocks.iter().all(|block| block.3.is_some()) {
                finished_loads.push(pos);
            }
        }
        for pos in finished_loads.into_iter().rev() {
            self.finish_load(pos);
        }

        // Promote any in-flight copy carriers touching detached classes to urgent so D2H/H2D
        // copies drain on the next carrier step without waiting for a decode batch.
        for &(group, class, _) in self.tier.store_copies.values() {
            if !self.tier.has_host_class(class) {
                self.exec.pending_carriers.insert(group, true);
            }
        }
        for &(group, _, class, _) in self.tier.load_copies.values() {
            if !self.tier.has_host_class(class) {
                self.exec.pending_carriers.insert(group, true);
            }
        }

        // Immediately forget tier entries for detached classes so no new arrival schedules a
        // `Load` against them while in-flight copies finish draining.
        self.forget_detached_tier_blocks();
        self.tier.pending_detaches.push((classes, reply));
        self.try_finish_detach_host();
    }

    /// `Message::CloseHost`: the switch that attached the switch-time host regions ended. Every
    /// class of them takes no more stores from now on ([`TierState::stores_class`]); the stores
    /// and unheld demotions still queued for them fall back to reclaiming device pages, as for
    /// a class without a host tier. The blocks the regions hold stay loadable: a request that
    /// hits one loads it back ([`Self::leave_closed_host`]). `reply` is answered `true` once the
    /// regions hold no block of this scheduler and no store into them is in flight, so the
    /// caller may detach them, or `false` when they are opened again or detached first.
    pub(in crate::scheduler) fn close_host(&mut self, reply: Sender<bool>) {
        self.tier.closed = self.tier.switch_hosted.clone();
        if self.tier.closed.is_empty() {
            // Nothing is attached: there is no region for the caller to detach on this reply.
            let _ = reply.send(false);
            return;
        }

        self.abort_unstorable();

        // The closed regions' blocks: one a device still holds too needs its host copy no
        // longer and leaves the host tier now; the others wait in the regions for a hit.
        let contexts = self.serving.contexts();
        let (on_device, host_only): (Vec<Key>, Vec<Key>) = contexts
            .tier_blocks()
            .filter(|(_, shared)| {
                self.arenas
                    .contexts
                    .get(shared.ctx)
                    .is_some_and(|class| self.tier.closed.contains(class))
            })
            .map(|(digest, _)| Key(digest.0))
            .partition(|key| {
                let digest = hlse_core::key::Key(key.0);
                (0..self.groups.len()).any(|group| {
                    contexts
                        .shared_entry(group, &digest)
                        .is_some_and(|shared| shared.id.is_some())
                })
            });
        self.tier.closed_keys = on_device.iter().chain(&host_only).copied().collect();

        self.tier.pending_closes.push(reply);
        self.leave_closed_host(on_device);
        self.try_finish_close_host();
    }

    /// The blocks `keys` are on the device again (a load ended): those a closed host region
    /// held leave the host tier, so a later eviction of them is the steady state's, and the
    /// closes waiting for the regions to empty are answered once the last one left.
    pub(in crate::scheduler) fn leave_closed_host(&mut self, keys: impl IntoIterator<Item = Key>) {
        if self.tier.closed.is_empty() {
            return;
        }
        let digests: Vec<hlse_core::key::Key> = keys
            .into_iter()
            .filter(|key| self.tier.closed_keys.remove(key))
            .map(|key| {
                self.tier.offered.remove(&key);
                hlse_core::key::Key(key.0)
            })
            .collect();
        if digests.is_empty() {
            return;
        }

        self.take(Input::ForgetTier { digests });
        self.perform();
        self.try_finish_close_host();
    }

    /// Answers the pending closes with `true` once the closed host regions hold no block of
    /// this scheduler and no store into a closed class is still in flight (one that ends held
    /// adds its block to the regions, [`Self::stored`]).
    pub(in crate::scheduler) fn try_finish_close_host(&mut self) {
        if self.tier.pending_closes.is_empty() || !self.tier.closed_keys.is_empty() {
            return;
        }
        let storing_closed = self.tier.storing.values().any(|store| {
            self.blocks
                .catalogue
                .class_of(store.block())
                .is_some_and(|class| self.tier.closed.contains(&class))
        });
        if storing_closed {
            return;
        }
        for reply in self.tier.pending_closes.drain(..) {
            let _ = reply.send(true);
        }
    }

    /// Aborts what is queued for classes that take no store ([`TierState::stores_class`]): the
    /// stores not yet submitted end as failed, so pending eviction-demotions fall back at once,
    /// and the unheld demotions queued for them reclaim their blocks' device pages directly.
    fn abort_unstorable(&mut self) {
        let detached_buckets: Vec<(GroupId, u8)> = self
            .tier
            .pending_stores
            .keys()
            .copied()
            .filter(|(_, class)| !self.tier.stores_class(*class))
            .collect();
        let mut aborted_stores = Vec::new();
        for bucket in detached_buckets {
            if let Some(queue) = self.tier.pending_stores.remove(&bucket) {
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

        // Fast-circuit any queued `DemoteUnheld` blocks for classes that take no store directly
        // into `Input::Reclaim` so the caller can reclaim GPU pages without waiting on a host
        // region that is detached or closed.
        let mut detached_demote = false;
        let tier = &self.tier;
        let unstorable: Vec<(u8, (GroupId, u8))> = tier
            .demoting_unheld
            .iter()
            .flat_map(|(&region, demote)| {
                demote
                    .queued_demotes
                    .keys()
                    .copied()
                    .filter(|(_, class)| !tier.stores_class(*class))
                    .map(move |bucket| (region, bucket))
            })
            .collect();
        for (region, bucket) in unstorable {
            if let Some(demote) = self.tier.demoting_unheld.get_mut(&region) {
                demote.failed_buckets.insert(bucket);
                detached_demote = true;
            }
        }
        if detached_demote {
            self.advance_demote_unheld();
            self.flush_evicts();
            self.reply_to_demote();
        }
    }

    /// Whether any host-tier `Store` or `Load` targeting a detached class matching `filter`
    /// (empty = all detached classes) is still in flight with the buffer pool or workers.
    fn has_detached_host_in_flight(&self, filter: &[u8]) -> bool {
        let detached = |class: u8| {
            !self.tier.has_host_class(class) && (filter.is_empty() || filter.contains(&class))
        };
        self.tier.storing.values().any(|store| {
            let class = self.blocks.catalogue.class_of(store.block()).unwrap_or(0);
            detached(class)
        }) || self
            .tier
            .store_copies
            .values()
            .any(|&(_, class, _)| detached(class))
            || self
                .tier
                .load_copies
                .values()
                .any(|&(_, _, class, _)| detached(class))
            || self.tier.loading.iter().any(|loading| {
                loading
                    .blocks
                    .iter()
                    .any(|&(class, _, _, done)| done.is_none() && detached(class))
            })
    }

    /// Emits `Input::ForgetTier` for tier blocks whose context class no longer has an attached
    /// host tier and clears stale offer/load tracking for them.
    fn forget_detached_tier_blocks(&mut self) {
        let digests: Vec<hlse_core::key::Key> = self
            .serving
            .contexts()
            .tier_blocks()
            .filter(|(_, shared)| {
                self.arenas
                    .contexts
                    .get(shared.ctx)
                    .is_some_and(|class| !self.tier.has_host_class(*class))
            })
            .map(|(digest, _)| digest)
            .collect();
        for digest in &digests {
            let key = Key(digest.0);
            self.tier.offered.remove(&key);
            self.tier.unfilled_loaded.remove(&key);
        }
        if !digests.is_empty() {
            tracing::info!(
                scheduler = self.policy.index,
                forgotten = digests.len(),
                "the host tier of these blocks' classes is detached: the scheduler forgets the \
                 blocks only the host held"
            );
            self.take(Input::ForgetTier { digests });
            self.perform();
        }
        // If steady-state `hosted` is empty and no switch host remains attached, forget remaining
        // offered keys once no detached stores are still pending so a later switch can re-offload
        // blocks into a fresh temporary host region.
        if self.tier.hosted.is_empty()
            && self.tier.switch_hosted.is_empty()
            && !self.has_detached_host_in_flight(&[])
        {
            self.tier.offered.clear();
            self.tier.unfilled_loaded.clear();
        }
    }

    /// Completes any pending `Message::DetachHost` replies whose detached classes no longer have
    /// in-flight `Store` or `Load` operations with the pool or workers.
    pub(in crate::scheduler) fn try_finish_detach_host(&mut self) {
        if self.tier.pending_detaches.is_empty() {
            return;
        }
        let mut ready = Vec::new();
        let mut remaining = Vec::new();
        for (classes, reply) in std::mem::take(&mut self.tier.pending_detaches) {
            if self.has_detached_host_in_flight(&classes) {
                remaining.push((classes, reply));
            } else {
                ready.push(reply);
            }
        }
        self.tier.pending_detaches = remaining;
        if ready.is_empty() {
            return;
        }
        self.forget_detached_tier_blocks();
        for reply in ready {
            let _ = reply.send(());
        }
    }

    /// The catalogue's listing ([`Listing::Catalogue`]), asked at `asked`: every group's machine
    /// learns the blocks the pool holds there and those its host tier can load into it, and
    /// with `forget` first forgets the blocks it knows that the pool no longer holds there. A
    /// refusal teaches nothing.
    fn catalogued(&mut self, completion: Completion, forget: bool, asked: Instant) {
        let Completion::Listing { keys } = completion else {
            tracing::warn!(
                scheduler = self.policy.index,
                ?completion,
                "the buffer pool did not list its catalogue: the scheduler's groups know only \
                 the blocks they publish"
            );
            return;
        };

        let need_held = forget || self.has_evict_retries();
        let mut learned = 0;
        for index in 0..self.groups.len() {
            let Ok(group) = u32::try_from(index) else {
                break;
            };
            let GroupCatalogue {
                blocks,
                tiered,
                held_keys,
            } = self.catalogue_of(&keys, index, need_held);
            if forget {
                self.forget_unlisted(index, &held_keys);
            }
            if need_held {
                self.clear_evict_retries(&held_keys);
            }
            let delta = blocks.len() + tiered.len();
            learned += delta;
            if delta > 0 {
                self.take(Catalogue::learned(group, blocks, tiered));
            }
        }
        self.perform();
        if learned > 0 && !self.arenas.overwritten.is_empty() && !self.requests.is_empty() {
            self.blocks.shared_snapshot_anchors_dirty = true;
        }
        tracing::info!(
            scheduler = self.policy.index,
            listed = keys.len(),
            learned,
            forget,
            ms = asked.elapsed().as_secs_f64() * 1e3,
            "the scheduler learned the buffer pool's catalogue"
        );
    }

    /// The bit of the scheduler's group `group` (its index in [`Scheduler::groups`]) in a pool
    /// listing's group sets. The pool states each key's groups by the numbers the session gives
    /// them ([`WorkerGroup::id`]), which differ from a group's index here in every scheduler of a
    /// session but its first; `0` for no such group, which matches no key.
    fn listing_bit(&self, group: usize) -> runtime::Groups {
        self.groups.get(group).map_or(0, |group| group.id().bit())
    }

    /// The blocks of the pool's listing `keys` usable in the scheduler's group `group` (its index
    /// in [`Scheduler::groups`]): the shared blocks its device holds, `(identity, digest,
    /// context, form)` each, with the keys of every block it holds there (when `need_held` is
    /// true); and the blocks the host tier holds that it can load, `(digest, context, form)`
    /// each.
    fn catalogue_of(
        &mut self,
        keys: &[ListingKey],
        group: usize,
        need_held: bool,
    ) -> GroupCatalogue {
        let tables = self.catalogue_tables();
        let cap = if need_held { keys.len() } else { 0 };
        let mut held_keys = HashSet::with_capacity_and_hasher(cap, FastBuildHasher);
        let bit = self.listing_bit(group);
        let group_idx = group;
        let now = Instant::now();
        let mut blocks = Vec::new();
        let mut tiered = Vec::new();
        for &(key, class, tokens, _, held, hosts) in keys {
            let cidx = usize::from(class);
            let loadable = hosts & bit != 0
                && tables.class_hosted[cidx]
                && usize::from(tokens) >= tables.block_size;
            if loadable && let Some(context) = tables.class_to_ctx[cidx] {
                let digest = hlse_core::key::Key(key.0);
                if !self.serving.contexts().has_tier_block(&digest) {
                    let form = if tables.class_overwritten[cidx] {
                        KeyForm::Snapshot
                    } else if tables.ctx_by_content.get(context).copied().unwrap_or(false) {
                        KeyForm::Content
                    } else {
                        KeyForm::Prefix
                    };
                    tiered.push((digest, context, form));
                }
                self.tier.offered.insert(key);
            }
            if held & bit == 0 {
                continue;
            }
            if need_held {
                held_keys.insert(key);
            }
            let Some(context) = tables.class_to_ctx[cidx] else {
                continue;
            };
            let is_tail = usize::from(tokens) < tables.block_size;
            let form = if tables.class_overwritten[cidx] {
                KeyForm::Snapshot
            } else if is_tail {
                KeyForm::Tail
            } else if tables.ctx_by_content.get(context).copied().unwrap_or(false) {
                KeyForm::Content
            } else {
                KeyForm::Prefix
            };
            let digest = hlse_core::key::Key(key.0);
            // Skip blocks already registered with identical `(id, ctx, form)` in both `Contexts`
            // and `Blocks` so live `Message::Relist` over resident blocks avoids redundant work.
            if let Some(shared) = self.serving.contexts().shared_entry(group_idx, &digest)
                && let Some(existing_id) = shared.id
                && shared.ctx == context
                && shared.form == form
                && self.blocks.catalogue.id_of(&key) == Some(existing_id)
            {
                if is_tail {
                    self.blocks.catalogue.mark_tail(existing_id);
                }
                continue;
            }
            let block_id = self.blocks.catalogue.identity_at(key, class, now);
            if is_tail {
                self.blocks.catalogue.mark_tail(block_id);
            }
            blocks.push((block_id, digest, context, form));
        }
        GroupCatalogue {
            blocks,
            tiered,
            held_keys,
        }
    }

    /// Asks the pool for its catalogue ([`Listing::Catalogue`]); with `forget`, its answer also
    /// has each group forget the blocks the pool no longer holds there.
    pub(in crate::scheduler) fn list_catalogue(&mut self, forget: bool) {
        self.pair.submit_cold(runtime::Request::List);
        self.tier.listing.push_back(Listing::Catalogue {
            forget,
            asked: self.clock.now(),
            seed: false,
        });
    }

    /// Asks the pool for its catalogue on behalf of an active `PrefixSeed`, tagging the queue
    /// entry so unrelated `Request::List` completions cannot miscount seed completion.
    pub(in crate::scheduler) fn list_catalogue_for_seed(&mut self) {
        self.pair.submit(runtime::Request::List);
        self.tier.listing.push_back(Listing::Catalogue {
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
        let mut all_held: HashSet<Key, FastBuildHasher> =
            HashSet::with_capacity_and_hasher(keys.len(), FastBuildHasher);
        for group in 0..self.groups.len() {
            let bit = self.listing_bit(group);
            let mut held: HashSet<Key, FastBuildHasher> =
                HashSet::with_capacity_and_hasher(keys.len(), FastBuildHasher);
            for &(key, .., group_mask, _) in &keys {
                if group_mask & bit != 0 {
                    held.insert(key);
                    all_held.insert(key);
                }
            }
            self.forget_unlisted(group, &held);
        }
        self.finish_forget_shrunk(&all_held);
    }

    /// Finalizes a [`Listing::Shrunk`] reconciliation once every group has forgotten its unlisted
    /// blocks, dropping stale eviction retries and re-checking drain progress.
    fn finish_forget_shrunk(&mut self, all_held: &HashSet<Key, FastBuildHasher>) {
        // Any key no longer held on any device group (for example, already evicted by a
        // declarative `SetTarget`) cannot be evicted again; drop stale pending evictions.
        if self.has_evict_retries() {
            let stale: HashSet<Key, FastBuildHasher> = self
                .blocks
                .evicts
                .pending_evicts
                .iter()
                .chain(self.blocks.evicts.kept.iter())
                .copied()
                .filter(|key| !all_held.contains(key) && !self.committing(key))
                .collect();
            if !stale.is_empty() {
                self.blocks
                    .evicts
                    .pending_evicts
                    .retain(|key| !stale.contains(key));
                self.blocks.evicts.kept.retain(|key| !stale.contains(key));
            }
        }
        self.perform();
        self.respond_to_drain();
    }

    /// Whether the scheduler tracks any published or pending cached block keys that a server-side
    /// shrink (`SetTarget`) could have evicted without emitting `Completion::Evicted`.
    pub(in crate::scheduler) fn has_cached_evictables(&self) -> bool {
        self.blocks.catalogue.has_published()
            || !self.blocks.evicts.pending_evicts.is_empty()
            || !self.blocks.evicts.kept.is_empty()
    }

    /// Asks the pool for its catalogue once a bound's shrink took the cached blocks past the
    /// arena's new end that only the cache held: the machine still knows them, and the answer
    /// has it forget them ([`Listing::Shrunk`]), so no reclaim asks the pool to evict a key it
    /// no longer holds. No online request waits on this post-shrink reconciliation, so it travels
    /// on [`Lane::Cold`] via [`Pair::submit_cold`].
    pub(in crate::scheduler) fn relist_shrunk(&mut self) {
        self.pair.submit_cold(runtime::Request::List);
        self.tier.listing.push_back(Listing::Shrunk);
    }

    /// The machine forgets each block of group `group` it knows by an identity whose key the
    /// pool's listing does not hold there (`held`) and that no commit of this scheduler still
    /// waits for: its host copy is kept when the tier holds one (`Demote`), else it is reclaimed
    /// (`Reclaim`), without an eviction of a key the pool no longer holds. Another session's
    /// evictions during a drain and a bound's shrink leave such blocks.
    fn forget_unlisted(&mut self, group: usize, held: &HashSet<Key, FastBuildHasher>) {
        let contexts = self.serving.contexts();
        let gone: Vec<(usize, bool)> = contexts
            .shared_blocks(group)
            .filter_map(|(digest, shared)| {
                let id = shared.id?;
                if self.blocks.evicts.vanished.contains(&id) {
                    return None;
                }
                let key = Key(digest.0);
                (!held.contains(&key) && !self.committing(&key))
                    .then(|| (id, contexts.has_tier_block(&digest)))
            })
            .collect();
        if !gone.is_empty() {
            tracing::info!(
                group,
                forgotten = gone.len(),
                "blocks the machine knows are no longer in the pool: the machine forgets them"
            );
        }
        for (block, is_tiered) in gone {
            if !self.blocks.evicts.vanished.insert(block) {
                continue;
            }
            if is_tiered {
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
        self.tier.relist
    }

    /// Total device bytes of one block of context class `class`.
    pub(in crate::scheduler) fn class_block_bytes(&self, class: u8) -> u64 {
        self.arenas
            .layout_classes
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
