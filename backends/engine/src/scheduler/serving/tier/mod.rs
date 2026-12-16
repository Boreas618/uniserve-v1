//! Host-tier prefix caching: catalogue listing, loading, storing, demotion, and switch-host detach.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crossbeam_channel::Sender;
use hlse_core::Machine as _;
use hlse_core::contexts::KeyForm;
use hlse_core::serving::{Catalogue, Input, Load, Prefetch, Store};
use storage::Key;
use storage::runtime::{self, Completion, GroupId, OwnerId};

use crate::scheduler::catalogue::FastBuildHasher;
use crate::scheduler::serving::{Loading, Prefetching, StoreEnd};
use crate::scheduler::types::DemotedUnheld;
use crate::scheduler::{KeepFailure, Reservations, Scheduler, StoreLoss};

mod load;
mod lru;
mod store;
#[cfg(test)]
mod tests;

/// One wire record from `Completion::Listing`.
type ListingKey = (Key, u8, u16, u8, runtime::Groups, runtime::Groups);

/// A `List` the scheduler submitted; within each lane (`Lane::Hot` vs `Lane::Cold`), the pool
/// answers them in the order submitted.
pub(in crate::scheduler) enum Listing {
    /// The machine's, for one or more coalesced arrivals: its answer is the catalogue the arrivals
    /// map (`Scheduler::listed`).
    Arrival {
        lists: Vec<hlse_core::serving::List>,
        /// Whether this `Request::List` was submitted on [`storage::queue::Lane::Cold`] (active
        /// online traffic) rather than [`storage::queue::Lane::Hot`].
        cold: bool,
        /// `false` until [`Pair::post`] flushes the request to the ring so additional arrivals in
        /// the same unposted step coalesce without losing linearizability.
        posted: bool,
    },
    /// A bound's, after a shrink that may have evicted cached blocks the machine knows: its
    /// answer has the machine forget the blocks the pool no longer holds (`Scheduler::listed`).
    Shrunk,
    /// The scheduler's own, asked at `asked` with no request waiting: every group's machine
    /// learns the blocks the pool holds there (`Catalogue`), having first forgotten, with
    /// `forget`, those it knows that the pool no longer holds (`Scheduler::listed`).
    Catalogue {
        forget: bool,
        asked: Instant,
        /// Generation id of the active `PrefixSeed` that issued this `List`, or `None` for
        /// ordinary background/startup catalogue listings.
        seed: Option<u64>,
    },
}

impl Listing {
    /// Whether this `Request::List` was submitted on [`storage::queue::Lane::Cold`].
    pub(in crate::scheduler) fn is_cold(&self) -> bool {
        matches!(
            self,
            Self::Shrunk | Self::Catalogue { .. } | Self::Arrival { cold: true, .. }
        )
    }
}

/// The queue a host-tier store waits in before it is submitted, and the units it takes in the
/// host: the group whose device copy it reads, the context class whose host region it fills, and
/// the reservation of that region it takes its units from. A store with no reservation takes
/// only the free units no reservation holds (`runtime::Request::Store::reservation`), so the
/// stores of a reclaim, which name the reservation the engine made for exactly the host copies
/// their tail needs, never compete for host units with the stores of the write policy, of
/// eviction pressure or of any other reclaim, and a failure of one of those drops none of them
/// ([`Scheduler::stored`]). Every bucket of a group shares the group's `copy_budget`, which
/// paces the device copy work its batches carry. One `Request::Store` names one bucket's keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(in crate::scheduler) struct Bucket {
    pub(in crate::scheduler) group: GroupId,
    pub(in crate::scheduler) class: u8,
    pub(in crate::scheduler) reservation: Option<u64>,
}

/// A host-tier store the machine emitted that has not ended yet.
pub(in crate::scheduler) struct Storing {
    /// The machine's store, answered once the host holds the copy.
    pub(in crate::scheduler) store: Store,
    /// The bucket the store waits in, or was submitted from.
    pub(in crate::scheduler) bucket: Bucket,
    /// Once the store is submitted to the pool, the device bytes its copy adds to its group's
    /// [`TierState::store_bytes_in_flight`]; `None` while it waits in its bucket's queue.
    pub(in crate::scheduler) submitted: Option<u64>,
}

/// One live unheld full block a `DemoteUnheld` keeps on the host: queued for its incremental
/// store wave, or waiting for a store of its key under way.
pub(super) struct QueuedDemote {
    pub(super) group_idx: usize,
    pub(super) block: usize,
    pub(super) key: Key,
}

/// Adaptive doubling + linear rate-fit quantum for incremental background slices.
///
/// Starts at `1`, doubles while well within budget (`O(log N)` clock reads), and caps the next
/// quantum by the live observed item rate (`done / elapsed`) multiplied by `remaining` so a
/// slice adapts to CPU speed, DRAM contention, and per-item cost without overshooting `deadline`
/// or introducing hard-coded magic chunk sizes.
pub(in crate::scheduler) fn next_slice_quantum(
    current: usize,
    done: usize,
    elapsed: Duration,
    remaining: Duration,
) -> usize {
    let doubled = current.saturating_mul(2).max(1);
    let elapsed_ns = elapsed.as_nanos();
    if elapsed_ns == 0 || done == 0 {
        return doubled;
    }
    let fit = (done as u128).saturating_mul(remaining.as_nanos()) / elapsed_ns;
    let fit = usize::try_from(fit).unwrap_or(usize::MAX);
    doubled.min(fit).max(1)
}

/// Incremental `Message::TailDemand` scan advanced post-dispatch within the measured online step
/// budget so large reclaim tails never starve online decode batches.
pub(in crate::scheduler) struct PendingTailDemand {
    pub(in crate::scheduler) blocks: Arc<[storage::protocol::CachedBlock]>,
    pub(in crate::scheduler) include_held: bool,
    pub(in crate::scheduler) cursor: usize,
    pub(in crate::scheduler) seen: HashSet<Key, FastBuildHasher>,
    pub(in crate::scheduler) counts: Vec<u32>,
    pub(in crate::scheduler) last_group: Option<(GroupId, usize)>,
    pub(in crate::scheduler) reply: Sender<Vec<u32>>,
}

/// Stage of one group's incremental `Completion::Listing` reconciliation.
enum ListingStage {
    /// Scanning `keys[cursor..]` for `group` (learning device/host blocks and recording `held`).
    ScanKeys {
        cursor: usize,
        held: HashSet<Key, FastBuildHasher>,
    },
    /// Scanning `Contexts::shared` backwards (`cursor` down to `0`) to forget blocks with
    /// `id < started_block_id` that are absent from `held` and were not committing at arrival.
    Forget {
        cursor: usize,
        held: HashSet<Key, FastBuildHasher>,
        forgotten: usize,
    },
}

/// Adaptive doubling + rate-fit pacer for one homogeneous cost domain within a background slice.
///
/// Keeping separate pacers for cheap read-only scans vs. heavier `Serving::take`/`perform()`
/// mutation bursts prevents a fast run of skipped entries from inflating the quantum before a
/// contiguous run of mutations hits the state machine.
pub(super) struct AdaptivePacer {
    elapsed: Duration,
    done: usize,
    pub(super) quantum: usize,
}

impl AdaptivePacer {
    pub(super) fn new() -> Self {
        Self {
            elapsed: Duration::ZERO,
            done: 0,
            quantum: 1,
        }
    }

    pub(super) fn reset(&mut self) {
        self.elapsed = Duration::ZERO;
        self.done = 0;
        self.quantum = 1;
    }

    pub(super) fn record(&mut self, items: usize, batch_elapsed: Duration, remaining: Duration) {
        self.done = self.done.saturating_add(items);
        self.elapsed = self.elapsed.saturating_add(batch_elapsed);
        if self.done > 0 {
            self.quantum = next_slice_quantum(self.quantum, self.done, self.elapsed, remaining);
        }
    }
}

/// Kind of incremental `Completion::Listing` reconciliation queued in [`PendingListing`].
enum PendingListingKind {
    /// Post-shrink reconciliation (`Listing::Shrunk`).
    Shrunk,
    /// Catalogue refresh (`Listing::Catalogue`).
    Catalogue {
        forget: bool,
        asked: Instant,
        seed: Option<u64>,
    },
    /// Coalesced continuation arrival listing (`Listing::Arrival`).
    Arrival {
        lists: Vec<hlse_core::serving::List>,
        relist: bool,
    },
}

/// Incremental `Completion::Listing` (`Listing::Catalogue`, `Listing::Shrunk`, or online
/// `Listing::Arrival`) advanced post-dispatch within the measured online step budget.
pub(in crate::scheduler) struct PendingListing {
    keys: Vec<ListingKey>,
    kind: PendingListingKind,
    /// Ordered group indices reconciled by this listing.
    groups: Vec<usize>,
    /// Index into `groups` currently being reconciled.
    group_cursor: usize,
    /// Monotonic `Catalogue::next_id()` captured when `Completion::Listing` arrived: any block
    /// with `id >= started_block_id` was published after the snapshot and is never forgotten.
    started_block_id: usize,
    /// Keys whose `Request::Commit` was in flight when `Completion::Listing` arrived, protecting
    /// them from `forget_unlisted` even if their `Completion::Committed` lands mid-scan.
    committing_at_start: HashSet<Key, FastBuildHasher>,
    stage: ListingStage,
    all_held: HashSet<Key, FastBuildHasher>,
    total_learned: usize,
}

/// In-flight `DemoteUnheld` offload tracking: classifies tail blocks and feeds superseded/sub-block
/// reclaims and unheld full-block demotions incrementally within existing ring
/// (`Pair::max_evict_keys` / `Pair::max_store_keys`), `copy_budget`, calibrated host-link
/// bandwidth, and measured online step duration, replying with [`DemotedUnheld`] once all queued
/// and issued host stores settle.
pub(in crate::scheduler) struct DemoteUnheld {
    pub(super) reply: Sender<DemotedUnheld>,
    /// The reservations the engine made for the host copies of this region's tail: the stores
    /// this demotion issues take their units from the one of their class.
    pub(super) reservations: Reservations,
    /// Unclassified tail blocks awaiting incremental classification into `queued_reclaims`,
    /// `queued_demotes`, or `pending` (`None` once every block has been classified).
    pub(super) unclassified: Option<(Arc<[storage::protocol::CachedBlock]>, usize)>,
    /// Block keys already classified across incremental slices of this `DemoteUnheld`, matching
    /// `PendingTailDemand::seen` so multi-page blocks are never double-queued.
    pub(super) seen: HashSet<Key, FastBuildHasher>,
    /// Pending host-store keys awaited by this region's `DemoteUnheld`, mapped to the exact
    /// `Contexts` block on this region to demote once the store of the key settles.
    pub(super) pending: HashMap<Key, QueuedDemote, FastBuildHasher>,
    /// Remaining superseded checkpoints and sub-block tail blocks queued for incremental
    /// `Input::Reclaim` slices bounded by `Pair::max_evict_keys()` and the online step budget.
    pub(super) queued_reclaims: VecDeque<usize>,
    /// Remaining live unheld full blocks queued per `(group, class)` for incremental
    /// `Input::Demote` waves bounded by `copy_budget`, calibrated link physics, and the online
    /// step budget.
    pub(super) queued_demotes: BTreeMap<(GroupId, u8), VecDeque<QueuedDemote>>,
    /// Why a live device block was not saved, the first cause met; with one the caller must not
    /// shrink this region.
    pub(super) unkept: Option<KeepFailure>,
    pub(super) blocks: u32,
    pub(super) bytes: u64,
    pub(super) by_class: Vec<u32>,
    /// Per-context-class count of live unheld blocks deferred because this pass's reservation
    /// reached its granted unit cap.
    pub(super) shortfall: Vec<u32>,
}

/// A `Message::EvictHost` under way: the keys whose host copies the pool was asked to drop
/// and has not answered for yet, and how many of the answered ones it dropped.
pub(in crate::scheduler) struct Freeing {
    reply: Sender<u32>,
    asked: HashSet<Key>,
    evicted: u32,
}

/// Keys whose host-tier store was triggered (or joined) by device eviction pressure, paired with
/// O(1) per-group and per-`(group, class)` counts so reserve accounting and shortage-stall checks
/// never scan all in-flight demotions.
#[derive(Default)]
pub(in crate::scheduler) struct EvictionDemotes {
    /// Active eviction-demote keys mapped to their `(group_index, class)` when known.
    keys: HashMap<Key, Option<(usize, u8)>, FastBuildHasher>,
    /// Exact count of active eviction-demote keys per `(group_index, class)`.
    by_group_class: HashMap<(usize, u8), usize>,
    /// Exact count of active eviction-demote keys per `group_index`.
    by_group: HashMap<usize, usize>,
    /// Count of active eviction-demote keys whose group could not be resolved at insertion.
    unattributed: usize,
}

impl EvictionDemotes {
    /// Records `key` as an active eviction-triggered demotion owned by `owner`.
    pub(in crate::scheduler) fn insert(&mut self, key: Key, owner: Option<(usize, u8)>) -> bool {
        if let Some(existing) = self.keys.get_mut(&key) {
            if existing.is_none()
                && let Some((group, class)) = owner
            {
                *existing = Some((group, class));
                self.unattributed = self.unattributed.saturating_sub(1);
                *self.by_group_class.entry((group, class)).or_insert(0) += 1;
                *self.by_group.entry(group).or_insert(0) += 1;
            }
            return false;
        }
        self.keys.insert(key, owner);
        match owner {
            Some((group, class)) => {
                *self.by_group_class.entry((group, class)).or_insert(0) += 1;
                *self.by_group.entry(group).or_insert(0) += 1;
            }
            None => {
                self.unattributed += 1;
            }
        }
        true
    }

    /// Removes `key`, returning whether it was tracked as an active eviction demotion.
    pub(in crate::scheduler) fn remove(&mut self, key: &Key) -> bool {
        let Some(owner) = self.keys.remove(key) else {
            return false;
        };
        match owner {
            Some((group, class)) => {
                if let Some(count) = self.by_group_class.get_mut(&(group, class)) {
                    *count = count.saturating_sub(1);
                    if *count == 0 {
                        self.by_group_class.remove(&(group, class));
                    }
                }
                if let Some(count) = self.by_group.get_mut(&group) {
                    *count = count.saturating_sub(1);
                    if *count == 0 {
                        self.by_group.remove(&group);
                    }
                }
            }
            None => {
                self.unattributed = self.unattributed.saturating_sub(1);
            }
        }
        true
    }

    /// Whether `key` is currently tracked as an active eviction demotion.
    #[inline]
    pub(in crate::scheduler) fn contains(&self, key: &Key) -> bool {
        self.keys.contains_key(key)
    }

    /// Number of currently tracked eviction-demote keys.
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(in crate::scheduler) fn len(&self) -> usize {
        self.keys.len()
    }

    /// Whether any active eviction demotion may return room to worker group `group` in O(1).
    #[inline]
    pub(in crate::scheduler) fn has_group(&self, group: usize) -> bool {
        self.unattributed > 0 || self.by_group.get(&group).copied().unwrap_or(0) > 0
    }

    /// Yields `(class, count)` for every context class with active eviction demotions on `group`.
    pub(in crate::scheduler) fn group_class_counts(
        &self,
        group: usize,
    ) -> impl Iterator<Item = (u8, usize)> + '_ {
        self.by_group_class
            .iter()
            .filter(move |&(&(g, _), &count)| g == group && count > 0)
            .map(|(&(_, class), &count)| (class, count))
    }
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
    pub(in crate::scheduler) closed_keys: HashSet<Key, FastBuildHasher>,
    /// The `Message::CloseHost` replies not yet sent: `true` once the closed regions hold no
    /// block of this scheduler, `false` when the regions are stored to again or detached first.
    pub(in crate::scheduler) pending_closes: Vec<Sender<bool>>,
    /// The keys of the blocks the switch under way stored to its switch-time host regions. A
    /// close ends the switch, after which every block the regions hold is an earlier switch's;
    /// a reservation short of units frees those first ([`Scheduler::evict_host`]).
    pub(in crate::scheduler) kept: HashSet<Key, FastBuildHasher>,
    /// The `Message::EvictHost`s waiting for the pool to answer their evictions.
    pub(in crate::scheduler) freeing: Vec<Freeing>,
    /// Advisory O(1) per-host-region LRU recency index; authoritative membership always resides in
    /// `hlse_core::contexts::Contexts::tier_blocks()`.
    pub(in crate::scheduler) host_lru: lru::HostLru,
    /// Keys of proactive/reactive steady-state host-tier LRU evictions currently awaiting
    /// `Completion::Evicted`, mapped to `(host_region, units)`.
    pub(in crate::scheduler) lru_evicting: HashMap<Key, (u8, u32), FastBuildHasher>,
    /// Total host units currently awaiting `Completion::Evicted` per host region.
    pub(in crate::scheduler) lru_evicting_units: HashMap<u8, u64>,
    /// The stores queued under each reservation so far, one unit each: an upper bound of the
    /// units the reservation has given out, since a store that ends without a new host block
    /// takes none. A yield checks it before any request gives way ([`Scheduler::begin_yield`]).
    pub(in crate::scheduler) reserved_stores: HashMap<u64, u32>,
    /// Calibrated host-link transfer rate (`bytes/s`) for load-phase lower-bound logging.
    pub(in crate::scheduler) host_link_bytes_per_second: Option<u64>,
    /// Keys the write policy offered to the host tier, each once.
    pub(in crate::scheduler) offered: HashSet<Key, FastBuildHasher>,
    /// Keys admitted into `Contexts.shared` after an immediate `Completion::Loaded` with no copy.
    pub(in crate::scheduler) unfilled_loaded: HashSet<Key, FastBuildHasher>,
    /// Machine `Store`s not yet ended, by the digest key they copy.
    pub(in crate::scheduler) storing: HashMap<Key, Storing, FastBuildHasher>,
    /// Queued host-tier store keys waiting to be submitted within `copy_budget`, by bucket.
    pub(in crate::scheduler) pending_stores: BTreeMap<Bucket, VecDeque<Key>>,
    /// Total device bytes of host-tier `Request::Store` batches currently in flight per group:
    /// the copy work the group's batches carry, which `copy_budget` paces whatever host units
    /// the stores take.
    pub(in crate::scheduler) store_bytes_in_flight: HashMap<GroupId, u64>,
    /// Keys of each host-tier store's copy the workers carry out, by `Store` request number,
    /// paired with the copy's `(group, class)` so `Message::DetachHost` can expedite and drain
    /// in-flight copies for detached classes.
    pub(in crate::scheduler) store_copies: HashMap<u64, (GroupId, u8, Vec<Key>)>,
    /// Keys of granted reclaims whose block a host-tier store still copies (O(1) removal in
    /// [`Scheduler::stored`]), mapped to whether every reclaim waiting behind the store was
    /// maintenance (`true` -> submit on `Lane::Cold`; `false` -> online shortage on `Lane::Hot`).
    pub(in crate::scheduler) behind_stores: HashMap<Key, bool, FastBuildHasher>,
    /// Keys whose host-tier store was triggered (or joined) by device eviction pressure.
    pub(in crate::scheduler) eviction_demotes: EvictionDemotes,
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
    /// Machine `Prefetch`es whose helper-owner loads have not all been answered.
    pub(in crate::scheduler) prefetching: Vec<Prefetching>,
    /// Machine `Prefetch`es waiting for a free helper slot and group room before starting.
    pub(in crate::scheduler) prefetches_waiting: VecDeque<Prefetch>,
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
    /// Incremental `Message::TailDemand` scans deferred out of `apply()` while online requests
    /// are active so large reclaim tails never block online batch dispatch.
    pub(in crate::scheduler) pending_tail_demands: VecDeque<PendingTailDemand>,
    /// Incremental `Completion::Listing` reconciliations (`Listing::Catalogue`, `Listing::Shrunk`,
    /// or online `Listing::Arrival`) deferred out of the pre-dispatch completion drain while online
    /// requests are active.
    pub(in crate::scheduler) pending_listings: VecDeque<PendingListing>,
    /// Detached host-tier digests deferred into bounded `AdaptivePacer` slices while online
    /// requests are active so detaching a large temporary switch-time host region never stalls an
    /// online scheduler step with tens of thousands of synchronous `ForgetTier` / `EvictHost` ops.
    pub(in crate::scheduler) pending_forget_tier: VecDeque<hlse_core::key::Key>,
    /// Membership index for [`Self::pending_forget_tier`] so repeated
    /// [`Scheduler::forget_detached_tier_blocks`] passes during one detach never enqueue the same
    /// digest twice while it awaits incremental drain.
    pending_forget_tier_queued: HashSet<hlse_core::key::Key, FastBuildHasher>,
    /// Background/maintenance `Completion::Stored` results deferred out of the pre-dispatch
    /// completion drain while online requests are active, digested post-dispatch in
    /// `AdaptivePacer` slices bounded by [`Scheduler::background_deadline`].
    pub(in crate::scheduler::serving) pending_stored: VecDeque<(Key, StoreEnd)>,
    /// Cumulative wall/CPU digestion duration and key count observed by
    /// `advance_pending_stored` during the current online `DemoteUnheld` offload, used to
    /// derive the per-half-step CPU key capacity for subsequent waves without magic constants.
    pub(in crate::scheduler) stored_cpu_elapsed: Duration,
    pub(in crate::scheduler) stored_cpu_keys: usize,
}

impl TierState {
    pub(in crate::scheduler) fn new(hosted: Vec<u8>) -> Self {
        Self {
            hosted,
            switch_hosted: Vec::new(),
            closed: Vec::new(),
            closed_keys: HashSet::with_hasher(FastBuildHasher),
            pending_closes: Vec::new(),
            kept: HashSet::with_hasher(FastBuildHasher),
            freeing: Vec::new(),
            host_lru: lru::HostLru::new(),
            lru_evicting: HashMap::with_hasher(FastBuildHasher),
            lru_evicting_units: HashMap::new(),
            reserved_stores: HashMap::new(),
            host_link_bytes_per_second: None,
            offered: HashSet::with_hasher(FastBuildHasher),
            unfilled_loaded: HashSet::with_hasher(FastBuildHasher),
            storing: HashMap::with_hasher(FastBuildHasher),
            pending_stores: BTreeMap::new(),
            store_bytes_in_flight: HashMap::new(),
            store_copies: HashMap::new(),
            behind_stores: HashMap::with_hasher(FastBuildHasher),
            eviction_demotes: EvictionDemotes::default(),
            listing: VecDeque::new(),
            catalogue_known: false,
            relist: false,
            loading: Vec::new(),
            loads_waiting: VecDeque::new(),
            prefetching: Vec::new(),
            prefetches_waiting: VecDeque::new(),
            load_copies: HashMap::new(),
            pending_detaches: Vec::new(),
            demoting: None,
            demoting_unheld: HashMap::new(),
            pending_tail_demands: VecDeque::new(),
            pending_listings: VecDeque::new(),
            pending_forget_tier: VecDeque::new(),
            pending_forget_tier_queued: HashSet::with_hasher(FastBuildHasher),
            pending_stored: VecDeque::new(),
            stored_cpu_elapsed: Duration::ZERO,
            stored_cpu_keys: 0,
        }
    }

    /// Yields `(class, key)` for every host-tier block currently being loaded or prefetched
    /// (`done.is_none()`), so scheduler statistics can exclude active loads from reclaimable host
    /// pages without exposing `Loading`/`Prefetching` internals.
    pub(in crate::scheduler) fn active_load_blocks(&self) -> impl Iterator<Item = (u8, Key)> + '_ {
        let loads = self.loading.iter().flat_map(|loading| {
            loading
                .blocks
                .iter()
                .filter_map(|&(class, _, key, done)| done.is_none().then_some((class, key)))
        });
        let prefetches = self.prefetching.iter().flat_map(|prefetching| {
            prefetching
                .blocks
                .iter()
                .filter_map(|&(class, _, key, done)| done.is_none().then_some((class, key)))
        });
        loads.chain(prefetches)
    }

    /// Records a measured `advance_pending_stored` slice so `demote_wave_limit` derives the
    /// scheduler's CPU digestion capacity per half-step directly from measured throughput.
    pub(in crate::scheduler) fn record_stored_cpu(&mut self, keys: usize, elapsed: Duration) {
        self.stored_cpu_keys = self.stored_cpu_keys.saturating_add(keys);
        self.stored_cpu_elapsed = self.stored_cpu_elapsed.saturating_add(elapsed);
    }

    /// Resets the measured `DemoteUnheld` completion throughput once no `DemoteUnheld` offload
    /// or deferred `Completion::Stored` queue remains active.
    pub(in crate::scheduler) fn maybe_reset_stored_cpu(&mut self) {
        if self.demoting_unheld.is_empty() && self.pending_stored.is_empty() {
            self.stored_cpu_elapsed = Duration::ZERO;
            self.stored_cpu_keys = 0;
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
    /// region to stores again, which answers the closes waiting on them with `false`. Returns
    /// whether any class was attached anew ([`Scheduler::attach_host`]).
    fn attach_switch_host(&mut self, classes: Vec<u8>, bps: Option<u64>) -> bool {
        let mut attached = false;
        for class in classes {
            if !self.hosted.contains(&class) && !self.switch_hosted.contains(&class) {
                self.switch_hosted.push(class);
                attached = true;
            }
        }
        if bps.is_some() {
            self.host_link_bytes_per_second = bps;
        }
        self.closed.clear();
        self.end_closes();
        attached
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

    /// Whether any pool `List` request is still in flight or mid-reconciliation in
    /// [`Self::pending_listings`].
    pub(in crate::scheduler) fn has_pending_listings(&self) -> bool {
        !self.listing.is_empty() || !self.pending_listings.is_empty()
    }

    /// Whether request `id` is currently waiting for an emitted arrival `List` (either in flight
    /// with the pool or mid-reconciliation in [`Self::pending_listings`]).
    pub(in crate::scheduler) fn is_awaiting_arrival_list(
        &self,
        id: proto::request::RequestId,
    ) -> bool {
        self.listing.iter().any(|entry| {
            matches!(
                entry,
                Listing::Arrival { lists, .. } if lists.iter().any(|list| list.request() == id)
            )
        }) || self.pending_listings.iter().any(|pending| {
            matches!(
                &pending.kind,
                PendingListingKind::Arrival { lists, .. }
                    if lists.iter().any(|list| list.request() == id)
            )
        })
    }

    /// Marks every queued [`Listing::Arrival`] as posted once [`Pair::post`] flushes the ring, so
    /// subsequent arrivals start a fresh `Request::List` and strictly preserve linearizability.
    pub(in crate::scheduler) fn mark_arrival_listings_posted(&mut self) {
        for entry in &mut self.listing {
            if let Listing::Arrival { posted, .. } = entry {
                *posted = true;
            }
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
    /// `Message::AttachHost`: the switch-time host regions of `classes` take stores and serve
    /// loads ([`TierState::attach_switch_host`]). When a class is attached anew, the scheduler
    /// learns the pool's catalogue (a cold-lane listing no request waits on): a region of the
    /// same name may already hold copies an earlier epoch of the same layout stored there, which
    /// the pool lists as loadable here only once this session's class is bound to the region.
    /// Learned, they serve this epoch's requests, and they are forgotten, with their host copies
    /// dropped ([`Self::forget_tier`]), when the region closes or detaches; unlearned, they would
    /// hold units of the region until it retires.
    pub(in crate::scheduler) fn attach_host(&mut self, classes: Vec<u8>, bps: Option<u64>) {
        // Flush any deferred detached-tier forgets before re-attaching a host region so stale
        // queued forgets from an earlier detach cannot erase freshly attached blocks.
        if !self.tier.pending_forget_tier.is_empty() {
            let remaining: Vec<hlse_core::key::Key> =
                self.tier.pending_forget_tier.drain(..).collect();
            self.tier.pending_forget_tier_queued.clear();
            self.forget_tier(remaining);
            self.perform();
        }
        if self.tier.attach_switch_host(classes, bps) {
            self.list_catalogue(false);
        }
    }

    /// Submits an arrival's catalogue listing (`Output::List`), coalescing concurrent unposted
    /// arrivals before [`Pair::post`] into one `Request::List`. While online GPU traffic is active
    /// with a measured step time, the request travels on [`storage::queue::Lane::Cold`] so the
    /// storage server steps `Maintenance::List` in bounded slices instead of executing a monolithic
    /// hot-lane scan.
    pub(in crate::scheduler) fn enqueue_arrival_list(&mut self, list: hlse_core::serving::List) {
        if let Some(Listing::Arrival { lists, .. }) = self
            .tier
            .listing
            .iter_mut()
            .rev()
            .find(|entry| matches!(entry, Listing::Arrival { posted: false, .. }))
        {
            lists.push(list);
            return;
        }
        let cold = self.online_step_time().is_some() || !self.handoff.imports.is_empty();
        if cold {
            self.pair.submit_cold(runtime::Request::List);
        } else {
            self.pair.submit(runtime::Request::List);
        }
        self.tier.listing.push_back(Listing::Arrival {
            lists: vec![list],
            cold,
            posted: false,
        });
    }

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
    /// An arrival's listing is the machine's: the blocks usable in each coalesced list's group,
    /// each by the identity the scheduler names its key by, its context and its key's form (a
    /// snapshot of an overwritten class, a tail where it holds fewer positions than a block, else
    /// by content or by prefix as its context is declared). A refusal lists nothing; the requests
    /// are admitted either way.
    ///
    /// The listing of a scheduler that serves again after a drain ([`Scheduler::lists_first`])
    /// also corrects what the machine knows: each block of the group the machine knows and the
    /// pool no longer lists as held (another session evicted it meanwhile) is forgotten before
    /// the request is admitted, keeping its host copy when the tier holds one (`Demote`;
    /// `Reclaim` otherwise), without an eviction, as a map's miss forgets what it found gone.
    /// A block still committing is not yet listed and is kept.
    pub(super) fn listed(&mut self, completion: Completion) -> bool {
        // Match the completion to the oldest pending entry from the lane (`Lane::Cold` vs
        // `Lane::Hot`) that produced it, because a `Lane::Hot` listing can complete ahead of an
        // in-flight `Lane::Cold` listing.
        let is_cold = self.pair.last_completion_lane() == Some(storage::queue::Lane::Cold);
        let entry = self
            .tier
            .listing
            .iter()
            .position(|entry| entry.is_cold() == is_cold)
            .and_then(|index| self.tier.listing.remove(index));
        let lists = match entry {
            Some(Listing::Arrival { lists, .. }) => lists,
            Some(Listing::Shrunk) => {
                if self.measured_step_time().is_some() {
                    let groups = (0..self.groups.len()).collect();
                    self.enqueue_pending_listing(completion, PendingListingKind::Shrunk, groups);
                } else {
                    self.forget_shrunk(completion);
                }
                return false;
            }
            Some(Listing::Catalogue {
                forget,
                asked,
                seed,
            }) => {
                let first_known = !std::mem::replace(&mut self.tier.catalogue_known, true);
                if !first_known
                    && (self.measured_step_time().is_some() || !self.handoff.imports.is_empty())
                {
                    let groups = (0..self.groups.len()).collect();
                    self.enqueue_pending_listing(
                        completion,
                        PendingListingKind::Catalogue {
                            forget,
                            asked,
                            seed,
                        },
                        groups,
                    );
                } else {
                    self.catalogued(completion, forget, asked);
                    if let Some(seed_id) = seed {
                        self.on_prefix_seed_listed(seed_id);
                    }
                }
                // The first catalogue answered, refused or not, admits the waiting requests.
                return first_known;
            }
            None => return false,
        };

        let mut groups: Vec<usize> = lists.iter().map(|list| list.group() as usize).collect();
        groups.sort_unstable();
        groups.dedup();

        // While a GPU step duration has been measured (including draining `running == 0` epochs)
        // or handoff imports are active, defer catalogue reconciliation of `Listing::Arrival`
        // into incremental post-dispatch `PendingListing` slices so a 200k-400k key snapshot never
        // blocks online batch dispatch or handover control messages. Keep `self.tier.relist`
        // active until reconciliation ends.
        if matches!(completion, Completion::Listing { .. })
            && (self.measured_step_time().is_some() || !self.handoff.imports.is_empty())
        {
            let relist = self.tier.relist;
            self.enqueue_pending_listing(
                completion,
                PendingListingKind::Arrival { lists, relist },
                groups,
            );
            return false;
        }

        let relist = std::mem::take(&mut self.tier.relist);
        let listing = matches!(completion, Completion::Listing { .. });
        let need_held = (relist && listing) || self.has_evict_retries();
        let mut learned = 0usize;
        if let Completion::Listing { keys } = completion {
            for group in groups {
                let GroupCatalogue {
                    blocks,
                    tiered,
                    held_keys,
                } = self.catalogue_of(&keys, group, need_held);
                if relist {
                    self.forget_unlisted(group, &held_keys);
                }
                if need_held {
                    self.clear_evict_retries(&held_keys);
                }
                let delta = blocks.len() + tiered.len();
                if delta > 0
                    && let Ok(group_u32) = u32::try_from(group)
                {
                    learned = learned.saturating_add(delta);
                    self.take(Catalogue::learned(group_u32, blocks, tiered));
                }
            }
            if learned > 0 && !self.arenas.overwritten.is_empty() && !self.requests.is_empty() {
                self.blocks.shared_snapshot_anchors_dirty = true;
            }
        }
        for list in lists {
            let request = list.request();
            self.take(list.listed(Vec::new(), Vec::new()));
            self.requests.mark_record_dirty(request);
        }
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
                self.control
                    .take(hlse_core::serving::ControlInput::MarkCarrier {
                        group: u32::from(group.0),
                        urgent: true,
                    });
            }
        }
        for &(group, _, class, _) in self.tier.load_copies.values() {
            if !self.tier.has_host_class(class) {
                self.control
                    .take(hlse_core::serving::ControlInput::MarkCarrier {
                        group: u32::from(group.0),
                        urgent: true,
                    });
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
        self.tier.kept.clear();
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

        self.forget_tier(digests);
        self.perform();
        self.try_finish_close_host();
    }

    /// The machine forgets the host-tier blocks `digests` (`Input::ForgetTier`), and the pool is
    /// asked to drop their host copies (`runtime::Request::EvictHost`). A host copy the
    /// scheduler forgot is one no request of it loads again, yet it keeps its unit in the host
    /// region until evicted; dropping it returns the unit, so both steady-state LRU eviction and
    /// reclaim reservations free units even while a successor epoch shares the permanent host
    /// region. The pool keeps any copy pinned by an active load or copy until that hold ends.
    ///
    /// The request travels on the cold lane: no request of this scheduler waits for its answer.
    /// The engine and the Storage Server it opens its session with are one build, whose
    /// buffer-pool runtime interface states `EvictHost`, so the session speaks it.
    pub(in crate::scheduler) fn forget_tier(&mut self, digests: Vec<hlse_core::key::Key>) {
        if digests.is_empty() {
            return;
        }
        let keys: Vec<Key> = digests.iter().map(|digest| Key(digest.0)).collect();
        for key in &keys {
            self.tier.kept.remove(key);
            self.tier.host_lru.remove(key);
        }
        self.take(Input::ForgetTier { digests });
        self.pair.submit_host_evicts(keys);
    }

    /// Returns `(host_region, units_per_block)` for permanent host-tier class `class`, if its
    /// layout declares a `Medium::Host` region.
    pub(in crate::scheduler::serving) fn class_host_region_units(
        &self,
        class: u8,
    ) -> Option<(u8, u32)> {
        let (region, units) = self.arenas.layout_classes.get(usize::from(class))?.host?;
        if self.arenas.layout_regions.get(usize::from(region)) != Some(&runtime::Medium::Host) {
            return None;
        }
        Some((region, units.max(1)))
    }

    /// Authoritative unit capacity of host region `host_region` (`numbered_bytes / part_bytes`).
    pub(in crate::scheduler::serving) fn host_region_capacity_units(&self, host_region: u8) -> u64 {
        let arena = self.arena(host_region);
        let Some(part) = self
            .arenas
            .part_bytes
            .get(&arena)
            .copied()
            .filter(|&bytes| bytes > 0)
        else {
            return 0;
        };
        let bytes = self.arenas.numbered_bytes.get(&arena).copied().unwrap_or(0);
        bytes / part
    }

    /// Records or promotes `key` to MRU head in its permanent host region's advisory LRU index.
    pub(in crate::scheduler::serving) fn touch_host_lru(&mut self, key: Key, class: u8) {
        if let Some((region, units)) = self.class_host_region_units(class) {
            self.tier.host_lru.touch(key, region, class, units);
        }
    }

    /// Evicts up to `needed_units` least-recently-used host-tier blocks from permanent host region
    /// `host_region` via `Input::ForgetTier` + `Request::EvictHost`, skipping blocks currently
    /// being loaded/prefetched or stored and preferring host-only blocks (`!on_device`) before
    /// redundant device-mirrored copies. Returns the total host units queued for eviction.
    pub(in crate::scheduler::serving) fn evict_host_lru_for_region(
        &mut self,
        host_region: u8,
        needed_units: u64,
    ) -> u64 {
        if needed_units == 0 {
            return 0;
        }
        let reading: HashSet<Key, FastBuildHasher> =
            self.tier.active_load_blocks().map(|(_, key)| key).collect();
        let contexts = self.serving.contexts();
        let mut stale = Vec::new();
        let mut host_only = Vec::new();
        let mut mirrored = Vec::new();
        let mut host_only_units = 0u64;

        for (key, _, units) in self.tier.host_lru.iter_lru(host_region) {
            let digest = hlse_core::key::Key(key.0);
            if !contexts.has_tier_block(&digest) {
                stale.push(key);
                continue;
            }
            if reading.contains(&key)
                || self.tier.storing.contains_key(&key)
                || self.tier.lru_evicting.contains_key(&key)
            {
                continue;
            }
            let on_device = (0..self.groups.len()).any(|group| {
                contexts
                    .shared_entry(group, &digest)
                    .is_some_and(|entry| entry.id.is_some())
            });
            if on_device {
                mirrored.push((digest, key, units));
            } else {
                host_only.push((digest, key, units));
                host_only_units = host_only_units.saturating_add(u64::from(units));
                if host_only_units >= needed_units {
                    break;
                }
            }
        }

        for key in stale {
            self.tier.host_lru.remove(&key);
        }

        let mut digests = Vec::new();
        let mut tracked = Vec::new();
        let mut evicted_units = 0u64;
        for (digest, key, units) in host_only.into_iter().chain(mirrored) {
            if evicted_units >= needed_units {
                break;
            }
            digests.push(digest);
            tracked.push((key, units));
            evicted_units = evicted_units.saturating_add(u64::from(units));
        }

        if digests.is_empty() {
            return 0;
        }

        for &(key, units) in &tracked {
            self.tier.offered.remove(&key);
            self.tier.unfilled_loaded.remove(&key);
            self.tier.closed_keys.remove(&key);
            self.tier.lru_evicting.insert(key, (host_region, units));
        }
        *self.tier.lru_evicting_units.entry(host_region).or_default() += evicted_units;
        self.forget_tier(digests);
        self.perform();
        evicted_units
    }

    /// `Message::EvictHost`: frees up to `units` units of the switch-time host region of class
    /// `class`, whose free units a reclaim's reservation found short. A host-tier block of the
    /// class that no group's device holds a copy of and no load under way reads is occupancy
    /// that can be released now: no request holds it, and forgetting it loses only a cache
    /// entry. Those an earlier switch left in the region (no request hit them since) go before
    /// those the switch under way kept there ([`TierState::kept`]); at most `units` of them are
    /// forgotten and their host copies evicted ([`Self::forget_tier`]). `reply` is answered,
    /// once the pool answered every eviction, with the copies it dropped
    /// ([`Self::host_evicted`]); at once with 0 when no block qualifies.
    pub(in crate::scheduler) fn evict_host(&mut self, class: u8, units: u32, reply: Sender<u32>) {
        let reading: HashSet<Key, FastBuildHasher> =
            self.tier.active_load_blocks().map(|(_, key)| key).collect();
        let contexts = self.serving.contexts();
        let (mut earlier, mut kept) = (Vec::new(), Vec::new());
        let mut seen: HashSet<Key, FastBuildHasher> = HashSet::with_hasher(FastBuildHasher);
        let target = usize::try_from(units).unwrap_or(usize::MAX);
        let mut stale = Vec::new();

        // First scan the advisory LRU index for this class's host region so victims are evicted in
        // true least-recently-used order (coldest blocks first), prioritizing `!kept` before `kept`.
        if let Some((host_region, _)) = self.class_host_region_units(class) {
            for (key, entry_class, _) in self.tier.host_lru.iter_lru(host_region) {
                if entry_class != class {
                    continue;
                }
                let digest = hlse_core::key::Key(key.0);
                if !contexts.has_tier_block(&digest) {
                    stale.push(key);
                    continue;
                }
                let on_device = (0..self.groups.len()).any(|group| {
                    contexts
                        .shared_entry(group, &digest)
                        .is_some_and(|entry| entry.id.is_some())
                });
                if on_device || reading.contains(&key) {
                    continue;
                }
                seen.insert(key);
                if self.tier.kept.contains(&key) {
                    kept.push(digest);
                } else {
                    earlier.push(digest);
                    if earlier.len() >= target {
                        break;
                    }
                }
            }
        }

        // Fallback over authoritative `Contexts::tier_blocks()` for switch-time regions or any
        // blocks not tracked in `host_lru`.
        if earlier.len().saturating_add(kept.len()) < target {
            for (digest, shared) in contexts.tier_blocks() {
                let key = Key(digest.0);
                if seen.contains(&key) {
                    continue;
                }
                let on_device = (0..self.groups.len()).any(|group| {
                    contexts
                        .shared_entry(group, &digest)
                        .is_some_and(|entry| entry.id.is_some())
                });
                if self.arenas.contexts.get(shared.ctx) != Some(&class)
                    || on_device
                    || reading.contains(&key)
                {
                    continue;
                }
                if self.tier.kept.contains(&key) {
                    kept.push(digest);
                } else {
                    earlier.push(digest);
                }
            }
        }
        for key in stale {
            self.tier.host_lru.remove(&key);
        }
        let digests: Vec<hlse_core::key::Key> =
            earlier.into_iter().chain(kept).take(target).collect();
        if digests.is_empty() {
            let _ = reply.send(0);
            return;
        }

        let asked: HashSet<Key> = digests.iter().map(|digest| Key(digest.0)).collect();
        for key in &asked {
            self.tier.offered.remove(key);
            self.tier.unfilled_loaded.remove(key);
            self.tier.closed_keys.remove(key);
        }
        tracing::info!(
            scheduler = self.policy.index,
            class,
            units,
            forgotten = asked.len(),
            "a reclaim's host reservation is short: the scheduler forgets the host-tier blocks \
             no device holds and no load reads, and the pool drops their copies"
        );
        self.tier.freeing.push(Freeing {
            reply,
            asked,
            evicted: 0,
        });
        self.forget_tier(digests);
        self.perform();
        self.try_finish_close_host();
    }

    /// The pool answered the `Request::EvictHost` of `asked` with `completion`: each
    /// `Message::EvictHost` waiting on these keys counts the copies the pool dropped
    /// (`Completion::Evicted`; a refusal dropped none) and is answered once none of its keys is
    /// unanswered.
    pub(in crate::scheduler) fn host_evicted(&mut self, asked: &[Key], completion: &Completion) {
        let mut lru_woke = false;
        for key in asked {
            if let Some((region, units)) = self.tier.lru_evicting.remove(key) {
                lru_woke = true;
                if let Some(remaining) = self.tier.lru_evicting_units.get_mut(&region) {
                    *remaining = remaining.saturating_sub(u64::from(units));
                    if *remaining == 0 {
                        self.tier.lru_evicting_units.remove(&region);
                    }
                }
            }
        }
        if !self.tier.freeing.is_empty() {
            let dropped: HashSet<Key> = match completion {
                Completion::Evicted { keys } => keys.iter().copied().collect(),
                _ => HashSet::new(),
            };
            for freeing in &mut self.tier.freeing {
                for key in asked {
                    if freeing.asked.remove(key) && dropped.contains(key) {
                        freeing.evicted = freeing.evicted.saturating_add(1);
                    }
                }
            }
            let (answered, waiting): (Vec<Freeing>, Vec<Freeing>) =
                std::mem::take(&mut self.tier.freeing)
                    .into_iter()
                    .partition(|freeing| freeing.asked.is_empty());
            self.tier.freeing = waiting;
            for freeing in answered {
                let _ = freeing.reply.send(freeing.evicted);
            }
        }
        if lru_woke && !self.tier.pending_stores.is_empty() {
            self.flush_stores();
        }
    }

    /// Answers the pending closes with `true` once the closed host regions hold no block of
    /// this scheduler and no store into a closed class is still in flight (one that ends held
    /// adds its block to the regions, [`Self::stored`]).
    pub(in crate::scheduler) fn try_finish_close_host(&mut self) {
        if self.tier.pending_closes.is_empty() || !self.tier.closed_keys.is_empty() {
            return;
        }
        let storing_closed = self
            .tier
            .storing
            .values()
            .any(|storing| self.tier.closed.contains(&storing.bucket.class));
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
        let detached_buckets: Vec<Bucket> = self
            .tier
            .pending_stores
            .keys()
            .copied()
            .filter(|bucket| !self.tier.stores_class(bucket.class))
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
                    .map(|key| (key, StoreEnd::Lost(StoreLoss::Dropped))),
            );
        }

        // A detached class cannot accept stores. Fail any already-queued buckets of detached
        // classes immediately and complete non-paced demotions synchronously; online-paced
        // unclassified demotions settle on the next post-dispatch background slice.
        if !self.tier.demoting_unheld.is_empty() {
            let mut regions_to_check = Vec::new();
            let TierState {
                hosted,
                switch_hosted,
                closed,
                demoting_unheld,
                ..
            } = &mut self.tier;
            let stores_class = |class: u8| {
                hosted.contains(&class)
                    || (switch_hosted.contains(&class) && !closed.contains(&class))
            };
            for (&region, demote) in demoting_unheld.iter_mut() {
                let detached_keys: Vec<(GroupId, u8)> = demote
                    .queued_demotes
                    .keys()
                    .copied()
                    .filter(|&(_, class)| !stores_class(class))
                    .collect();
                if !detached_keys.is_empty() {
                    demote.unkept.get_or_insert(KeepFailure::NoHostTier);
                    for bucket_key in detached_keys {
                        demote.queued_demotes.remove(&bucket_key);
                    }
                    regions_to_check.push(region);
                }
            }
            if self.measured_step_time().is_none() {
                self.advance_demote_unheld(None, &mut || false);
                self.flush_evicts();
            }
            if !regions_to_check.is_empty() || self.measured_step_time().is_none() {
                self.reply_to_demote();
            }
        }
    }

    /// Whether any host-tier `Store` or `Load` targeting a detached class matching `filter`
    /// (empty = all detached classes) is still in flight with the buffer pool or workers.
    fn has_detached_host_in_flight(&self, filter: &[u8]) -> bool {
        let detached = |class: u8| {
            !self.tier.has_host_class(class) && (filter.is_empty() || filter.contains(&class))
        };
        self.tier
            .storing
            .values()
            .any(|storing| detached(storing.bucket.class))
            || self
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
            || self.tier.prefetching.iter().any(|prefetching| {
                prefetching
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
            .filter(|(digest, shared)| {
                !self.tier.pending_forget_tier_queued.contains(digest)
                    && self
                        .arenas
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
            if self.measured_step_time().is_some() {
                for digest in digests {
                    if self.tier.pending_forget_tier_queued.insert(digest) {
                        self.tier.pending_forget_tier.push_back(digest);
                    }
                }
            } else {
                self.forget_tier(digests);
                self.perform();
            }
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
                    self.touch_host_lru(key, class);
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
            seed: None,
        });
    }

    /// Asks the pool for its catalogue on behalf of active `PrefixSeed` generation `seed_id`,
    /// tagging the queue entry so stale or unrelated `Request::List` completions cannot miscount
    /// seed completion. Submitted on [`storage::queue::Lane::Cold`] so the single-threaded Storage
    /// Server advances the scan in bounded `maintenance_slice` quanta instead of blocking online
    /// serving epochs with an unbounded hot-lane scan.
    pub(in crate::scheduler) fn list_catalogue_for_seed(&mut self, seed_id: u64) {
        self.pair.submit_cold(runtime::Request::List);
        self.tier.listing.push_back(Listing::Catalogue {
            forget: false,
            asked: self.clock.now(),
            seed: Some(seed_id),
        });
    }

    /// A bound's listing ([`Listing::Shrunk`]): every group forgets the blocks the listing no
    /// longer holds there ([`Self::forget_unlisted`]). A refusal lists nothing and forgets
    /// nothing.
    fn forget_shrunk(&mut self, completion: Completion) {
        let Completion::Listing { keys } = completion else {
            return;
        };
        let need_all_held = self.has_evict_retries();
        let multi_group = self.groups.len() > 1;
        let mut all_held: HashSet<Key, FastBuildHasher> = HashSet::with_capacity_and_hasher(
            if need_all_held && multi_group {
                keys.len()
            } else {
                0
            },
            FastBuildHasher,
        );
        for group in 0..self.groups.len() {
            let bit = self.listing_bit(group);
            // Size from the group's known device blocks rather than `keys.len()`, which can
            // include tens of thousands of host-only keys whose `group_mask & bit == 0`.
            let cap = self
                .serving
                .contexts()
                .shared_blocks(group)
                .len()
                .min(keys.len());
            let mut held: HashSet<Key, FastBuildHasher> =
                HashSet::with_capacity_and_hasher(cap, FastBuildHasher);
            for &(key, .., group_mask, _) in &keys {
                if group_mask & bit != 0 {
                    held.insert(key);
                    if need_all_held && multi_group {
                        all_held.insert(key);
                    }
                }
            }
            self.forget_unlisted(group, &held);
            if need_all_held && !multi_group {
                all_held = held;
            }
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
                self.blocks.evicts.pending_evicts.remove_all(&stale);
                self.blocks.evicts.kept.remove_all(&stale);
                for key in &stale {
                    self.blocks.evicts.kept_maintenance.remove(key);
                    self.blocks.reserve.kept(key);
                }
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
    ///
    /// Coalesces into an already-queued trailing [`Listing::Shrunk`] whose `Request::List` is
    /// still buffered in `held(OrderLane::Cold)`: both `Lane::Cold` and `tier.listing` are
    /// strictly FIFO, so any unposted trailing `Listing::Shrunk` is guaranteed to execute on the
    /// Storage Server strictly after the `SetTarget` whose `Completion::Resized` just triggered
    /// this call. This bounds pending post-shrink listings to at most one in-flight plus one held
    /// instead of accumulating an unbounded backlog of full-catalogue scans.
    pub(in crate::scheduler) fn relist_shrunk(&mut self) {
        if matches!(
            self.tier.listing.iter().rev().find(|entry| entry.is_cold()),
            Some(Listing::Shrunk)
        ) && self.pair.has_held_cold_list()
        {
            return;
        }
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

    /// Shortest positive measured GPU step duration across served shapes, independent of whether
    /// requests are currently active (`None` only before any step has been measured).
    ///
    /// Used as the CPU maintenance slicing timebase so draining (`running == 0`) epochs still
    /// slice large background queues (`pending_listings`, `pending_forget_tier`, `pending_stored`,
    /// `pending_tail_demands`, `demote_unheld`) and poll handover control messages without
    /// multi-hundred-millisecond uninterruptible CPU stalls.
    pub(in crate::scheduler) fn measured_step_time(&self) -> Option<Duration> {
        self.exec
            .step_times
            .values()
            .copied()
            .filter(|&micros| micros > 0)
            .min()
            .map(Duration::from_micros)
    }

    /// Shortest positive measured GPU step duration across served shapes while online requests are
    /// active (`None` when idle or before any step has been measured).
    ///
    /// Governs GPU/PCIe copy-bandwidth throttling (`effective_copy_budget`, `demote_wave_limit`,
    /// single-wave-in-flight pacing) so draining (`running == 0`) epochs transfer KV at full link
    /// speed while still keeping CPU maintenance slices responsive via [`Self::measured_step_time`].
    pub(in crate::scheduler) fn online_step_time(&self) -> Option<Duration> {
        if self.requests.is_empty() {
            return None;
        }
        self.measured_step_time()
    }

    /// Wall-clock deadline for one turn's post-dispatch background maintenance, derived strictly
    /// from [`Self::measured_step_time`]: at most half of one measured GPU step (`step_time / 2`)
    /// from `step_start`, so worst-case pre-dispatch completion work (`<= step_time / 2`) plus
    /// post-dispatch staging (`<= step_time / 2`) stays within one normal step time—both while
    /// serving online traffic and while draining (`running == 0`) alongside handover control RPCs.
    /// Returns `None` only before any step has been measured.
    pub(in crate::scheduler) fn background_deadline(&self, step_start: Instant) -> Option<Instant> {
        let step_time = self.measured_step_time()?;
        Some(step_start + step_time / 2)
    }

    /// Effective per-group host-store wave byte cap (`None` = ring-bounded only):
    /// - Explicit `copy_budget > 0` always governs.
    /// - When `copy_budget == 0` and online requests are active with a measured step time and
    ///   calibrated `host_link_bytes_per_second`, caps each wave to the exact bytes the host link
    ///   transfers during one measured GPU step (`bps * step_time`), preventing multi-gigabyte
    ///   `Request::Store` bursts from stalling online traffic or the buffer pool.
    /// - When idle or uncalibrated, returns `None` (full ring capacity).
    pub(in crate::scheduler) fn effective_copy_budget(&self) -> Option<u64> {
        if self.policy.budget.copy_budget > 0 {
            return Some(self.policy.budget.copy_budget);
        }
        let step_time = self.online_step_time()?;
        let bps = self.tier.host_link_bytes_per_second.filter(|&b| b > 0)?;
        let bytes = u128::from(bps).saturating_mul(step_time.as_nanos()) / 1_000_000_000u128;
        Some(u64::try_from(bytes).unwrap_or(u64::MAX).max(1))
    }

    /// Whether any deferred background maintenance (`TailDemand`, `Completion::Stored`,
    /// `Completion::Listing`, detached-host `ForgetTier`, or `DemoteUnheld`) has work immediately
    /// ready to advance on the next scheduler step.
    pub(in crate::scheduler) fn has_ready_background(&self) -> bool {
        !self.tier.pending_tail_demands.is_empty()
            || !self.tier.pending_stored.is_empty()
            || !self.tier.pending_listings.is_empty()
            || !self.tier.pending_forget_tier.is_empty()
            || self.has_ready_demote_unheld()
    }

    /// Advances deferred background maintenance strictly after online batch dispatch and ring
    /// posting, bounded by [`Self::background_deadline`] and yielding immediately when
    /// `should_yield()` reports an inbox message. Returns `true` if any work emitted new
    /// queue-pair requests requiring `flush` + `post`.
    pub(in crate::scheduler) fn advance_background(
        &mut self,
        step_start: Instant,
        should_yield: &mut dyn FnMut() -> bool,
    ) -> bool {
        if !self.has_ready_background() {
            return false;
        }
        let deadline = self.background_deadline(step_start);
        if should_yield() || deadline.is_some_and(|limit| Instant::now() >= limit) {
            return false;
        }
        let mut posted_work = false;
        if !self.tier.pending_tail_demands.is_empty() {
            self.advance_tail_demands(deadline, should_yield);
        }
        if !self.tier.pending_stored.is_empty()
            && deadline.is_none_or(|limit| Instant::now() < limit)
            && !should_yield()
        {
            posted_work |= self.advance_pending_stored(deadline, should_yield);
        }
        if !self.tier.pending_listings.is_empty()
            && deadline.is_none_or(|limit| Instant::now() < limit)
            && !should_yield()
        {
            posted_work |= self.advance_pending_listings(deadline, should_yield);
        }
        if !self.tier.pending_forget_tier.is_empty()
            && deadline.is_none_or(|limit| Instant::now() < limit)
            && !should_yield()
        {
            posted_work |= self.advance_pending_forget_tier(deadline, should_yield);
        }
        if self.has_ready_demote_unheld()
            && deadline.is_none_or(|limit| Instant::now() < limit)
            && !should_yield()
        {
            posted_work |= self.advance_demote_unheld(deadline, should_yield);
        }
        self.reply_to_demote();
        self.tier.maybe_reset_stored_cpu();
        posted_work
    }

    /// Drains queued detached-host `ForgetTier` digests in adaptive time-bounded slices so
    /// detaching a large switch-time host region never stalls online batch dispatch.
    fn advance_pending_forget_tier(
        &mut self,
        deadline: Option<Instant>,
        should_yield: &mut dyn FnMut() -> bool,
    ) -> bool {
        let mut emitted = false;
        let mut pacer = AdaptivePacer::new();
        while !self.tier.pending_forget_tier.is_empty() {
            if should_yield() || deadline.is_some_and(|limit| Instant::now() >= limit) {
                break;
            }
            let take = if deadline.is_some() {
                pacer.quantum.min(self.tier.pending_forget_tier.len())
            } else {
                self.tier.pending_forget_tier.len()
            };
            let batch_start = deadline.map(|_| Instant::now());
            let chunk: Vec<hlse_core::key::Key> =
                self.tier.pending_forget_tier.drain(..take).collect();
            for digest in &chunk {
                self.tier.pending_forget_tier_queued.remove(digest);
            }
            let count = chunk.len();
            self.forget_tier(chunk);
            self.perform();
            emitted = true;
            if let (Some(limit), Some(started)) = (deadline, batch_start) {
                let done_at = Instant::now();
                let batch_elapsed = done_at.saturating_duration_since(started);
                let remaining = limit.saturating_duration_since(done_at);
                pacer.record(count.max(1), batch_elapsed, remaining);
            }
        }
        emitted
    }

    /// Enqueues a `Completion::Listing` (`Listing::Catalogue`, `Listing::Shrunk`, or online
    /// `Listing::Arrival`) for incremental post-dispatch reconciliation while online requests are
    /// active.
    fn enqueue_pending_listing(
        &mut self,
        completion: Completion,
        kind: PendingListingKind,
        groups: Vec<usize>,
    ) {
        let Completion::Listing { keys } = completion else {
            match kind {
                PendingListingKind::Catalogue { seed, .. } => {
                    tracing::warn!(
                        scheduler = self.policy.index,
                        ?completion,
                        "the buffer pool did not list its catalogue: the scheduler's groups know \
                         only the blocks they publish"
                    );
                    if let Some(seed_id) = seed {
                        self.on_prefix_seed_listed(seed_id);
                    }
                }
                PendingListingKind::Arrival { lists, relist } => {
                    if relist {
                        self.tier.relist = false;
                    }
                    for list in lists {
                        let request = list.request();
                        self.take(list.listed(Vec::new(), Vec::new()));
                        self.requests.mark_record_dirty(request);
                    }
                    self.perform();
                    if relist {
                        self.admit();
                        self.perform();
                    }
                }
                PendingListingKind::Shrunk => {}
            }
            return;
        };
        let started_block_id = self.blocks.catalogue.next_id();
        let committing_at_start: HashSet<Key, FastBuildHasher> =
            self.blocks.publishes.committing_keys().collect();
        self.tier.pending_listings.push_back(PendingListing {
            keys,
            kind,
            groups,
            group_cursor: 0,
            started_block_id,
            committing_at_start,
            stage: ListingStage::ScanKeys {
                cursor: 0,
                held: HashSet::with_hasher(FastBuildHasher),
            },
            all_held: HashSet::with_hasher(FastBuildHasher),
            total_learned: 0,
        });
    }

    /// Advances queued `PendingListing` reconciliations in adaptive doubling + rate-fit quanta
    /// bounded by `deadline` and `should_yield()`. Separate scan and mutation pacers prevent a
    /// long run of cheap already-known keys from inflating the mutation quantum before a
    /// contiguous burst of `Serving::take` + `perform()` updates. Returns `true` if any `perform`
    /// emitted queue-pair requests.
    fn advance_pending_listings(
        &mut self,
        deadline: Option<Instant>,
        should_yield: &mut dyn FnMut() -> bool,
    ) -> bool {
        let mut emitted = false;
        let tables = self.catalogue_tables();
        let mut scan_pacer = AdaptivePacer::new();
        let mut mut_pacer = AdaptivePacer::new();

        while let Some(mut pending) = self.tier.pending_listings.pop_front() {
            let group_count = self.groups.len();
            let mut yielded = false;

            while pending.group_cursor < pending.groups.len() {
                if should_yield() || deadline.is_some_and(|limit| Instant::now() >= limit) {
                    yielded = true;
                    break;
                }

                let group = pending.groups[pending.group_cursor];
                if group >= group_count {
                    pending.group_cursor += 1;
                    scan_pacer.reset();
                    mut_pacer.reset();
                    continue;
                }

                let is_shrunk = matches!(pending.kind, PendingListingKind::Shrunk);
                let forget = match &pending.kind {
                    PendingListingKind::Shrunk => true,
                    PendingListingKind::Catalogue { forget, .. } => *forget,
                    PendingListingKind::Arrival { relist, .. } => *relist,
                };
                let bit = self.listing_bit(group);
                let has_retries = !is_shrunk && self.has_evict_retries();

                match &mut pending.stage {
                    ListingStage::ScanKeys { cursor, held } => {
                        let remaining_keys = pending.keys.len().saturating_sub(*cursor);
                        let scan_cap = if deadline.is_some() {
                            scan_pacer.quantum.min(remaining_keys)
                        } else {
                            remaining_keys
                        };
                        let mut_cap = if deadline.is_some() {
                            mut_pacer.quantum
                        } else {
                            usize::MAX
                        };
                        let batch_start = deadline.map(|_| Instant::now());
                        let now = batch_start.unwrap_or_else(Instant::now);
                        let mut blocks = Vec::new();
                        let mut tiered = Vec::new();
                        let mut processed = 0usize;

                        for &(key, class, tokens, _, held_mask, hosts) in
                            &pending.keys[*cursor..*cursor + scan_cap]
                        {
                            processed += 1;
                            if !is_shrunk {
                                let cidx = usize::from(class);
                                let loadable = hosts & bit != 0
                                    && tables.class_hosted[cidx]
                                    && usize::from(tokens) >= tables.block_size;
                                if loadable && let Some(context) = tables.class_to_ctx[cidx] {
                                    let digest = hlse_core::key::Key(key.0);
                                    if !self.serving.contexts().has_tier_block(&digest) {
                                        let form = if tables.class_overwritten[cidx] {
                                            KeyForm::Snapshot
                                        } else if tables
                                            .ctx_by_content
                                            .get(context)
                                            .copied()
                                            .unwrap_or(false)
                                        {
                                            KeyForm::Content
                                        } else {
                                            KeyForm::Prefix
                                        };
                                        tiered.push((digest, context, form));
                                        self.touch_host_lru(key, class);
                                    }
                                    self.tier.offered.insert(key);
                                }
                            }
                            if held_mask & bit != 0 {
                                if forget {
                                    held.insert(key);
                                }
                                if is_shrunk {
                                    pending.all_held.insert(key);
                                } else {
                                    if has_retries {
                                        self.clear_evict_retry_key(&key);
                                    }
                                    let cidx = usize::from(class);
                                    if let Some(context) = tables.class_to_ctx[cidx] {
                                        let is_tail = usize::from(tokens) < tables.block_size;
                                        let form = if tables.class_overwritten[cidx] {
                                            KeyForm::Snapshot
                                        } else if is_tail {
                                            KeyForm::Tail
                                        } else if tables
                                            .ctx_by_content
                                            .get(context)
                                            .copied()
                                            .unwrap_or(false)
                                        {
                                            KeyForm::Content
                                        } else {
                                            KeyForm::Prefix
                                        };
                                        let digest = hlse_core::key::Key(key.0);
                                        if let Some(shared) =
                                            self.serving.contexts().shared_entry(group, &digest)
                                            && let Some(existing_id) = shared.id
                                            && shared.ctx == context
                                            && shared.form == form
                                            && self.blocks.catalogue.id_of(&key)
                                                == Some(existing_id)
                                        {
                                            if is_tail {
                                                self.blocks.catalogue.mark_tail(existing_id);
                                            }
                                        } else {
                                            let block_id =
                                                self.blocks.catalogue.identity_at(key, class, now);
                                            if is_tail {
                                                self.blocks.catalogue.mark_tail(block_id);
                                            }
                                            blocks.push((block_id, digest, context, form));
                                        }
                                    }
                                }
                            }
                            if blocks.len() + tiered.len() >= mut_cap {
                                break;
                            }
                        }

                        *cursor += processed;
                        let delta = blocks.len() + tiered.len();
                        if delta > 0
                            && let Ok(group_u32) = u32::try_from(group)
                        {
                            pending.total_learned = pending.total_learned.saturating_add(delta);
                            self.take(Catalogue::learned(group_u32, blocks, tiered));
                            self.perform();
                            emitted = true;
                        }

                        if let (Some(limit), Some(started)) = (deadline, batch_start) {
                            let done_at = Instant::now();
                            let batch_elapsed = done_at.saturating_duration_since(started);
                            let remaining = limit.saturating_duration_since(done_at);
                            if delta > 0 {
                                mut_pacer.record(delta, batch_elapsed, remaining);
                            } else {
                                scan_pacer.record(processed.max(1), batch_elapsed, remaining);
                            }
                        }

                        if *cursor >= pending.keys.len() {
                            scan_pacer.reset();
                            mut_pacer.reset();
                            if forget {
                                let held_set =
                                    std::mem::replace(held, HashSet::with_hasher(FastBuildHasher));
                                let count = self.serving.contexts().shared_block_count(group);
                                pending.stage = ListingStage::Forget {
                                    cursor: count,
                                    held: held_set,
                                    forgotten: 0,
                                };
                            } else {
                                pending.group_cursor += 1;
                                pending.stage = ListingStage::ScanKeys {
                                    cursor: 0,
                                    held: HashSet::with_hasher(FastBuildHasher),
                                };
                            }
                        }
                    }
                    ListingStage::Forget {
                        cursor,
                        held,
                        forgotten,
                    } => {
                        let cur_len = self.serving.contexts().shared_block_count(group);
                        *cursor = (*cursor).min(cur_len);
                        let scan_cap = if deadline.is_some() {
                            scan_pacer.quantum.min(*cursor)
                        } else {
                            *cursor
                        };
                        let mut_cap = if deadline.is_some() {
                            mut_pacer.quantum
                        } else {
                            usize::MAX
                        };
                        let batch_start = deadline.map(|_| Instant::now());
                        let mut gone: Vec<(usize, bool)> = Vec::new();
                        let mut scanned = 0usize;
                        {
                            let contexts = self.serving.contexts();
                            let floor = *cursor - scan_cap;
                            for idx in (floor..*cursor).rev() {
                                scanned += 1;
                                let Some((digest, shared)) = contexts.shared_block_at(group, idx)
                                else {
                                    continue;
                                };
                                let Some(id) = shared.id else {
                                    continue;
                                };
                                if id >= pending.started_block_id
                                    || self.blocks.evicts.vanished.contains(&id)
                                {
                                    continue;
                                }
                                let key = Key(digest.0);
                                if !held.contains(&key)
                                    && !pending.committing_at_start.contains(&key)
                                    && !self.committing(&key)
                                {
                                    gone.push((id, contexts.has_tier_block(&digest)));
                                    if gone.len() >= mut_cap {
                                        break;
                                    }
                                }
                            }
                        }
                        *cursor -= scanned;
                        let gone_len = gone.len();

                        if !gone.is_empty() {
                            for (block, is_tiered) in gone {
                                if !self.blocks.evicts.vanished.insert(block) {
                                    continue;
                                }
                                *forgotten += 1;
                                if is_tiered {
                                    self.take(Input::Demote { block });
                                } else {
                                    self.take(Input::Reclaim { block });
                                }
                            }
                            self.perform();
                            emitted = true;
                        }

                        if let (Some(limit), Some(started)) = (deadline, batch_start) {
                            let done_at = Instant::now();
                            let batch_elapsed = done_at.saturating_duration_since(started);
                            let remaining = limit.saturating_duration_since(done_at);
                            if gone_len > 0 {
                                mut_pacer.record(gone_len, batch_elapsed, remaining);
                            } else {
                                scan_pacer.record(scanned.max(1), batch_elapsed, remaining);
                            }
                        }

                        if *cursor == 0 {
                            scan_pacer.reset();
                            mut_pacer.reset();
                            if *forgotten > 0 {
                                tracing::info!(
                                    group,
                                    forgotten = *forgotten,
                                    "blocks the machine knows are no longer in the pool: \
                                     the machine forgets them"
                                );
                            }
                            pending.group_cursor += 1;
                            pending.stage = ListingStage::ScanKeys {
                                cursor: 0,
                                held: HashSet::with_hasher(FastBuildHasher),
                            };
                        }
                    }
                }
            }

            if yielded {
                self.tier.pending_listings.push_front(pending);
                break;
            }

            // Completed all groups for this listing.
            match pending.kind {
                PendingListingKind::Catalogue {
                    forget,
                    asked,
                    seed,
                } => {
                    if pending.total_learned > 0
                        && !self.arenas.overwritten.is_empty()
                        && !self.requests.is_empty()
                    {
                        self.blocks.shared_snapshot_anchors_dirty = true;
                    }
                    tracing::info!(
                        scheduler = self.policy.index,
                        listed = pending.keys.len(),
                        learned = pending.total_learned,
                        forget,
                        ms = asked.elapsed().as_secs_f64() * 1e3,
                        "the scheduler learned the buffer pool's catalogue"
                    );
                    if let Some(seed_id) = seed {
                        self.on_prefix_seed_listed(seed_id);
                    }
                }
                PendingListingKind::Shrunk => {
                    self.finish_forget_shrunk(&pending.all_held);
                    emitted = true;
                }
                PendingListingKind::Arrival { lists, relist } => {
                    if relist {
                        self.tier.relist = false;
                    }
                    if pending.total_learned > 0
                        && !self.arenas.overwritten.is_empty()
                        && !self.requests.is_empty()
                    {
                        self.blocks.shared_snapshot_anchors_dirty = true;
                    }
                    for list in lists {
                        let request = list.request();
                        self.take(list.listed(Vec::new(), Vec::new()));
                        self.requests.mark_record_dirty(request);
                    }
                    self.perform();
                    if relist {
                        self.admit();
                        self.perform();
                    }
                    emitted = true;
                }
            }
        }
        emitted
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
