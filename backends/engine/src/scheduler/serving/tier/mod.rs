//! Host-tier prefix caching: catalogue listing, loading, storing, demotion, and switch-host detach.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::time::Instant;

use crossbeam_channel::Sender;
use hlse_core::contexts::KeyForm;
use hlse_core::serving::{Catalogue, Input, Load, Store};
use storage::Key;
use storage::runtime::{self, Completion, GroupId, OwnerId};

use crate::scheduler::Scheduler;
use crate::scheduler::block_tracker::FORGET_WAVE_BLOCKS;
use crate::scheduler::catalogue::FastBuildHasher;
use crate::scheduler::serving::Loading;
use crate::scheduler::types::DemotedUnheld;

mod load;
mod store;
mod switch_host;
#[cfg(test)]
mod tests;

pub(in crate::scheduler) use switch_host::SwitchHostDetach;

/// Maximum unheld blocks issued per scheduler tick by `Message::DemoteUnheld` (`P0-5`) so large
/// switch-time host offloads stream smoothly between live decode batches instead of freezing one
/// scheduler tick.
const DEMOTE_UNHELD_WAVE_BLOCKS: usize = 64;

/// Maximum buffer-pool listing records ingested per scheduler tick for live-serving catalogue
/// refreshes (`Message::Relist` and `Listing::Shrunk`) so a 100K+ block listing never freezes one
/// `scheduler:step` iteration.
pub(in crate::scheduler) const CATALOGUE_WAVE_KEYS: usize = 4096;

/// Maximum `Contexts::shared_blocks(group)` entries scanned per scheduler tick when discovering
/// unlisted blocks (`forget_unlisted`) so 250K+ block catalogues stay strictly sub-millisecond.
pub(in crate::scheduler) const FORGET_SCAN_WAVE_BLOCKS: usize = 4096;

/// Backward-cursor scan over `Contexts::shared_blocks(group)` streaming unlisted-block discovery
/// across bounded [`FORGET_SCAN_WAVE_BLOCKS`] waves without missing entries under `DenseMap`
/// swap-remove mutations.
pub(in crate::scheduler) struct ForgetScan {
    /// Next exclusive upper index in `contexts.shared_blocks(group)` yet to be inspected.
    cursor: usize,
    /// Newly queued unlisted blocks discovered across waves for the current group.
    forgotten: usize,
}

/// One wire record from `Completion::Listing`.
type ListingKey = (Key, u8, u16, u8, runtime::Groups, runtime::Groups);

/// One newly learned device-resident block entry `(block_id, digest, context, form)`.
type LearnedBlock = (usize, hlse_core::key::Key, usize, KeyForm);

/// One newly learned host-tier block entry `(digest, context, form)`.
type LearnedTier = (hlse_core::key::Key, usize, KeyForm);

/// Delta entries produced by one bounded catalogue-ingestion slice.
type LearnedDelta = (Vec<LearnedBlock>, Vec<LearnedTier>);

/// Live-serving catalogue or shrunk-relist reconciliation streamed across bounded
/// [`CATALOGUE_WAVE_KEYS`] waves.
pub(in crate::scheduler) enum PendingCatalogue {
    Catalogue {
        keys: Vec<ListingKey>,
        cursor: usize,
        group: usize,
        forget: bool,
        asked: Instant,
        learned: usize,
        need_held: bool,
        held_keys: HashSet<Key, FastBuildHasher>,
        forget_scan: Option<ForgetScan>,
    },
    Shrunk {
        keys: Vec<ListingKey>,
        cursor: usize,
        group: usize,
        all_held: HashSet<Key, FastBuildHasher>,
        group_held: HashSet<Key, FastBuildHasher>,
        forget_scan: Option<ForgetScan>,
    },
}

/// A `List` the scheduler submitted; the pool answers them in the order submitted.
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

/// In-flight `DemoteUnheld` offload tracking: streams queued reclaims and host-tier demotions in
/// bounded [`DEMOTE_UNHELD_WAVE_BLOCKS`] waves and replies with [`DemotedUnheld`] once all queued
/// actions and issued host stores finish.
pub(in crate::scheduler) struct DemoteUnheld {
    pub(super) reply: Sender<DemotedUnheld>,
    pub(super) reclaims: VecDeque<usize>,
    pub(super) demotes: VecDeque<(usize, Key)>,
    pub(super) pending: HashSet<Key>,
    /// Classes whose host-tier store failed (e.g. `Completion::Shortage` on a full host region),
    /// fast-circuiting remaining queued tail blocks of those classes directly to `Input::Reclaim`
    /// instead of firing hundreds of doomed `Request::Store` waves.
    pub(super) host_full_classes: HashSet<u8>,
    pub(super) blocks: u32,
    pub(super) bytes: u64,
    pub(super) by_class: Vec<u32>,
}

/// Owns host-tier attachment, catalogue listing queues, host-tier store wave pacing, host-tier
/// loads, and switch-time host offload/detach state machines.
pub(in crate::scheduler) struct TierState {
    /// Context classes the session permanently gives a host tier.
    pub(in crate::scheduler) hosted: Vec<u8>,
    /// Context classes temporarily attached to a switch-time host region when `host_tier = false`.
    pub(in crate::scheduler) switch_hosted: Vec<u8>,
    /// Active `Message::DetachHost` reload state machine reloading host-only blocks back to GPU.
    pub(in crate::scheduler) detaching_host: Option<SwitchHostDetach>,
    /// Calibrated host-link transfer rate (`bytes/s`) for load-phase lower-bound logging.
    pub(in crate::scheduler) host_link_bytes_per_second: Option<u64>,
    /// Keys the write policy offered to the host tier, each once.
    pub(in crate::scheduler) offered: HashSet<Key>,
    /// Keys admitted into `Contexts.shared` after an immediate `Completion::Loaded` with no copy.
    pub(in crate::scheduler) unfilled_loaded: HashSet<Key>,
    /// Machine `Store`s not yet answered by the pool, by the digest key they copy.
    pub(in crate::scheduler) storing: HashMap<Key, Store>,
    /// Queued host-tier store keys waiting to be submitted in `copy_budget`-paced waves.
    pub(in crate::scheduler) pending_stores: BTreeMap<(GroupId, u8), VecDeque<Key>>,
    /// Total device bytes of host-tier `Request::Store` waves currently in flight per group.
    pub(in crate::scheduler) store_bytes_in_flight: HashMap<GroupId, u64>,
    /// `(group, block_bytes)` accounted in `store_bytes_in_flight` for each submitted store key.
    pub(in crate::scheduler) store_key_bytes: HashMap<Key, (GroupId, u64)>,
    /// Keys of each host-tier store's copy the workers carry out, by `Store` request number.
    pub(in crate::scheduler) store_copies: HashMap<u64, Vec<Key>>,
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
    /// Owner and position each host-tier load's copy fills, by `Load` request number.
    pub(in crate::scheduler) load_copies: HashMap<u64, (OwnerId, u8, u32)>,
    /// Active `Message::Demote` reply and pending store keys.
    pub(in crate::scheduler) demoting: Option<(Sender<u32>, HashSet<Key>, u32)>,
    /// Active `Message::DemoteUnheld` streaming offload state.
    pub(in crate::scheduler) demoting_unheld: Option<DemoteUnheld>,
    /// Queued large live-serving catalogue / shrunk-relist reconciliations processed in bounded
    /// [`CATALOGUE_WAVE_KEYS`] waves per scheduler step.
    pub(in crate::scheduler) pending_catalogue: VecDeque<PendingCatalogue>,
}

impl TierState {
    pub(in crate::scheduler) fn new(hosted: Vec<u8>) -> Self {
        Self {
            hosted,
            switch_hosted: Vec::new(),
            detaching_host: None,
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
            demoting: None,
            demoting_unheld: None,
            pending_catalogue: VecDeque::new(),
        }
    }

    /// Whether a wave-streamed catalogue or shrunk-relist reconciliation still has pending keys.
    pub(in crate::scheduler) fn has_pending_catalogue(&self) -> bool {
        !self.pending_catalogue.is_empty()
    }

    /// Whether `class` has either a permanent or switch-time host tier attached.
    pub(in crate::scheduler) fn has_host_class(&self, class: u8) -> bool {
        self.hosted.contains(&class) || self.switch_hosted.contains(&class)
    }

    /// Attaches switch-time host offload/load for `classes` and records an optional calibrated
    /// host-link transfer rate (`bytes/s`).
    pub(in crate::scheduler) fn attach_switch_host(&mut self, classes: Vec<u8>, bps: Option<u64>) {
        for class in classes {
            if !self.hosted.contains(&class) && !self.switch_hosted.contains(&class) {
                self.switch_hosted.push(class);
            }
        }
        if bps.is_some() {
            self.host_link_bytes_per_second = bps;
        }
    }

    /// Total host-tier store keys currently queued across all `(group, class)` buckets.
    pub(in crate::scheduler) fn queued_store_count(&self) -> usize {
        self.pending_stores.values().map(VecDeque::len).sum()
    }

    /// Whether an active `DemoteUnheld` has queued work ready to run without exceeding the
    /// bounded `pending_stores` backpressure window.
    pub(in crate::scheduler) fn demote_unheld_ready(&self) -> bool {
        let Some(demote) = self.demoting_unheld.as_ref() else {
            return false;
        };
        !demote.reclaims.is_empty()
            || (!demote.demotes.is_empty() && self.queued_store_count() < DEMOTE_UNHELD_WAVE_BLOCKS)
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
        let list = match self.tier.listing.pop_front() {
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
                if !self.catalogued(completion, forget, asked, seed) {
                    self.switch_host_detach_catalogued();
                }
                if seed {
                    self.flush_serving_pending();
                    self.on_prefix_seed_listed();
                }
                // The first catalogue answered, refused or not, admits the waiting requests.
                return !std::mem::replace(&mut self.tier.catalogue_known, true);
            }
            None => return false,
        };
        let relist = std::mem::take(&mut self.tier.relist);
        let listing = matches!(completion, Completion::Listing { .. });
        let group = list.group();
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
            self.forget_unlisted(group as usize, &held_keys);
        }
        if need_held {
            self.clear_evict_retries(&held_keys);
        }
        self.take(list.listed(blocks, tiered));
        self.perform();
        relist
    }

    /// Whether any eviction-retry queue is non-empty and therefore needs `held_keys` filtering.
    fn has_evict_retries(&self) -> bool {
        !self.blocks.evicts.pending_evicts.is_empty()
            || !self.blocks.evicts.kept.is_empty()
            || !self.blocks.evicts.aside.is_empty()
            || !self.blocks.evicts.asked_idle.is_empty()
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

    /// The catalogue's listing ([`Listing::Catalogue`]), asked at `asked`: every group's machine
    /// learns the blocks the pool holds there and those its host tier can load into it, and
    /// with `forget` first forgets the blocks it knows that the pool no longer holds there. A
    /// refusal teaches nothing.
    ///
    /// Large live-serving listings (`> CATALOGUE_WAVE_KEYS` once `catalogue_known` is true and
    /// not awaiting synchronous prefix-seed completion) stream across bounded waves via
    /// [`Self::advance_pending_catalogue`]. Returns `true` when deferred to wave streaming so
    /// [`Self::switch_host_detach_catalogued`] fires only once the final wave completes.
    fn catalogued(
        &mut self,
        completion: Completion,
        forget: bool,
        asked: Instant,
        seed: bool,
    ) -> bool {
        let Completion::Listing { keys } = completion else {
            tracing::warn!(
                scheduler = self.policy.index,
                ?completion,
                "the buffer pool did not list its catalogue: the scheduler's groups know only \
                 the blocks they publish"
            );
            return false;
        };

        let need_held = forget || self.has_evict_retries();
        let shared_total = if forget {
            self.shared_blocks_total()
        } else {
            0
        };
        if self.tier.catalogue_known
            && !seed
            && (keys.len() > CATALOGUE_WAVE_KEYS || shared_total > FORGET_SCAN_WAVE_BLOCKS)
            && !self.groups.is_empty()
        {
            let cap = if need_held { keys.len() } else { 0 };
            self.tier
                .pending_catalogue
                .push_back(PendingCatalogue::Catalogue {
                    keys,
                    cursor: 0,
                    group: 0,
                    forget,
                    asked,
                    learned: 0,
                    need_held,
                    held_keys: HashSet::with_capacity_and_hasher(cap, FastBuildHasher),
                    forget_scan: None,
                });
            self.advance_pending_catalogue();
            return true;
        }

        let mut learned = 0;
        for index in 0..self.groups.len() {
            let Ok(group) = u32::try_from(index) else {
                break;
            };
            let GroupCatalogue {
                blocks,
                tiered,
                held_keys,
            } = self.catalogue_of(&keys, group, need_held);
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
        false
    }

    /// Processes a single slice of `keys` for `group`, appending held device keys to `held_keys`
    /// when `need_held` is true and returning only blocks/tiered entries not already known in
    /// `Contexts` + `Blocks` (delta ingestion).
    fn catalogue_slice_into(
        &mut self,
        keys: &[ListingKey],
        group: u32,
        need_held: bool,
        tables: &CatalogueTables,
        held_keys: &mut HashSet<Key, FastBuildHasher>,
    ) -> LearnedDelta {
        let bit = 1u64.checked_shl(group).unwrap_or(0);
        let group_idx = group as usize;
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
            // and `Blocks` so live `Message::Relist` over 100K+ resident blocks does not enqueue
            // hundreds of no-op `Catalogue::learned` maintenance waves.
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
        (blocks, tiered)
    }

    /// The blocks of the pool's listing `keys` usable in group `group`: the shared blocks its
    /// device holds, `(identity, digest, context, form)` each, with the keys of every block it
    /// holds there (when `need_held` is true); and the blocks the host tier holds that it can
    /// load, `(digest, context, form)` each.
    fn catalogue_of(&mut self, keys: &[ListingKey], group: u32, need_held: bool) -> GroupCatalogue {
        let tables = self.catalogue_tables();
        let cap = if need_held { keys.len() } else { 0 };
        let mut held_keys = HashSet::with_capacity_and_hasher(cap, FastBuildHasher);
        let (blocks, tiered) =
            self.catalogue_slice_into(keys, group, need_held, &tables, &mut held_keys);
        GroupCatalogue {
            blocks,
            tiered,
            held_keys,
        }
    }

    /// Advances queued wave-streamed catalogue / shrunk-relist reconciliation by at most
    /// [`CATALOGUE_WAVE_KEYS`] listing records or [`FORGET_SCAN_WAVE_BLOCKS`] shared-block
    /// entries.
    pub(in crate::scheduler) fn advance_pending_catalogue(&mut self) {
        let Some(mut item) = self.tier.pending_catalogue.pop_front() else {
            return;
        };
        match &mut item {
            PendingCatalogue::Catalogue {
                keys,
                cursor,
                group,
                forget,
                asked,
                learned,
                need_held,
                held_keys,
                forget_scan,
            } => {
                let group_done = if let Some(scan) = forget_scan.as_mut() {
                    let done = self.advance_forget_scan(*group, held_keys, scan);
                    if done {
                        *forget_scan = None;
                    }
                    done
                } else {
                    let end = (*cursor + CATALOGUE_WAVE_KEYS).min(keys.len());
                    let ingested = end - *cursor;
                    if ingested > 0 {
                        let tables = self.catalogue_tables();
                        let slice = &keys[*cursor..end];
                        if let Ok(group_u32) = u32::try_from(*group) {
                            let (blocks, tiered) = self.catalogue_slice_into(
                                slice, group_u32, *need_held, &tables, held_keys,
                            );
                            let delta = blocks.len() + tiered.len();
                            *learned += delta;
                            if delta > 0 {
                                self.take(Catalogue::learned(group_u32, blocks, tiered));
                                self.perform();
                            }
                        }
                        *cursor = end;
                    }
                    if *cursor >= keys.len() {
                        if *forget {
                            let total = self.serving.contexts().shared_blocks(*group).len();
                            if total > 0 {
                                let mut scan = ForgetScan {
                                    cursor: total,
                                    forgotten: 0,
                                };
                                if ingested > 0 {
                                    *forget_scan = Some(scan);
                                    false
                                } else {
                                    let done =
                                        self.advance_forget_scan(*group, held_keys, &mut scan);
                                    if !done {
                                        *forget_scan = Some(scan);
                                    }
                                    done
                                }
                            } else {
                                true
                            }
                        } else {
                            true
                        }
                    } else {
                        false
                    }
                };
                if group_done {
                    if *need_held {
                        self.clear_evict_retries(held_keys);
                    }
                    held_keys.clear();
                    *cursor = 0;
                    *group += 1;
                    if *group >= self.groups.len() {
                        self.perform();
                        if *learned > 0
                            && !self.arenas.overwritten.is_empty()
                            && !self.requests.is_empty()
                        {
                            self.blocks.shared_snapshot_anchors_dirty = true;
                        }
                        tracing::info!(
                            scheduler = self.policy.index,
                            listed = keys.len(),
                            learned = *learned,
                            forget = *forget,
                            ms = asked.elapsed().as_secs_f64() * 1e3,
                            "the scheduler learned the buffer pool's catalogue"
                        );
                        self.switch_host_detach_catalogued();
                        return;
                    }
                }
            }
            PendingCatalogue::Shrunk {
                keys,
                cursor,
                group,
                all_held,
                group_held,
                forget_scan,
            } => {
                let group_done = if let Some(scan) = forget_scan.as_mut() {
                    let done = self.advance_forget_scan(*group, group_held, scan);
                    if done {
                        *forget_scan = None;
                    }
                    done
                } else {
                    let end = (*cursor + CATALOGUE_WAVE_KEYS).min(keys.len());
                    let ingested = end - *cursor;
                    if ingested > 0 {
                        let bit = u32::try_from(*group)
                            .ok()
                            .and_then(|g| 1u64.checked_shl(g))
                            .unwrap_or(0);
                        for &(key, .., held, _) in &keys[*cursor..end] {
                            if held & bit != 0 {
                                group_held.insert(key);
                                all_held.insert(key);
                            }
                        }
                        *cursor = end;
                    }
                    if *cursor >= keys.len() {
                        let total = self.serving.contexts().shared_blocks(*group).len();
                        if total > 0 {
                            let mut scan = ForgetScan {
                                cursor: total,
                                forgotten: 0,
                            };
                            if ingested > 0 {
                                *forget_scan = Some(scan);
                                false
                            } else {
                                let done = self.advance_forget_scan(*group, group_held, &mut scan);
                                if !done {
                                    *forget_scan = Some(scan);
                                }
                                done
                            }
                        } else {
                            true
                        }
                    } else {
                        false
                    }
                };
                if group_done {
                    group_held.clear();
                    *cursor = 0;
                    *group += 1;
                    if *group >= self.groups.len() {
                        self.finish_forget_shrunk(all_held);
                        return;
                    }
                }
            }
        }
        self.tier.pending_catalogue.push_front(item);
    }

    /// Synchronously drains all queued wave-streamed catalogue reconciliations before a
    /// control-plane barrier (`Message::Flush`, `InspectTail` with unheld keys, `DemoteUnheld`).
    pub(in crate::scheduler) fn flush_pending_catalogue_all(&mut self) {
        while !self.tier.pending_catalogue.is_empty() {
            self.advance_pending_catalogue();
        }
    }

    /// Asks the pool for its catalogue ([`Listing::Catalogue`]); with `forget`, its answer also
    /// has each group forget the blocks the pool no longer holds there.
    pub(in crate::scheduler) fn list_catalogue(&mut self, forget: bool) {
        self.pair.submit(runtime::Request::List);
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
    /// nothing. Large listings or large shared-block catalogues stream across
    /// [`CATALOGUE_WAVE_KEYS`] / [`FORGET_SCAN_WAVE_BLOCKS`] waves.
    fn forget_shrunk(&mut self, completion: Completion) {
        let Completion::Listing { keys } = completion else {
            return;
        };
        let shared_total = self.shared_blocks_total();
        if (keys.len() > CATALOGUE_WAVE_KEYS || shared_total > FORGET_SCAN_WAVE_BLOCKS)
            && !self.groups.is_empty()
        {
            let cap = keys.len();
            self.tier
                .pending_catalogue
                .push_back(PendingCatalogue::Shrunk {
                    keys,
                    cursor: 0,
                    group: 0,
                    all_held: HashSet::with_capacity_and_hasher(cap, FastBuildHasher),
                    group_held: HashSet::with_capacity_and_hasher(cap, FastBuildHasher),
                    forget_scan: None,
                });
            self.advance_pending_catalogue();
            return;
        }
        let mut all_held: HashSet<Key, FastBuildHasher> =
            HashSet::with_capacity_and_hasher(keys.len(), FastBuildHasher);
        for group in 0..self.groups.len() {
            let bit = u32::try_from(group)
                .ok()
                .and_then(|group| 1u64.checked_shl(group))
                .unwrap_or(0);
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
        // Any key no longer held on any device group (for example, already evicted by a bound's
        // `Request::Resize`) cannot be evicted again; drop stale retries so `self.aside` /
        // `self.kept` never spin forever logging `kept` blocks.
        if self.has_evict_retries() {
            let stale: HashSet<Key, FastBuildHasher> = self
                .blocks
                .evicts
                .pending_evicts
                .iter()
                .chain(self.blocks.evicts.kept.iter())
                .chain(self.blocks.evicts.aside.iter())
                .chain(self.blocks.evicts.asked_idle.iter())
                .copied()
                .filter(|key| !all_held.contains(key) && !self.committing(key))
                .collect();
            if !stale.is_empty() {
                self.blocks
                    .evicts
                    .pending_evicts
                    .retain(|key| !stale.contains(key));
                self.blocks.evicts.kept.retain(|key| !stale.contains(key));
                self.blocks.evicts.aside.retain(|key| !stale.contains(key));
                self.blocks
                    .evicts
                    .asked_idle
                    .retain(|key| !stale.contains(key));
            }
        }
        self.perform();
        self.retry_drain_shrink(false);
        self.respond_to_drain();
    }

    /// Whether the scheduler tracks any published or pending/kept/aside cached block keys that a
    /// server-side shrink (`evict_past`) could have evicted without emitting `Completion::Evicted`.
    pub(in crate::scheduler) fn has_cached_evictables(&self) -> bool {
        self.blocks.catalogue.has_published()
            || !self.blocks.evicts.pending_evicts.is_empty()
            || !self.blocks.evicts.kept.is_empty()
            || !self.blocks.evicts.aside.is_empty()
            || !self.blocks.evicts.asked_idle.is_empty()
    }

    /// Asks the pool for its catalogue once a bound's shrink took the cached blocks past the
    /// arena's new end that only the cache held: the machine still knows them, and the answer
    /// has it forget them ([`Listing::Shrunk`]), so no reclaim asks the pool to evict a key it
    /// no longer holds.
    pub(in crate::scheduler) fn relist_shrunk(&mut self) {
        self.pair.submit(runtime::Request::List);
        self.tier.listing.push_back(Listing::Shrunk);
    }

    /// Total shared blocks tracked across all worker groups in `Contexts` (O(groups)).
    fn shared_blocks_total(&self) -> usize {
        let contexts = self.serving.contexts();
        (0..self.groups.len())
            .map(|group| contexts.shared_blocks(group).len())
            .sum()
    }

    /// Advances a backward-cursor unlisted-block scan over `Contexts::shared_blocks(group)` by at
    /// most [`FORGET_SCAN_WAVE_BLOCKS`] entries.
    ///
    /// Scanning backward from `len` toward `0` is exact under `DenseMap::remove`'s `swap_remove`
    /// semantics: removals in `[0..cursor)` pull only already-scanned entries from `>= cursor`
    /// (deduplicated via `vanished`), while new insertions append at `>= cursor` and are already
    /// held by the pool.
    fn advance_forget_scan(
        &mut self,
        group: usize,
        held: &HashSet<Key, FastBuildHasher>,
        scan: &mut ForgetScan,
    ) -> bool {
        let contexts = self.serving.contexts();
        let total = contexts.shared_blocks(group).len();
        scan.cursor = scan.cursor.min(total);
        let start = scan.cursor.saturating_sub(FORGET_SCAN_WAVE_BLOCKS);
        let count = scan.cursor - start;
        let mut found: Vec<(usize, bool)> = Vec::new();
        for (digest, shared) in contexts.shared_blocks(group).skip(start).take(count) {
            let Some(id) = shared.id else {
                continue;
            };
            if self.blocks.evicts.vanished.contains(&id) {
                continue;
            }
            let key = Key(digest.0);
            if !held.contains(&key) && !self.committing(&key) {
                found.push((id, contexts.has_tier_block(&digest)));
            }
        }
        scan.cursor = start;
        for (block, is_tiered) in found {
            if self.blocks.evicts.vanished.insert(block) {
                scan.forgotten += 1;
                self.blocks
                    .evicts
                    .pending_forgets
                    .push_back((block, is_tiered));
            }
        }
        if scan.cursor == 0 {
            if scan.forgotten > 0 {
                tracing::info!(
                    group,
                    forgotten = scan.forgotten,
                    "blocks the machine knows are no longer in the pool: the machine forgets them"
                );
            }
            true
        } else {
            false
        }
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
        let wave_cap = FORGET_WAVE_BLOCKS;
        let mut inline_taken = 0usize;
        for (block, is_tiered) in gone {
            if !self.blocks.evicts.vanished.insert(block) {
                continue;
            }
            if inline_taken < wave_cap {
                if is_tiered {
                    self.take(Input::Demote { block });
                } else {
                    self.take(Input::Reclaim { block });
                }
                inline_taken += 1;
            } else {
                self.blocks
                    .evicts
                    .pending_forgets
                    .push_back((block, is_tiered));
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
