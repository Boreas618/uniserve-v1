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
        }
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
    held_keys: HashSet<Key>,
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
                self.catalogued(completion, forget, asked);
                self.switch_host_detach_catalogued();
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
        let GroupCatalogue {
            blocks,
            tiered,
            held_keys,
        } = match completion {
            Completion::Listing { keys } => self.catalogue_of(&keys, group),
            _ => GroupCatalogue::default(),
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
                scheduler = self.policy.index,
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
            let GroupCatalogue {
                blocks,
                tiered,
                held_keys,
            } = self.catalogue_of(&keys, group);
            if forget {
                self.forget_unlisted(index, &held_keys);
            }
            self.clear_evict_retries(&held_keys);
            learned += blocks.len() + tiered.len();
            self.take(Catalogue::learned(group, blocks, tiered));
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

    /// The blocks of the pool's listing `keys` usable in group `group`: the shared blocks its
    /// device holds, `(identity, digest, context, form)` each, with the keys of every block it
    /// holds there; and the blocks the host tier holds that it can load, `(digest, context,
    /// form)` each. A block the host tier holds and the group can load, of a class with a host
    /// tier, is learned as the tier's whether or not the group's device holds it too: once the
    /// device copy leaves, the host copy still serves the prefix. A tail is never stored there,
    /// and a host copy is not offered for storing again.
    fn catalogue_of(
        &mut self,
        keys: &[(Key, u8, u16, u8, runtime::Groups, runtime::Groups)],
        group: u32,
    ) -> GroupCatalogue {
        let bit = 1u64.checked_shl(group).unwrap_or(0);
        let decls = self.serving.contexts().decls().to_vec();
        let mut blocks = Vec::new();
        let mut tiered = Vec::new();
        let mut held_keys = HashSet::new();
        for &(key, class, tokens, _, held, hosts) in keys {
            let loadable = hosts & bit != 0
                && (self.tier.hosted.contains(&class) || self.tier.switch_hosted.contains(&class))
                && usize::from(tokens) >= self.arenas.block_size;
            if let (true, Some(context)) = (
                loadable,
                self.arenas.contexts.iter().position(|of| *of == class),
            ) {
                let form = if self.arenas.overwritten.contains(&class) {
                    KeyForm::Snapshot
                } else if decls.get(context).is_some_and(|decl| decl.by_content) {
                    KeyForm::Content
                } else {
                    KeyForm::Prefix
                };
                tiered.push((hlse_core::key::Key(key.0), context, form));
                self.tier.offered.insert(key);
            }
            if held & bit == 0 {
                continue;
            }
            held_keys.insert(key);
            let Some(context) = self.arenas.contexts.iter().position(|of| *of == class) else {
                continue;
            };
            let form = if self.arenas.overwritten.contains(&class) {
                KeyForm::Snapshot
            } else if usize::from(tokens) < self.arenas.block_size {
                KeyForm::Tail
            } else if decls.get(context).is_some_and(|decl| decl.by_content) {
                KeyForm::Content
            } else {
                KeyForm::Prefix
            };
            let digest = hlse_core::key::Key(key.0);
            let block_id = self.blocks.catalogue.identity(key, class);
            if usize::from(tokens) < self.arenas.block_size {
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
        let wave_cap = FORGET_WAVE_BLOCKS;
        for (idx, (block, digest)) in gone.into_iter().enumerate() {
            let is_tiered = tier.contains(&digest);
            self.blocks.evicts.vanished.insert(block);
            if idx < wave_cap {
                if is_tiered {
                    self.take(Input::Demote { block });
                } else {
                    self.take(Input::Reclaim { block });
                }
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
