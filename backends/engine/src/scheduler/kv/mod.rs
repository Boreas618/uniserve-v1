//! The scheduler's KV decisions: what one scheduler
//! knows of the buffer pool's cache and of its regions, and what each of its requests asks of
//! them. [`Kv`] owns that state and those rules; the scheduler owns the requests' lives, the
//! queue pair, the executor and the policy, and states to [`Kv`] only what a decision reads:
//!
//! - **In.** The request a decision is for (its tokens, progress, group assignments and tables,
//!   `Request`), the worker groups it may run on (`WorkerGroup`: the cache groups their workers
//!   state and the regions the session gives each class there), the scheduler's resolved
//!   configuration and the step's [`Budget`], every completion the buffer pool wrote, with the
//!   request of the owner it acts for ([`Kv::learn`]), every request the scheduler submits
//!   ([`Kv::submitted`]), and the capacity words of the regions ([`Kv::set_words`]).
//! - **Out.** The hit a request's prefix finds and the requests to the buffer pool that hold it
//!   (`Pin`, `Load`, `Clone`, `Prefetch`, `Allocate`, `Release`, `Commit`, `Store`, `Victims`,
//!   `List`), which the scheduler submits; the units each region has available to allocations;
//!   the pages a handoff's KV program decides over ([`evoserve::kv::Handoff`]).
//!
//! Nothing here touches the queue pair, waits, or reads another scheduler's state: every
//! decision is a function of the state below and of what the call states, so a [`Kv`] is built
//! and tested without a scheduler ([`Kv::new`]).
//!
//! - `cache.rs`: the [`Cached`] row of every cached block the scheduler knows of, the eviction
//!   order of each region, the write policy's refusals, and what each completion states of them.
//! - `tables.rs`: a request's tables, from its keys and the hit its admission rounds find to
//!   the blocks its calls need, commit and give up.
//! - `handoff.rs`: the pages of a handoff's import as the decode side's tiers hold them.
//! - this file: the session's classes and regions, and each region's units.

mod cache;
mod commits;
mod handoff;
mod tables;
#[cfg(test)]
mod tests;

use std::collections::{BTreeSet, HashMap, HashSet};

use proto::config::SchedulerConfig;
use proto::request::RequestId;
use storage::Key;
use storage::runtime::{self, Completion, Medium};

use super::{Budget, ENCODER_IDENTITIES, Error, WorkerGroup, agreed, differ};
use crate::batch::Numerics;
use proto::config::KvEventsConfig;

/// One block-lifecycle record emitted by the scheduler for out-of-band `kv-events` probes.
///
/// The scheduler thread stays free of ZMQ sockets, async runtimes, and background threads:
/// wire framing (SGLang MessagePack/ZMTP 3.0) lives in the `kv-events` package.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum KvEventRecord {
    Stored {
        key: Key,
        parent: Option<Key>,
        tokens: Vec<u32>,
        block_size: usize,
        isolation: Option<u64>,
    },
    Removed {
        key: Key,
    },
    Cleared,
}

#[derive(Clone, Debug)]
struct PendingKvBlock {
    parent: Option<Key>,
    tokens: Vec<u32>,
    block_size: usize,
    isolation: Option<u64>,
}

/// Pure in-memory KV block event recorder held by [`Kv`].
struct KvEventLog {
    ordinal: u32,
    endpoint: Option<String>,
    pending: HashMap<Key, PendingKvBlock>,
    published: HashSet<Key>,
    step_records: Vec<KvEventRecord>,
    batches: std::collections::VecDeque<Vec<KvEventRecord>>,
}

impl KvEventLog {
    const MAX_BATCHES: usize = 1024;

    fn new(ordinal: u32) -> Self {
        Self {
            ordinal,
            endpoint: None,
            pending: HashMap::new(),
            published: HashSet::new(),
            step_records: Vec::new(),
            batches: std::collections::VecDeque::new(),
        }
    }

    fn publishing(&self) -> bool {
        self.endpoint.is_some()
    }

    fn configure(&mut self, settings: &KvEventsConfig) {
        let next = settings
            .endpoint
            .as_deref()
            .and_then(|endpoint| KvEventsConfig::offset(endpoint, self.ordinal));
        if self.endpoint == next {
            return;
        }
        self.endpoint = next;
        self.pending.clear();
        self.published.clear();
        self.step_records.clear();
        if self.endpoint.is_some() {
            self.step_records.push(KvEventRecord::Cleared);
        }
    }

    fn offer(
        &mut self,
        key: Key,
        previous: Option<&Key>,
        at: usize,
        block: usize,
        token_ids: &[u32],
        isolation: Option<u64>,
    ) {
        if !self.publishing() {
            return;
        }
        let start = at.saturating_mul(block);
        let Some(tokens) = token_ids.get(start..start.saturating_add(block)) else {
            return;
        };
        self.pending.insert(
            key,
            PendingKvBlock {
                parent: previous.copied(),
                tokens: tokens.to_vec(),
                block_size: block,
                isolation,
            },
        );
    }

    fn changed(&mut self, key: &Key, tiers: u8) {
        if !self.publishing() {
            return;
        }
        let on_device = tiers & DEVICE != 0;
        if on_device {
            if !self.published.contains(key)
                && let Some(block) = self.pending.remove(key)
            {
                self.published.insert(*key);
                self.step_records.push(KvEventRecord::Stored {
                    key: *key,
                    parent: block.parent,
                    tokens: block.tokens,
                    block_size: block.block_size,
                    isolation: block.isolation,
                });
            }
        } else if self.published.remove(key) {
            self.step_records.push(KvEventRecord::Removed { key: *key });
        }
    }

    fn settled(&mut self, key: &Key) {
        self.pending.remove(key);
    }

    fn flush(&mut self) {
        if self.step_records.is_empty() {
            return;
        }
        let batch = std::mem::take(&mut self.step_records);
        if self.batches.len() >= Self::MAX_BATCHES {
            self.batches.pop_front();
        }
        self.batches.push_back(batch);
    }

    #[cfg(test)]
    fn drain_batches(&mut self) -> Vec<Vec<KvEventRecord>> {
        self.batches.drain(..).collect()
    }
}

pub(crate) use cache::{Cached, covered, stamped_groups};

/// The tier bits of [`Cached::tiers`], as a `Listing` states them.
pub(crate) const DEVICE: u8 = 1;
pub(crate) const HOST: u8 = 2;
pub(crate) const REMOTE: u8 = 4;
pub(super) use commits::settled;
pub(super) use tables::{
    ahead, count_asked, fit_chunk, holds_blocks_for, kept_for, kept_from, kv_owner, next_call,
    restored, state_shape,
};

/// What the scheduler states of itself to a KV decision that prepares a request's calls, borrowed
/// for the call: the worker groups the request may run on, the scheduler's resolved
/// configuration (its drafts per verification and its copy timeouts), the step's budget (its
/// chunk and tokens, and whether it caches prefixes and offloads to the host), and the policy's
/// `prefetch_min_tokens`, the least deepening a prefetch the policy did not name pays for.
#[derive(Clone, Copy)]
pub(crate) struct Step<'a> {
    pub groups: &'a [WorkerGroup],
    pub config: &'a SchedulerConfig,
    pub budget: &'a Budget,
    pub prefetch_min_tokens: u32,
}

/// The scheduler's KV decisions and their state.
///
/// A region is named in completions and requests by its number at the buffer pool, and indexed
/// here, in every per-region field, by its place in the session's regions (`Open::regions`),
/// which is how the layout of a group and a class names it too.
///
/// Invariants: a block is in its region's `unpinned` set exactly when it is in `cache`, on that
/// region's tier, with no pin of the scheduler's requests; `unpinned_units` is the units of each
/// `unpinned` set; `planned` holds the eviction order last returned by `Schedule::preempt`;
/// `installed` names a prefix of `planned` as the scheduler last installed it.
pub(crate) struct Kv {
    /// The classes of the session; a request names a class by its index here.
    classes: Vec<runtime::Class>,
    /// The class of stored trajectories, as the session states it (`Open::trajectory`).
    trajectory: u8,
    /// Per region of the session: the number completions and requests name it by, and its tier
    /// and unit size as the layout states them.
    regions: Vec<(u8, runtime::Region)>,
    /// Per region of the session: the units its numbering holds past its reserved ones, as the
    /// buffer pool numbers it (`Opened::limits`), the most a region resized to none holds.
    numbered: Vec<u32>,
    /// The regions the scheduler's queue pair has capacity words of: each one's number and its
    /// index in `regions`, in the order the session states them (`Registers::capacity`).
    used: Vec<(u8, usize)>,
    /// The bytes of the largest record of the queue pair's submission queue, which bound the
    /// keys of one `Victims` or `Evict`.
    record: usize,

    /// Per region, its units, from the response to `Open` and from `Resized`.
    capacity: Vec<u32>,
    /// Per region, the units the engine last resized it to, which bound what it holds from then
    /// on (`resize.rs`): while a shrink has stopped short of them, the scheduler installs the
    /// whole of the region's eviction order, takes none of the units past them for its own
    /// allocations, and shrinks the region again as units come free; they are the units a
    /// request's admission is judged against ([`Kv::declared`]). `None` before the engine
    /// resized the region and from a drain on.
    bounds: Vec<Option<u32>>,
    /// Per region, the units an allocation of the scheduler can take: the buffer pool's word,
    /// less the units of the requests the scheduler has not seen responded, and with the units of
    /// `order` beyond the head it installed while its view of the region agrees with the buffer
    /// pool's ([`Kv::read_capacity`]).
    available: Vec<u32>,
    /// Per region, whether its view is stale: a request the scheduler asked within the region's
    /// `available` was responded to with `Full`, so `order` holds blocks the buffer pool cannot evict for
    /// this queue pair (blocks another queue pair evicted or pins, which no response to this one
    /// names). From then on, for the rest of the session, `available` is the buffer pool's word
    /// alone and the whole order is installed, as far as a record holds it, so the word counts
    /// every block of `order` the buffer pool can evict for it and none it cannot (SD §4.5 "A
    /// stale view"). No response shows such a block gone: an `Allocated` the free units served
    /// says nothing of them.
    stale: Vec<bool>,
    /// Per region, the `Full` responds read in the step: what the step's trace states of the
    /// stale view ([`Kv::observed`]).
    fulls: Vec<u32>,
    /// Per region, the units of retired blocks the buffer pool reclaims once the batches that may
    /// read them have ended.
    retiring: Vec<u32>,
    /// Per region, its three capacity words as the scheduler last read them: `available`,
    /// `retiring` and `evictable` (every shared block without a pin there, in any eviction order
    /// or none). Zero for a region the queue pair has no words of.
    words: Vec<[u32; 3]>,

    /// Every cached block the scheduler knows of, by [`Cached::id`].
    cache: HashMap<u64, Cached>,
    /// Per region, the cached blocks no request of this scheduler holds (eviction policy belongs
    /// solely to `Schedule::preempt`).
    unpinned: Vec<BTreeSet<u64>>,
    /// Per region, the units of the blocks in `unpinned`.
    unpinned_units: Vec<u32>,
    /// Per region, the block ids ordered by the last `Schedule::preempt` batch.
    planned: Vec<Vec<u64>>,
    /// Per region, membership index of `planned` for O(1) dirty detection and deduplication.
    planned_set: Vec<HashSet<u64>>,
    /// Per region, cached sum of units of blocks in `planned` (valid when `!planned_dirty[region]`).
    planned_units: Vec<u32>,
    /// Per region, whether an id present in `planned` left `unpinned` and requires pruning.
    planned_dirty: Vec<bool>,
    /// Per region, monotonic version bumped whenever `planned` changes.
    planned_version: Vec<u64>,
    /// Per region, whether new unpinned candidates arrived since `planned` was populated.
    needs_replan: Vec<bool>,
    /// Per region, the numbers of the keys of the last `Victims` the scheduler submitted there:
    /// the head of `planned` it installed.
    installed: Vec<Vec<u64>>,
    /// Per region, membership index of `installed` for O(1) head-cache invalidation.
    installed_set: Vec<HashSet<u64>>,
    /// Per region, the `(planned_version, reserve, fits)` tuple from which `installed` was built.
    installed_meta: Vec<(u64, u32, usize)>,
    /// Per region, the numbers of the keys of the last `Victims` the buffer pool responded there:
    /// the head the buffer pool holds while a later `Victims` is without a response.
    responded: Vec<Vec<u64>>,
    /// Per region, membership index of `responded` for O(1) head-cache invalidation.
    responded_set: Vec<HashSet<u64>>,
    /// Per region, whether cached `beyond_head` / `left_head` sums need recomputation.
    head_dirty: Vec<bool>,
    /// Per region, cached units of blocks in `installed` that remain in `unpinned`.
    cached_head_unpinned_units: Vec<u32>,
    /// Per region, cached `left_head` units for `installed ∪ responded`.
    cached_left_head: Vec<u32>,
    /// The blocks a request gave up before the buffer pool responded to their `Commit`, by
    /// [`Cached::id`] of the key: the last use each enters the eviction order with once its
    /// `Committed` is read, as `unpin` ranked it among its request's blocks then. An entry leaves
    /// when its `Commit` is responded to.
    given_up: HashMap<u64, u64>,
    /// The `Commit`s the scheduler submitted whose responses it has not read, by [`Cached::id`] of
    /// their keys, with how many of them name each.
    committing: HashMap<u64, u32>,
    /// Per region, the `Store`s to the host into it that stored a block (responded to with `Stored` after
    /// their copy ran): a block whose own `Store` stored nothing waits for this count, among
    /// others, to move before it is offered to the host again (`Cached::refused`).
    stores: Vec<u64>,
    /// The blocks, by [`Cached::id`], whose last `Store` to the host stored nothing: each step's
    /// `offload` offers each again once something that could change that response has happened. A
    /// block leaves when it is offered again, has a host copy, or has no device copy.
    unstored: HashSet<u64>,
    /// True when at least one entry in `unstored` is held back by pins or an in-flight host store
    /// rather than `store_refused`, requiring a scan on the next step.
    unstored_has_unblocked: bool,
    /// Per region, minimum `stores` count recorded among currently refused entries in `unstored`.
    unstored_min_stores: Vec<u64>,
    /// Per region, minimum `Full` `available` word recorded among currently refused entries in `unstored`.
    unstored_min_avail: Vec<u32>,
    /// LRU-ordered refused blocks ready to be retried in bounded `OFFERS_PER_STEP` chunks so a
    /// full warm host tier never triggers a single-step 100k-key retry storm.
    retry_queue: std::collections::VecDeque<u64>,
    /// Per region, the `(stores, word)` at which the last refused host store occurred while
    /// `retry_queue` was draining; pauses further retry pops for that region until space opens.
    retry_blocked_at: Vec<Option<(u64, Option<u32>)>>,
    /// The device pages that became ones no request holds and no host copy backs, in the order
    /// they did, each once: what the next steps offer to the host KV cache, at most
    /// `cache::OFFERS_PER_STEP` a step ([`Kv::unhosted`]). A page a `Listing` states waits for
    /// none: offering every page of a warm cache would cost the first steps what the cache holds.
    offers: std::collections::VecDeque<u64>,
    /// The pages `offers` holds.
    offering: HashSet<u64>,
    /// Whether a `Listing` is being applied, whose pages are not offered.
    listing: bool,
    /// The `List`s submitted, and those responded to, which the buffer pool responds to in the order it
    /// takes them: a resumed request waits for one asked after it arrived.
    lists_asked: u64,
    lists_responded: u64,
    /// Total evictable units across fixed-size regions when a `List` was last refused for
    /// exceeding the completion ring (`Cause::Request`). Suppresses tight-loop retries until
    /// total evictable units drop below this level or a `Listing` succeeds.
    list_refused_evictable: Option<u64>,

    /// Per cache group, in class order, the page seed of the weights and the layout of its
    /// blocks (`Capacity::seeds`), whose key chains are rooted at it bound to [`Kv::numerics`];
    /// a request's `CachePolicy::state_seeds` override the bound seed. Empty until stated, which
    /// binds the zero key, the seed of an empty identity.
    seeds: Vec<Key>,
    /// The identity of the weights that compute the scheduler's encoder outputs, which keys them
    /// (`encoder_output`): what its encoding groups state (`Capacity::encoder_identity`), empty
    /// when none does.
    encoder_identity: String,
    /// The numerics the batches the scheduler forms compute with, which every key it roots a
    /// chain at or names an encoder output by is bound to ([`Numerics::key`]): a block the
    /// kernels of another generation wrote is another block ([`Kv::renumber`]).
    numerics: Numerics,
    /// The requests keyed under other numerics than [`Kv::numerics`], each with the token up to
    /// which the numerics its keys are bound to computed it: its chains extend no further and
    /// nothing at or past that token is committed under them, so no block other numerics wrote is
    /// published under keys of these ([`Kv::renumber`]). `None` for a request whose admission was
    /// in flight when the numerics changed, whose hit states that token once it is admitted
    /// ([`Kv::admitted`]).
    stopped: HashMap<RequestId, Option<u32>>,

    /// The KV events recorded of the cached blocks the scheduler commits (`kv_events_config`).
    events: KvEventLog,
}

impl Kv {
    /// The KV decisions of the scheduler whose session the engine opened with `layout`, which
    /// `opened` responded, over its `groups` and its queue pair's capacity words at `registers`,
    /// whose records hold at most `record` bytes; `rank` is the scheduler's data-parallel rank,
    /// which its KV events state until numbered, and `numerics` what the first generation's
    /// kernels compute with. It knows no cached block yet.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidRequest`] when two groups state different page seeds, encoder identities
    /// or latent seeds: one key chain serves every group, so a request's blocks, encoder outputs
    /// and trajectory are found under one key whichever of its groups computed them. A group that
    /// states none (no KV cache, no encoder, no denoiser) agrees with every other.
    pub(crate) fn new(
        layout: &runtime::Open,
        opened: &runtime::Opened,
        registers: &runtime::Registers,
        record: usize,
        groups: &[WorkerGroup],
        (rank, numerics): (u32, Numerics),
    ) -> Result<Self, Error> {
        let stated = || groups.iter().map(|group| &group.capacity);
        let seeds = agreed(stated().map(|capacity| &capacity.seeds))
            .ok_or_else(|| differ("page seeds for their cache groups"))?;
        let encoder_identity = agreed(stated().map(|capacity| &capacity.encoder_identity))
            .ok_or_else(|| differ(ENCODER_IDENTITIES))?;

        let regions: Vec<(u8, runtime::Region)> = opened
            .regions
            .iter()
            .zip(&layout.regions)
            .map(|(&(number, _), region)| (number, region.clone()))
            .collect();
        let capacity: Vec<u32> = opened.regions.iter().map(|&(_, units)| units).collect();
        // A pool that states no limit numbers the region as the layout does.
        let numbered = regions
            .iter()
            .enumerate()
            .map(|(at, (_, region))| {
                let limit = opened.limits.get(at).copied().unwrap_or(region.limit);
                limit.saturating_sub(region.reserved)
            })
            .collect();
        let count = regions.len();
        let used = registers
            .capacity
            .iter()
            .filter_map(|&(number, _)| {
                let index = regions.iter().position(|(stated, _)| *stated == number)?;
                Some((number, index))
            })
            .collect();

        Ok(Self {
            classes: layout.classes.clone(),
            trajectory: layout.trajectory,
            regions,
            numbered,
            used,
            record,
            available: capacity.clone(),
            stale: vec![false; count],
            fulls: vec![0; count],
            capacity,
            bounds: vec![None; count],
            retiring: vec![0; count],
            words: vec![[0; 3]; count],
            cache: HashMap::new(),
            unpinned: vec![BTreeSet::new(); count],
            unpinned_units: vec![0; count],
            planned: vec![Vec::new(); count],
            planned_set: vec![HashSet::new(); count],
            planned_units: vec![0; count],
            planned_dirty: vec![false; count],
            planned_version: vec![0; count],
            needs_replan: vec![false; count],
            installed: vec![Vec::new(); count],
            installed_set: vec![HashSet::new(); count],
            installed_meta: vec![(u64::MAX, 0, 0); count],
            responded: vec![Vec::new(); count],
            responded_set: vec![HashSet::new(); count],
            head_dirty: vec![false; count],
            cached_head_unpinned_units: vec![0; count],
            cached_left_head: vec![0; count],
            given_up: HashMap::new(),
            committing: HashMap::new(),
            stores: vec![0; count],
            unstored: HashSet::new(),
            unstored_has_unblocked: false,
            unstored_min_stores: vec![u64::MAX; count],
            unstored_min_avail: vec![u32::MAX; count],
            retry_queue: std::collections::VecDeque::new(),
            retry_blocked_at: vec![None; count],
            offers: std::collections::VecDeque::new(),
            offering: HashSet::new(),
            listing: false,
            lists_asked: 0,
            lists_responded: 0,
            list_refused_evictable: None,
            seeds,
            encoder_identity,
            numerics,
            stopped: HashMap::new(),
            events: KvEventLog::new(rank),
        })
    }

    /// Records a request the scheduler submits to the buffer pool, before it is written: a
    /// `Commit` is without a response until its response is learned, and a `List` is asked.
    pub(crate) fn submitted(&mut self, request: &runtime::Request) {
        match request {
            runtime::Request::List => self.lists_asked += 1,
            runtime::Request::Commit { key, .. } => {
                *self.committing.entry(Cached::id(key)).or_default() += 1;
            }
            _ => {}
        }
    }

    /// The `List`s asked so far: a request that arrives now waits, where it waits for one, for
    /// a `List` asked after this many ([`Kv::awaits_listing`]).
    pub(crate) fn lists_asked(&self) -> u64 {
        self.lists_asked
    }

    /// Numbers the scheduler's KV event stream before recording starts.
    pub(crate) fn set_ordinal(&mut self, ordinal: u32) {
        self.events = KvEventLog::new(ordinal);
    }

    /// Applies updated KV event settings.
    pub(crate) fn configure_events(&mut self, settings: &KvEventsConfig) {
        self.events.configure(settings);
    }

    /// Closes the step's accumulated KV event batch for out-of-band `kv-events` probes.
    pub(crate) fn flush_events(&mut self) {
        self.events.flush();
    }

    /// Drains flushed KV event batches recorded by this scheduler.
    #[cfg(test)]
    pub(crate) fn drain_kv_event_batches(&mut self) -> Vec<Vec<KvEventRecord>> {
        self.events.drain_batches()
    }
}

/// The session's classes and regions (`Open::classes`, `Open::regions`).
impl Kv {
    /// Number of classes in the session.
    pub(crate) fn class_count(&self) -> usize {
        self.classes.len()
    }

    /// Class indices with a fixed block unit count (KV cache groups and state groups).
    pub(crate) fn fixed_unit_classes(&self) -> Vec<u8> {
        self.classes
            .iter()
            .zip(0u8..)
            .filter(|(class, _)| class.units > 0)
            .map(|(_, class)| class)
            .collect()
    }

    /// The class of stored trajectories.
    pub(crate) fn trajectory(&self) -> u8 {
        self.trajectory
    }

    /// Number of regions in the session.
    pub(crate) fn region_count(&self) -> usize {
        self.regions.len()
    }

    /// Host-tier region indices in the session.
    pub(crate) fn host_regions(&self) -> Vec<usize> {
        self.regions
            .iter()
            .enumerate()
            .filter(|(_, (_, region))| region.tier == Medium::Host)
            .map(|(index, _)| index)
            .collect()
    }

    /// Protocol number of region `index`.
    pub(crate) fn region_number(&self, index: u8) -> Option<u8> {
        self.regions
            .get(usize::from(index))
            .map(|&(number, _)| number)
    }

    /// Memory name of region `index`, when its units live in a specific process memory.
    pub(crate) fn region_memory(&self, index: u8) -> Option<&str> {
        let (_, stated) = self.regions.get(usize::from(index))?;
        (!stated.memory.is_empty()).then_some(stated.memory.as_str())
    }

    /// Unit size in bytes of region `index` (clamped to at least 1).
    pub(crate) fn region_unit_bytes(&self, index: u8) -> u64 {
        self.regions
            .get(usize::from(index))
            .map_or(1, |(_, stated)| stated.unit_bytes.max(1))
    }

    /// The regions the queue pair has capacity words of: each one's number and index.
    pub(crate) fn used(&self) -> &[(u8, usize)] {
        &self.used
    }

    /// The index of the region the buffer pool numbers `number`.
    pub(crate) fn region_index(&self, number: u8) -> Option<usize> {
        self.regions
            .iter()
            .position(|(stated, _)| *stated == number)
    }

    /// Whether region `region` (an index) lies on `tier`.
    pub(crate) fn on_tier(&self, region: usize, tier: Medium) -> bool {
        self.regions
            .get(region)
            .is_some_and(|(_, stated)| stated.tier == tier)
    }

    /// The units of one block of `class`: the class's block size, or `units` for a sized class.
    pub(crate) fn block_units(&self, class: u8, units: u32) -> Option<u32> {
        let stated = self.classes.get(usize::from(class))?.units;
        Some(if stated > 0 { stated } else { units })
    }

    /// The units a block of `class` takes in `region` (by index): a host copy's configured
    /// size, else the class's block size; 0 for a sized class, whose blocks state their own.
    pub(crate) fn class_units(&self, class: u8, region: usize) -> u32 {
        let Some(stated) = self.classes.get(usize::from(class)) else {
            return 0;
        };
        match stated.host {
            Some((host, units)) if usize::from(host) == region && units > 0 => units,
            _ => stated.units,
        }
    }

    /// The host region (by index) of `class`, and the units one host copy of its blocks takes
    /// there: the size the class states for its host copies, else its block size, or `units`
    /// for a sized class. `None` for a class with no host region.
    pub(crate) fn host_block(&self, class: u8, units: u32) -> Option<(usize, u32)> {
        let (region, _) = self.classes.get(usize::from(class))?.host?;
        let region = usize::from(region);
        let each = match self.class_units(class, region) {
            0 => units,
            each => each,
        };
        Some((region, each))
    }

    /// The regions, as indices, the blocks of `class` of an owner on `group` are taken from.
    pub(crate) fn class_regions(group: &WorkerGroup, class: u8) -> Vec<usize> {
        let regions = group.regions(class);
        regions.iter().map(|&region| usize::from(region)).collect()
    }

    /// The runs one block of `class` has for an owner on `group`, and its units.
    pub(crate) fn block_shape(
        &self,
        group: &WorkerGroup,
        class: u8,
        units: u32,
    ) -> Option<(usize, usize)> {
        let runs = Self::class_regions(group, class).len().max(1);
        let units = usize::try_from(self.block_units(class, units)?).ok()?;
        Some((runs, units.max(1)))
    }

    /// The units of the session's region `region` (an index into its regions) that hold `bytes`
    /// on one rank, a part of each unit (`Region::part_bytes`): at least one, since a block has a
    /// size.
    pub(crate) fn units_in(&self, region: u8, bytes: u64) -> Option<u32> {
        let (_, stated) = self.regions.get(usize::from(region))?;
        let units = bytes.div_ceil(stated.part_bytes.max(1)).max(1);
        u32::try_from(units).ok()
    }

    /// The fields of the largest `Copy` responding to a `Store` to the host of `keys` from `group`
    /// (BP §11): per key, the runs of its device block in the group, one host run, and an
    /// evicted key per unit of its host copy, through `copy` (the record's fields of a copy of
    /// that many keys, source runs, destination runs and evicted keys). `None` when a key's
    /// class or host copy size is not known.
    pub(crate) fn store_bytes(
        &self,
        group: &WorkerGroup,
        keys: &[Key],
        copy: &impl Fn(usize, usize, usize, usize) -> usize,
    ) -> Option<usize> {
        let (mut from, mut evicted) = (0usize, 0usize);
        for key in keys {
            let class = self.cache.get(&Cached::id(key))?.class;
            let (_, host) = self.classes.get(usize::from(class))?.host?;
            let units = if host > 0 {
                host
            } else {
                self.block_units(class, 0).filter(|units| *units > 0)?
            };
            from = from.saturating_add(group.regions(class).len().max(1));
            evicted = evicted.saturating_add(units as usize);
        }
        Some(copy(keys.len(), from, keys.len(), evicted))
    }
}

/// Each region's units (SD §4.1, §4.5; `resize.rs`).
impl Kv {
    /// The units region `region` (an index) holds, as the session's `Open` and its last
    /// `Resized` stated them.
    pub(crate) fn capacity(&self, region: usize) -> u32 {
        self.capacity.get(region).copied().unwrap_or(0)
    }

    /// The most units of region `region` (an index) a shrink to `units` finds in its tail, the
    /// units past its first `units`: those its numbering holds there, and no more than the region
    /// holds.
    pub(crate) fn tail_units(&self, region: usize, units: u32) -> u32 {
        let numbered = self.numbered.get(region).copied().unwrap_or(u32::MAX);
        numbered.saturating_sub(units).min(self.capacity(region))
    }

    /// A `Resized` stated that region `region` (an index) holds `units`.
    pub(crate) fn resized(&mut self, region: usize, units: u32) {
        if let Some(capacity) = self.capacity.get_mut(region) {
            *capacity = units;
        }
    }

    /// The units an allocation of the scheduler can take from region `region` (an index) now.
    pub(crate) fn available(&self, region: usize) -> u32 {
        self.available.get(region).copied().unwrap_or(0)
    }

    /// `units` of region `region` (an index) are given to a request the step asks for: they are
    /// not available to the step's later requests.
    pub(crate) fn take(&mut self, region: usize, units: u32) {
        if let Some(available) = self.available.get_mut(region) {
            *available = available.saturating_sub(units);
        }
    }

    /// The units of region `region` (an index) that retire.
    pub(crate) fn retiring(&self, region: usize) -> u32 {
        self.retiring.get(region).copied().unwrap_or(0)
    }

    /// Word `at` of the capacity words of region `region` (an index) as last read: 0 its
    /// `available` units, 1 its `retiring` units, 2 its `evictable` units.
    pub(crate) fn word(&self, region: usize, at: usize) -> u32 {
        self.words
            .get(region)
            .and_then(|words| words.get(at))
            .copied()
            .unwrap_or(0)
    }

    /// The capacity words of region `region` (an index) read now: `available`, `retiring` and
    /// `evictable`.
    pub(crate) fn set_words(&mut self, region: usize, words: [u32; 3]) {
        if let Some(read) = self.words.get_mut(region) {
            *read = words;
        }
    }

    /// Sets each used region's `available` and `retiring` from the words last read
    /// ([`Kv::set_words`]): `available` is the buffer pool's word raised, while the region's view
    /// is not stale ([`Kv::judge_view`]), by the units of `order` beyond the installed head, which
    /// the buffer pool may evict once a later `Victims` names them, lowered by the units of the
    /// installed head that `order` no longer holds ([`Kv::left_head`]), and lowered by the units
    /// past the region's bound (its shrink's to take, so no allocation holds units past the bound)
    /// and by `asked`, per region the units the scheduler's requests not yet responded to take, which
    /// the buffer pool's word may not show yet.
    pub(crate) fn read_capacity(&mut self, asked: &[(usize, u32)]) {
        for at in 0..self.used.len() {
            let (_, region) = self.used[at];
            self.refresh_head_cache(region);
            let [available, retiring, _] = self.words[region];
            // A stale view counts nothing beyond the head: the units there may be blocks the
            // buffer pool cannot evict for this queue pair.
            let beyond = if self.stale[region] {
                0
            } else {
                self.beyond_head(region)
            };
            self.available[region] = available
                .saturating_add(beyond)
                .saturating_sub(self.left_head(region))
                .saturating_sub(self.excess(region));
            self.retiring[region] = retiring;
        }
        for &(region, units) in asked {
            self.take(region, units);
        }
    }

    /// Recomputes cached `installed` / `responded` head-unit summaries for `region` only when an
    /// entry in those sets changed, keeping steady-state `read_capacity` O(1).
    fn refresh_head_cache(&mut self, region: usize) {
        if !self.head_dirty.get(region).copied().unwrap_or(false) {
            return;
        }
        let (head_unpinned, left) = match (
            self.unpinned.get(region),
            self.installed.get(region),
            self.installed_set.get(region),
            self.responded.get(region),
        ) {
            (Some(unpinned), Some(installed), Some(installed_set), Some(responded)) => {
                let mut head_unpinned = 0u32;
                let mut left = 0u32;
                for id in installed {
                    match self.cache.get(id) {
                        Some(row) if unpinned.contains(id) => {
                            head_unpinned =
                                head_unpinned.saturating_add(self.class_units(row.class, region));
                        }
                        Some(row) => {
                            left = left.saturating_add(self.class_units(row.class, region).max(1));
                        }
                        None => {
                            left = left.saturating_add(1);
                        }
                    }
                }
                if responded != installed {
                    for id in responded {
                        if installed_set.contains(id) {
                            continue;
                        }
                        match self.cache.get(id) {
                            Some(_) if unpinned.contains(id) => {}
                            Some(row) => {
                                left =
                                    left.saturating_add(self.class_units(row.class, region).max(1));
                            }
                            None => {
                                left = left.saturating_add(1);
                            }
                        }
                    }
                }
                (head_unpinned, left)
            }
            _ => (0, 0),
        };
        if let Some(slot) = self.cached_head_unpinned_units.get_mut(region) {
            *slot = head_unpinned;
        }
        if let Some(slot) = self.cached_left_head.get_mut(region) {
            *slot = left;
        }
        if let Some(dirty) = self.head_dirty.get_mut(region) {
            *dirty = false;
        }
    }

    /// The units of `unpinned[region]` beyond the head installed there, which the buffer pool's
    /// `available` word does not count: it evicts them once a later `Victims` names them.
    pub(crate) fn beyond_head(&self, region: usize) -> u32 {
        if !self.head_dirty.get(region).copied().unwrap_or(true) {
            return self.unpinned_units.get(region).map_or(0, |units| {
                units.saturating_sub(
                    self.cached_head_unpinned_units
                        .get(region)
                        .copied()
                        .unwrap_or(0),
                )
            });
        }
        let (Some(unpinned), Some(installed)) =
            (self.unpinned.get(region), self.installed.get(region))
        else {
            return 0;
        };
        let kept = |id: &u64| {
            self.cache
                .get(id)
                .filter(|_| unpinned.contains(id))
        };
        let head = installed
            .iter()
            .filter_map(kept)
            .map(|row| self.class_units(row.class, region));
        self.unpinned_units.get(region).map_or(0, |units| {
            units.saturating_sub(head.fold(0, u32::saturating_add))
        })
    }

    /// What a response shows of the scheduler's view of a region (SD §4.5 "A stale view"): a
    /// `Full` to an `Allocate`, a `Load` or a `Clone`, which the scheduler asks only within the
    /// region's `available`, shows that the view counted units the buffer pool cannot give this
    /// queue pair, and the region's view is stale for the rest of the session. Every other
    /// response shows nothing of it.
    pub(crate) fn judge_view(&mut self, (request, completion): (&runtime::Request, &Completion)) {
        use runtime::Request as R;

        let asked = matches!(
            request,
            R::Allocate { .. } | R::Load { .. } | R::Clone { .. }
        );
        if let (true, Completion::Full { region }) = (asked, completion)
            && let Some(region) = self.region_index(*region)
        {
            self.stale[region] = true;
            self.fulls[region] = self.fulls[region].saturating_add(1);
        }
    }

    /// Whether the scheduler's view of region `region` (an index) is stale ([`Kv::judge_view`]).
    pub(crate) fn stale(&self, region: usize) -> bool {
        self.stale.get(region).copied().unwrap_or(false)
    }

    /// The step's view of each region it has capacity words of, as its trace states it
    /// (`schedule::STEPS`): `index:available/word/stale/fulls` per region, where `available` is
    /// what the step's allocations could take, `word` the buffer pool's `available` word as
    /// read, `stale` 1 while the view is stale and `fulls` the `Full` responds read in the step.
    /// Resets the count of `Full` responds for the next step.
    pub(crate) fn observed(&mut self) -> String {
        let regions: Vec<String> = self
            .used
            .iter()
            .map(|&(_, region)| {
                format!(
                    "{region}:{}/{}/{}/{}",
                    self.available[region],
                    self.words[region][0],
                    u8::from(self.stale[region]),
                    self.fulls[region]
                )
            })
            .collect();
        self.fulls.fill(0);
        regions.join(",")
    }

    /// The units of the head installed in region `region` (an index) that `order` no longer
    /// holds: blocks a request of this scheduler pinned since, or that left `cache` (a response
    /// named them evicted, a `Listing` did not state them). The buffer pool's word counts those
    /// it can still evict, such as a block another queue pair cached again under an evicted key,
    /// and a `Victims` written ahead of the step's requests takes them out of the head. The head
    /// the buffer pool holds is the last `Victims` it took: the one last submitted, or, while that
    /// one is without a response, the last responded; both are counted. A block that left `cache` is
    /// counted as one unit.
    pub(crate) fn left_head(&self, region: usize) -> u32 {
        if !self.head_dirty.get(region).copied().unwrap_or(true) {
            return self.cached_left_head.get(region).copied().unwrap_or(0);
        }
        let (Some(unpinned), Some(installed), Some(installed_set), Some(responded)) = (
            self.unpinned.get(region),
            self.installed.get(region),
            self.installed_set.get(region),
            self.responded.get(region),
        ) else {
            return 0;
        };
        let mut left = 0u32;
        for id in installed {
            match self.cache.get(id) {
                Some(_) if unpinned.contains(id) => {}
                Some(row) => {
                    left = left.saturating_add(self.class_units(row.class, region).max(1));
                }
                None => {
                    left = left.saturating_add(1);
                }
            }
        }
        if responded != installed {
            for id in responded {
                if installed_set.contains(id) {
                    continue;
                }
                match self.cache.get(id) {
                    Some(_) if unpinned.contains(id) => {}
                    Some(row) => {
                        left = left.saturating_add(self.class_units(row.class, region).max(1));
                    }
                    None => {
                        left = left.saturating_add(1);
                    }
                }
            }
        }
        left
    }

    /// The buffer pool responded to a `Victims` of region `number` naming `keys`: the head it holds
    /// until it takes a later one.
    pub(crate) fn victims_responded(&mut self, number: u8, keys: &[Key]) {
        if let Some(region) = self.region_index(number)
            && let Some(responded) = self.responded.get_mut(region)
        {
            *responded = keys.iter().map(Cached::id).collect();
            if let Some(set) = self.responded_set.get_mut(region) {
                set.clear();
                set.extend(responded.iter().copied());
            }
            if let Some(dirty) = self.head_dirty.get_mut(region) {
                *dirty = true;
            }
        }
    }

    /// Bounds region `region` (an index) to `units` from here on, as the engine resized it.
    pub(crate) fn bound(&mut self, region: usize, units: u32) {
        if let Some(bound) = self.bounds.get_mut(region) {
            *bound = Some(units);
        }
    }

    /// The bound of region `region` (an index), `None` while it has none.
    pub(crate) fn bound_of(&self, region: usize) -> Option<u32> {
        self.bounds.get(region).copied().flatten()
    }

    /// Ends every bound: a drain sizes the regions from here on.
    pub(crate) fn end_bounds(&mut self) {
        self.bounds.fill(None);
    }

    /// The units region `region` (an index) is declared to hold: the units the engine last
    /// resized it to, or, before any resize and from a drain on, the units its last `Resized`
    /// (or the session's `Open`) stated. A request is too large for the region only beyond these.
    ///
    /// The region's current units may lie on either side of them for a while: a shrink that
    /// stopped short holds more until the units held past the bound come free, and a grow that
    /// stopped short holds fewer until the memory it waits for is granted to the region's space,
    /// after which the engine resizes the region again. A request that fits the declared units
    /// waits through either; refusing it against the current units would refuse a request the
    /// region holds once its resize completes.
    pub(crate) fn declared(&self, region: usize) -> u32 {
        self.bound_of(region)
            .unwrap_or_else(|| self.capacity(region))
    }

    /// The units region `region` (an index) holds past its bound, as its last `Resized` stated
    /// them: what its shrink is still to take. 0 for a region with no bound.
    pub(crate) fn excess(&self, region: usize) -> u32 {
        match (self.bound_of(region), self.capacity.get(region)) {
            (Some(bound), Some(&units)) => units.saturating_sub(bound),
            _ => 0,
        }
    }

    /// The classes whose blocks `region` (by index) holds on the scheduler's side: as a device
    /// region of one of `groups`, or as the class's host region.
    pub(crate) fn classes_in<'a>(
        &'a self,
        region: usize,
        groups: &'a [WorkerGroup],
    ) -> impl Iterator<Item = u8> + 'a {
        let host = move |class: &runtime::Class| {
            class
                .host
                .is_some_and(|(host, _)| usize::from(host) == region)
        };
        let device = move |class: u8| {
            groups.iter().any(|group| {
                group
                    .regions(class)
                    .iter()
                    .any(|&r| usize::from(r) == region)
            })
        };
        (0..=u8::MAX)
            .zip(&self.classes)
            .filter(move |&(class, stated)| host(stated) || device(class))
            .map(|(class, _)| class)
    }
}

#[cfg(test)]
impl Kv {
    /// Every region's units available to allocations.
    pub(crate) fn available_mut(&mut self) -> &mut Vec<u32> {
        &mut self.available
    }

    /// Every region's retiring units.
    pub(crate) fn retiring_mut(&mut self) -> &mut Vec<u32> {
        &mut self.retiring
    }

    /// The session's classes.
    pub(crate) fn classes_mut(&mut self) -> &mut Vec<runtime::Class> {
        &mut self.classes
    }

    /// The session's regions, each with its number.
    pub(crate) fn regions_mut(&mut self) -> &mut Vec<(u8, runtime::Region)> {
        &mut self.regions
    }

    /// Every region's count of `Store`s to the host that stored a block.
    pub(crate) fn stores_mut(&mut self) -> &mut Vec<u64> {
        &mut self.stores
    }

    /// `row` as a row of `cache`, in no eviction order.
    pub(crate) fn insert(&mut self, row: Cached) {
        self.cache.insert(Cached::id(&row.key), row);
    }
}

#[cfg(test)]
pub(super) mod fixture {
    //! A [`Kv`] built alone, over the session of `scheduler::tests::bench`: group A's blocks of
    //! class `KV` lie in the region numbered 4, group B's in region 5, the product class in
    //! region 6 and the slot rows in region 7.

    use super::Kv;
    use crate::scheduler::WorkerGroup;
    use crate::scheduler::tests::session;

    /// The KV decisions of the bench's session and its groups, with records of `record` bytes.
    pub(crate) fn kv(record: usize) -> (Kv, Vec<WorkerGroup>) {
        let (layout, opened, groups) = session();
        let registers = &opened.registers[0];
        let numerics = crate::scheduler::tests::numerics();
        let kv = Kv::new(&layout, &opened, registers, record, &groups, (0, numerics)).unwrap();
        (kv, groups)
    }
}
