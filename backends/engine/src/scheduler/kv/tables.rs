//! A request's tables: the decision half of vLLM's
//! cache managers (`vllm/v1/core/single_type_kv_cache_manager.py` per cache group,
//! `kv_cache_coordinator.py` for the hybrid hit). The buffer pool allocates, pins, copies and
//! evicts; this file decides what a request asks of it, at which positions, and when, and
//! returns those requests for the scheduler to submit.
//!
//! # A request's classes
//!
//! A token request's first classes are the model's cache groups, class `c` being cache group `c`
//! with its kind and block size (`Capacity::cache_groups`), then the encoder-output class when
//! the session states one before the product classes. A video request holds one block per
//! declared result in the product classes and its slot's trajectory. Every request for a class
//! names the request's owner on the group that writes it (SD §4.2).
//!
//! A class's table is counted by its [`Blocks`]: read-only entries in `[first, shared)`, private
//! ones in `[shared, end)`, positions asked up to `asked`. A position in a cache group's table
//! is the logical index of its block. Two tables are not dense:
//!
//! - **A recurrent-state table** holds at most two checkpoints: its base at `first`, from which
//!   a continuation or a refill restores, and the one at `end - 1` that the next call writes
//!   ([`checkpoints`]). The checkpoint ending at boundary `b` lies at `b / block - 1` (`rows.rs`),
//!   and one is asked for at a time, beyond the table's end. Apart from them, from [`LIVE`] on,
//!   the request's live block, which every call reads and writes in place, and in a deployment
//!   that speculates the blocks a verification keeps the state after each of its tokens in
//!   ([`state_blocks`]): `Request::live` of them are held and `Request::live_asked` asked for.
//! - **The encoder-output table** holds encoder input `i`'s output at position `i`; a product
//!   table holds declared result `i` at position `i` of its kind's class. A video request's
//!   conditioning is its one encoder output (entry 0 of `Request::encodings`), held at its
//!   declared result's position: pinned there where cached, allocated otherwise.
//!
//! # Admission rounds
//!
//! An admission's first round ([`Kv::admission_requests`]) asks for the hit `cache` expects: per
//! cache class a `Pin` of the leading blocks on the device, a `Load` of the blocks after them on
//! the host alone, a `Clone` of a partial last block, and the `Allocate`s of the first chunk and
//! the low watermark, which wait for a later round when the round asks a `Prefetch` or a
//! `Clone`. Each response is applied by [`Kv::filled`]: the read-only prefix of a class grows only
//! where it continues, so `shared` is always the end of what the request holds read-only from
//! `first`, and an encoder output that was not found is allocated at once. When every response
//! arrived and the entries do not hold the first call ([`settled`]), one more round
//! ([`Kv::missing_requests`]) either asks again after a prefetch, or makes the hit final: it
//! gives up the read-only entries beyond the deepest boundary the responses support and allocates
//! what no entry holds. The expected hit is `num_cached_tokens` until the hit is final.
//!
//! The rules that read the request and its groups alone are free functions; those that read
//! what the scheduler knows of the cache, the session's classes or the key seeds are [`Kv`]'s.

use std::collections::HashSet;
use std::ops::Range;
use std::time::Instant;

use crate::batch::Numerics;
use crate::batch::cache::{ContextPolicy, LIVE, state_blocks};
use proto::config::{KvCacheConfig, SchedulerConfig};
use proto::request::{ImageEncoder, RequestId};
use storage::Key;
use storage::key::{Digest, encoder_output, page_key, page_root};
use storage::runtime::{self, GroupId, OwnerId};

use super::super::group::state_interval;
use super::super::types::monotonic_nanos;
use super::super::{Blocks, Budget, Request, RequestStatus, WorkerGroup};
use super::cache::{Cached, LOW_WATERMARK};
use super::{DEVICE, HOST, Kv, REMOTE, Step};

/// The checkpoints a recurrent-state table holds: its base at `first`, and the one at `end - 1`
/// when that is another.
pub(super) fn checkpoints(blocks: &Blocks) -> [Option<u32>; 2] {
    if blocks.first >= blocks.end {
        return [None, None];
    }
    let ahead = blocks.end - 1;
    [Some(blocks.first), (ahead > blocks.first).then_some(ahead)]
}

/// The blocks of a class a reader continuing from token `boundary` needs (SD §4.4 "The hit"):
/// every block before it for full attention and the draft cache, the blocks covering the window
/// before it for a sliding window, and for a recurrent state the checkpoint that ends there.
pub(super) fn needed(policy: ContextPolicy, block: u32, boundary: u32) -> Range<u32> {
    let end = boundary / block;
    if policy.is_overwrite() {
        end.saturating_sub(1)..end
    } else if let Some(window) = policy.window() {
        (boundary.saturating_sub(window) / block).min(end)..end
    } else {
        0..end
    }
}

/// Whether a hit of `request` may read host copies: never for a request that continues another
/// epoch's state under the seeds it states (SD §4.4 "The hit").
fn reads_host(request: &Request) -> bool {
    request
        .generation()
        .is_some_and(|input| input.cache.state_seeds.is_empty())
}

/// Over `range` of a class's expected tiers, the blocks on the device in the owner's group and
/// then those on the host alone, when the range is those two runs in that order: a `Pin` and a
/// `Load` after it hold it. `None` when a block is neither, or lies beyond the tiers known.
fn usable(tiers: &[u8], range: Range<u32>, host: bool) -> Option<(u32, u32)> {
    let slice = tiers.get(range.start as usize..range.end as usize)?;
    let device = slice.iter().take_while(|tier| **tier & DEVICE != 0).count();
    let loaded = slice[device..]
        .iter()
        .take_while(|tier| host && **tier & (DEVICE | HOST) == HOST)
        .count();
    (device + loaded == slice.len()).then_some((count(device), count(loaded)))
}

/// The block boundary a call over tokens `start..end` keeps the recurrent state at,
/// in blocks of `block` tokens (SD §3.4, §7.4): an ingest chunk (`ingest = true`) keeps the last
/// boundary it reaches, a decode or verification only a multiple of the state interval.
pub(crate) fn kept(ingest: bool, start: u32, end: u32, block: u32, interval: u32) -> Option<u32> {
    let boundary = end / block * block;
    let keeps = ingest || boundary.is_multiple_of(interval);
    (boundary > start && keeps).then_some(boundary)
}

/// The token a call of `request` over `start..end` keeps its recurrent state at: [`kept`]'s
/// block boundary, or, for the chunk that ends the prompt of a request that transfers its KV, the
/// prompt's end.
pub(crate) fn kept_for(
    request: &Request,
    ingest: bool,
    (start, end): (u32, u32),
    block: u32,
    interval: u32,
) -> Option<u32> {
    kept(ingest, start, end, block, interval).or_else(|| {
        let tail = ingest
            && start < end
            && end == request.num_prompt_tokens
            && transfers(request);
        tail.then_some(end)
    })
}

/// The earliest position the call the host states at `start` computes from on the device: a
/// verification behind steps in flight (`verifies = true`) starts where its slot's progress
/// stands when it is issued; every other call starts at `start`.
pub(crate) fn kept_from(request: &Request, verifies: bool, start: u32) -> u32 {
    if verifies {
        request.landed_tokens().min(start)
    } else {
        start
    }
}

/// The tokens of `request`'s lend when it holds the whole prompt and nothing after it: a prompt a
/// prefill replica computed for a transfer, which kept the state at the prompt's end
/// ([`kept_for`]). Another migration's lend (an epoch's, of a request that decoded) holds
/// checkpoints at block boundaries only.
pub(crate) fn whole_lend(request: &Request) -> Option<u32> {
    let input = request.generation()?;
    let lend = input.lend.as_ref()?;
    // `num_prompt_tokens` includes expanded image rows plus any resumed generated tokens,
    // while the prefill replica's lend covers the original multimodal prompt before generation.
    let prompt = request
        .num_prompt_tokens
        .saturating_sub(count(input.generated_token_ids.len()));
    (lend.tokens == prompt).then_some(lend.tokens)
}

/// Whether `request` transfers its KV to a decode replica once its prompt is computed
/// (`handoff.rs`).
fn transfers(request: &Request) -> bool {
    request.generation().is_some_and(|input| input.transfer)
}

/// The position in the state table of the checkpoint that holds the recurrent state after
/// token `at - 1`: the block that `at` ends, or that holds it when `at` ends none (a handoff's
/// state at its prompt's end, [`kept_for`]).
pub(crate) fn state_position(at: u32, block: u32) -> u32 {
    at.saturating_sub(1) / block.max(1)
}

/// The position of the recurrent-state checkpoint the first row on a slot restores when
/// `request` continues at token `start` (SD §3.4): the block that ends there for a cached
/// prefix; the checkpoint its import brought for a handoff's continuation at its lend's tokens;
/// `None` otherwise, where no checkpoint holds the state.
pub(crate) fn restored(request: &Request, start: u32, block: u32) -> Option<u32> {
    let lent = whole_lend(request) == Some(start);
    if start.is_multiple_of(block) {
        (start / block).checked_sub(1)
    } else {
        (lent && start > 0).then(|| state_position(start, block))
    }
}

/// The counts of a table holding read-only entries `first..shared` and private ones up to `end`,
/// with nothing more asked.
pub(super) fn run(first: u32, shared: u32, end: u32) -> Blocks {
    Blocks {
        first,
        shared,
        end,
        asked: end,
    }
}

/// Records positions `at..at + count` as asked in `blocks`. A table that holds and asks for
/// nothing starts again at the first position asked (SD §4.2).
pub(super) fn ask(blocks: &mut Blocks, at: u32, count: u32) {
    if blocks.first == blocks.asked {
        *blocks = run(at, at, at);
    }
    blocks.asked = blocks.asked.max(at.saturating_add(count));
}

/// The largest block size of the model's cache classes.
pub(super) fn step(shapes: &[(ContextPolicy, u32)]) -> u32 {
    shapes.iter().map(|&(_, block)| block).max().unwrap_or(1).max(1)
}

/// Whether block `at` of a sliding window of `window` tokens in blocks of `block` lies in the
/// window before an aligned boundary (SD §4.4), the model's cache groups being `shapes`: a
/// multiple of `boundary_interval` blocks of the largest block size, and, with the request's
/// `prompt`, the last boundary a reissue of the prompt can reuse and the last boundary of the
/// prompt.
pub(super) fn before_boundary(
    shapes: &[(ContextPolicy, u32)],
    kv: &KvCacheConfig,
    prompt: Option<u32>,
    at: u32,
    block: u32,
    window: u32,
) -> bool {
    let step = step(shapes);
    let interval = kv.boundary_interval.get();
    let aligned = interval.saturating_mul(step).max(1);
    let after = (at + 1).saturating_mul(block);
    let reissued = prompt.map(|prompt| prompt.saturating_sub(1) / step * step);
    let published = prompt.map(|prompt| prompt / step * step);
    [
        Some(after.div_ceil(aligned).saturating_mul(aligned)),
        reissued,
        published,
    ]
    .into_iter()
    .flatten()
    .any(|boundary| boundary >= after && boundary.saturating_sub(window) / block <= at)
}

/// Whether a request's blocks have keys (SD §4.3): a token request whose context holds no image,
/// whose rows have no token ids a key could cover.
pub(super) fn keyed(request: &Request) -> bool {
    request
        .generation()
        .is_some_and(|input| input.multimodal_inputs.images.is_empty())
}

pub(super) fn count(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

/// An `Allocate` of `count` blocks of `class` at `at`; `units` sizes a block of a sized class.
pub(super) fn allocate(
    owner: OwnerId,
    class: u8,
    at: u32,
    count: u32,
    units: u32,
) -> runtime::Request {
    runtime::Request::Allocate {
        owner,
        class,
        at,
        count,
        units,
    }
}

/// A `Release` of positions `at..at + count` of `class`, before its stamps.
pub(super) fn release(owner: OwnerId, class: u8, at: u32, count: u32) -> runtime::Request {
    let after = Vec::new();
    runtime::Request::Release {
        owner,
        class,
        at,
        count,
        after,
    }
}

/// A `Commit` of the block at `at` of `class` under `key`, holding `tokens` tokens.
pub(crate) fn commit(
    owner: OwnerId,
    class: u8,
    at: u32,
    key: Key,
    tokens: u16,
) -> runtime::Request {
    let after = Vec::new();
    runtime::Request::Commit {
        owner,
        class,
        at,
        key,
        tokens,
        after,
    }
}

/// Where a request's cache lies (SD §4.2).
///
/// The owner of a token request's cache classes: its owner on the group that computes its
/// prompt (ingest function), falling back to any attached group holding a cache.
pub(crate) fn kv_owner(request: &Request, groups: &[WorkerGroup]) -> Option<OwnerId> {
    request
        .ingest_function(groups)
        .and_then(|function| request.owner_on(function))
        .or_else(|| {
            request
                .attachments
                .iter()
                .find(|(group_id, ..)| {
                    group(groups, *group_id)
                        .is_some_and(|entry| !entry.capacity.cache_groups.is_empty())
                })
                .map(|&(_, owner, _, _)| owner)
        })
}

/// The group whose memory holds a token request's cache: its cache owner's; before it is
/// attached, the group placed for its ingest function, or the first of `groups` that serves an
/// ingest function with a cache.
pub(crate) fn kv_group(request: &Request, groups: &[WorkerGroup]) -> Option<GroupId> {
    let attached = kv_owner(request, groups).and_then(|owner| request.attachment(owner));
    attached
        .map(|(group, _)| group)
        .or_else(|| request.ingest_group(groups).map(WorkerGroup::id))
        .or_else(|| {
            let serving = groups.iter().find(|group| {
                group.capacity.ingest_function().is_some() && !group.capacity.cache_groups.is_empty()
            });
            serving.map(WorkerGroup::id)
        })
}

/// The group of `groups` the session numbers `id`.
pub(super) fn group(groups: &[WorkerGroup], id: GroupId) -> Option<&WorkerGroup> {
    groups.iter().find(|group| group.id() == id)
}

/// The group whose memory holds a token request's cache, as [`kv_group`] finds it.
pub(super) fn kv_worker<'a>(
    request: &Request,
    groups: &'a [WorkerGroup],
) -> Option<&'a WorkerGroup> {
    kv_group(request, groups).and_then(|id| group(groups, id))
}

/// The model's cache groups as a token request's first classes, as its cache group states
/// them: per class, its kind and block size in tokens.
pub(crate) fn shapes<'a>(
    request: &Request,
    groups: &'a [WorkerGroup],
) -> &'a [(ContextPolicy, u32)] {
    kv_worker(request, groups).map_or(&[], |group| &group.capacity.cache_groups)
}

/// The longest sequence of `request`'s cache group, in tokens: the model's length its ranks laid
/// their page tables out for (`Capacity::max_model_len`); unbounded for a request placed nowhere.
pub(super) fn longest(request: &Request, groups: &[WorkerGroup]) -> u32 {
    kv_worker(request, groups).map_or(u32::MAX, |group| group.capacity.max_model_len)
}

/// The positions of an attention class's table of `block`-token blocks that a call writing the
/// tokens before `end` needs held: the blocks it writes and the low watermark after them (SD
/// §4.4), within the blocks a sequence of `longest` tokens holds. Every rank's pooled page table
/// holds that many positions per request slot (`crate::memory::pool::tables`), so a block past
/// them is one no call can write, and a request in its last block keeps no watermark.
pub(crate) fn reach(end: u32, block: u32, longest: u32) -> u32 {
    let written = end.div_ceil(block);
    let most = longest.div_ceil(block).max(written);

    written.saturating_add(LOW_WATERMARK).min(most)
}

fn kv_config<'a>(request: &Request, groups: &'a [WorkerGroup]) -> Option<&'a KvCacheConfig> {
    kv_worker(request, groups)?.capacity.kv_cache.as_ref()
}

/// The recurrent-state class of a request's model: its index, block size and interval.
pub(crate) fn state_shape(request: &Request, groups: &[WorkerGroup]) -> Option<(usize, u32, u32)> {
    let group = kv_worker(request, groups)?;
    let shapes = &group.capacity.cache_groups;
    let class = shapes.iter().position(|(kind, _)| kind.is_overwrite())?;
    Some((class, shapes[class].1, state_interval(&group.capacity)?))
}

/// Whether the step caches prefixes for `request`'s group: its cache was laid out for them and
/// the step's values keep them on (`kv_cache_config.prefix_caching`).
fn caches_prefixes(request: &Request, groups: &[WorkerGroup], budget: &Budget) -> bool {
    budget.prefix_caching && kv_config(request, groups).is_some_and(|kv| kv.prefix_caching)
}

/// Whether an admission reads its cached prefix (SD §4.3 "Reading"): the deployment caches
/// prefixes and the request reads them, or it resumes, whose own chain it reads whatever the
/// switches say; never with context images.
fn reads(request: &Request, groups: &[WorkerGroup], budget: &Budget) -> bool {
    let Some(input) = request.generation() else {
        return false;
    };
    let caching = caches_prefixes(request, groups, budget);
    keyed(request) && (request.resumes() || (caching && input.cache.read))
}

/// Whether a request commits the blocks it fills (SD §4.3 "Writing"): the deployment caches
/// prefixes and the request writes them, it has no context image, and it does not continue
/// another epoch's state (`state_seeds`), whose blocks are neither epoch's.
pub(super) fn writes(request: &Request, groups: &[WorkerGroup], budget: &Budget) -> bool {
    let Some(input) = request.generation() else {
        return false;
    };
    let caching = caches_prefixes(request, groups, budget);
    let cache = &input.cache;
    keyed(request) && caching && cache.write && cache.state_seeds.is_empty()
}

/// How a request is keyed (SD §4.3).
impl Kv {
    /// The class of encoder outputs: the one after the cache groups, when the session states one
    /// before the trajectory class.
    pub(super) fn encoder_class(&self, request: &Request, groups: &[WorkerGroup]) -> Option<u8> {
        let class = shapes(request, groups).len();
        (class < usize::from(self.trajectory))
            .then(|| u8::try_from(class).ok())
            .flatten()
    }

    /// The key every chain of class `class` starts from (SD §4.3): the root of the request's
    /// seed for the class under its isolation key. The seed is its `state_seeds` override, the
    /// seed of the epoch whose state it continues, which that epoch bound to its own numerics;
    /// or the scheduler's page seed of the class bound to the numerics it serves
    /// ([`Numerics::key`]), so a chain names the kernels that compute its blocks.
    fn root(&self, request: &Request, class: u32) -> Key {
        let cache = request.generation().map(|input| &input.cache);
        let stated = cache.and_then(|cache| cache.state_seeds.get(class as usize));
        let seed = match stated {
            Some(seed) => Key(*seed),
            None => {
                let seed = self.seeds.get(class as usize).copied();
                self.numerics.key(&seed.unwrap_or(Key([0; 32])))
            }
        };
        page_root(&seed, cache.and_then(|cache| cache.isolation_key))
    }

    /// The tokens up to which `request`'s chains may name its blocks: those the numerics its
    /// keys are bound to computed, for a request keyed under other numerics than the serving
    /// ones ([`Kv::renumber`]); every token otherwise.
    fn keyed_tokens(&self, request: &Request) -> u32 {
        match self.stopped.get(&request.id) {
            Some(Some(computed)) => *computed,
            _ => u32::MAX,
        }
    }

    /// Per cache class, the key of every complete block of a token request's `token_ids`
    /// (SD §4.3): `Request::keys`. A block of a class whose entries read inputs ahead of their
    /// positions (`ContextPolicy::after`, a drafter's entry embedding the token after it) is
    /// keyed over those inputs too, once the request holds them. A request without keys has one
    /// empty chain per class.
    pub(crate) fn keys_of(&self, request: &Request, groups: &[WorkerGroup]) -> Vec<Vec<Key>> {
        let mut keys = vec![Vec::new(); shapes(request, groups).len()];
        self.chain(request, &mut keys, groups);
        keys
    }

    /// Extends each chain of `keys` over the complete blocks of the request's tokens it does not
    /// cover yet, up to the tokens its keys may name ([`Kv::keyed_tokens`]). A block of a class
    /// that reads `ahead` inputs ahead covers its tokens and the `ahead` after it, so its chain
    /// names it once those are known.
    fn chain(&self, request: &Request, keys: &mut [Vec<Key>], groups: &[WorkerGroup]) {
        if !keyed(request) {
            return;
        }
        let tokens = &request.token_ids;
        let keyed = self.keyed_tokens(request) as usize;
        let shapes = shapes(request, groups).iter().zip(keys.iter_mut());
        for (class, (&(policy, block), chain)) in (0u32..).zip(shapes) {
            let (block, ahead) = ((block as usize).max(1), policy.after as usize);
            let complete = (tokens.len().saturating_sub(ahead) / block).min(keyed / block);
            let mut parent = match chain.last() {
                Some(key) => *key,
                None => self.root(request, class),
            };
            for index in chain.len()..complete {
                let Some(covered) = tokens.get(index * block..(index + 1) * block + ahead) else {
                    break;
                };
                parent = page_key(&parent, class, 0, covered);
                chain.push(parent);
            }
        }
    }

    /// Extends `Request::keys` of `request` over the tokens it gained.
    pub(super) fn extend_keys(&self, request: &mut Request, groups: &[WorkerGroup]) {
        let mut keys = std::mem::take(&mut request.keys);
        keys.resize(shapes(request, groups).len(), Vec::new());
        self.chain(request, &mut keys, groups);
        request.keys = keys;
    }

    /// Keys every block from the next batch on by `numerics` (`Message::Numerics`): another
    /// generation's kernels, or a trial's ([`Numerics::trial`]). The scheduler calls it with
    /// nothing in flight, at a boundary of its batches, for every request it holds. A request
    /// keyed under the numerics that served publishes no block the new ones compute (SD §4.3):
    ///
    /// - a queued request that holds nothing drops its keys and its encoder outputs' keys, which
    ///   its admission computes again under the new numerics;
    /// - a request whose admission is in flight reads the hit its keys find, and its chains stop
    ///   at that hit once it is admitted ([`Kv::admitted`]);
    /// - any other request stops its chains at the tokens it computed ([`Kv::keyed_tokens`]),
    ///   which the numerics its keys are bound to computed, and keys its encoder outputs not held
    ///   yet, which the new numerics encode, by them.
    ///
    /// A request keyed under other numerics already keeps the tokens it was stopped at, which no
    /// later change raises. Numerics equal to the serving ones change nothing.
    pub(crate) fn renumber<'a>(
        &mut self,
        numerics: Numerics,
        requests: impl IntoIterator<Item = &'a mut Request>,
        groups: &[WorkerGroup],
    ) {
        if numerics == self.numerics {
            return;
        }
        self.numerics = numerics;

        for request in requests {
            if request.keys.is_empty() && request.encodings.is_empty() {
                continue;
            }
            match request.status {
                RequestStatus::Finished => {}
                RequestStatus::Waiting if request.queued => {
                    request.keys.clear();
                    request.encodings.clear();
                    self.stopped.remove(&request.id);
                }
                RequestStatus::WaitingForRemoteKvs if request.queued => {
                    self.stopped.entry(request.id).or_insert(None);
                }
                _ => {
                    let computed = request.num_computed_tokens;
                    let held = self.stopped.entry(request.id).or_insert(Some(computed));
                    let stopped = held.map_or(computed, |held| held.min(computed));
                    *held = Some(stopped);
                    self.stop_keys(request, stopped, groups);
                }
            }
        }
    }

    /// The admission of `request` ended in a hit of `num_cached_tokens`: a request whose
    /// admission was in flight when the numerics changed ([`Kv::renumber`]) stops its chains
    /// there, which is what its keys found, and keys its encoder outputs not held by the
    /// numerics that encode them.
    pub(crate) fn admitted(&mut self, request: &mut Request, groups: &[WorkerGroup]) {
        let Some(held) = self.stopped.get_mut(&request.id) else {
            return;
        };
        if held.is_none() {
            let hit = request.num_cached_tokens;
            *held = Some(hit);
            self.stop_keys(request, hit, groups);
        }
    }

    /// `request`'s admission returned to the waiting queue with nothing held: one whose
    /// admission was in flight when the numerics changed drops its keys, which its next
    /// admission computes again under the serving numerics.
    pub(crate) fn requeued(&mut self, request: &mut Request) {
        if self.stopped.get(&request.id) == Some(&None) {
            request.keys.clear();
            request.encodings.clear();
            self.stopped.remove(&request.id);
        }
    }

    /// Forgets request `id`, which left the scheduler.
    pub(crate) fn forget(&mut self, id: RequestId) {
        self.stopped.remove(&id);
    }

    /// Stops `request`'s chains at token `stopped` (every block of a class's chain ends at or
    /// before it) and keys the encoder outputs it holds no position of yet by the serving
    /// numerics. The blocks it holds read-only lie before the tokens it computed, so the keys
    /// of every one stay.
    fn stop_keys(&self, request: &mut Request, stopped: u32, groups: &[WorkerGroup]) {
        let shapes = shapes(request, groups).iter().zip(request.keys.iter_mut());
        for (&(_, block), chain) in shapes {
            chain.truncate((stopped / block.max(1)) as usize);
        }

        let keyed = self.encodings_of(request);
        for (entry, (key, _)) in request.encodings.iter_mut().zip(keyed) {
            if entry.1.is_none() {
                entry.0 = key;
            }
        }
    }

    /// The key of a request's partial last block of class `class` when its tokens end at `end`
    /// (SD §4.3 "A tail"): the key of `token_ids[full * block..end]` after its complete blocks,
    /// and of the inputs after `end` the class's entries read ahead (`ContextPolicy::after`).
    /// `None` past the tokens its keys may name ([`Kv::keyed_tokens`]), and where the request
    /// does not hold the inputs ahead yet.
    pub(super) fn tail_key(
        &self,
        request: &Request,
        (class, end): (usize, u32),
        groups: &[WorkerGroup],
    ) -> Option<Key> {
        if end > self.keyed_tokens(request) {
            return None;
        }
        let &(policy, block) = shapes(request, groups).get(class)?;
        let full = end / block;
        let parent = match full.checked_sub(1) {
            Some(last) => *request.keys.get(class)?.get(last as usize)?,
            None => self.root(request, u32::try_from(class).ok()?),
        };
        let tokens = request
            .token_ids
            .get((full * block) as usize..end.checked_add(policy.after)? as usize)?;
        Some(page_key(&parent, u32::try_from(class).ok()?, 0, tokens))
    }

    /// The key of each encoder output of a request, with no position held yet (SD §4.3),
    /// `encoder_output(name, identity, inputs)` bound to the numerics the scheduler serves
    /// ([`Numerics::key`]), `identity` being that of the weights that compute the scheduler's
    /// encoder outputs (`Kv::encoder_identity`). A token request's outputs are its
    /// images', in context order, each over the image's digest, the engine build that decodes
    /// the image's container into the frame its encoder reads, and, for an encoder that samples
    /// its posterior, the input's draw among the request's latent encodings under a seed of 0
    /// (`S/encodings.rs:35-72`); no group states an encoder that samples yet, so none has a draw.
    ///
    /// An output is thereby keyed by everything that decides its bytes: the client's container
    /// and cache partition (the image's digest), the base code that decodes it (the media
    /// reader, which no generation's numerics name: `proto::ENGINE_BUILD` digests the sources an
    /// engine runs, that reader among them, and the lockfile that fixes its decoders'
    /// versions), the weights, and the device code and kernels of the generation that encodes
    /// it. An output another build decoded or other kernels encoded is another block.
    /// A video request's one output is its conditioning, over the digest of what its text encoder
    /// reads (`EncoderInputs::text`: its prompt and the conditions its vision blocks present, which
    /// the daemon computes from the request's facts); a request that names no digests has none, and
    /// its conditioning is neither found nor stored (`S/encoder_outputs.rs:14-21`).
    pub(crate) fn encodings_of(&self, request: &Request) -> Vec<(Key, Option<u32>)> {
        let proto::request::Request::Generation(input) = &request.input;
        let samples = false;
        let mut draws = 0u64;
        let mut keys = Vec::new();
        for image in &input.multimodal_inputs.images {
            for encoder in &image.encoders {
                let name = encoder.encoder.output();
                let mut digest = Digest::new(b"image-encoding");
                digest.bytes(&image.digest);
                digest.text(proto::ENGINE_BUILD);
                if samples && encoder.encoder == ImageEncoder::Latent {
                    digest.number(1);
                    digest.number(0);
                    digest.number(draws);
                } else {
                    digest.number(0);
                }
                draws += u64::from(encoder.encoder == ImageEncoder::Latent);
                let inputs = digest.finish();
                let identity = &self.encoder_identity;
                let content = Key(encoder_output(name, identity, &inputs));
                keys.push((self.numerics.key(&content), None));
            }
        }
        keys
    }

    /// Charges `units`, per region of the session, with `count` blocks of `class` of `size`
    /// units each (the class's block size, or `size` for a sized class) in each of its regions on
    /// `group`.
    pub(super) fn charge_units(
        &self,
        units: &mut [u32],
        (group_id, class): (GroupId, u8),
        (count, size): (u32, u32),
        groups: &[WorkerGroup],
    ) {
        let Some(group) = group(groups, group_id) else {
            return;
        };
        let each = self.block_units(class, size).unwrap_or(0);
        for &region in group.regions(class) {
            if let Some(total) = units.get_mut(usize::from(region)) {
                *total = total.saturating_add(count.saturating_mul(each));
            }
        }
    }

    /// The units of an encoder output of `rows` rows computed by `group` in the encoder class's
    /// region there: its rows' features, rounded up to whole parts of a unit on one rank (each
    /// rank of the group holds the output whole), at least one.
    fn encoding_units(
        &self,
        (group_id, class): (GroupId, u8),
        rows: u32,
        groups: &[WorkerGroup],
    ) -> u32 {
        let Some(group) = group(groups, group_id) else {
            return 1;
        };
        let bytes = u64::from(rows) * u64::from(group.capacity.feature_bytes);
        let region = group.regions(class).first().copied();
        let unit = region
            .and_then(|region| self.regions.get(usize::from(region)))
            .map_or(1, |(_, stated)| stated.part_bytes.max(1));
        u32::try_from(bytes.div_ceil(unit).max(1)).unwrap_or(u32::MAX)
    }

    /// The units of the encoder output `request` holds at position `at` of `class`, as its owner
    /// on `group` allocates it (SD §4.4 "Classes"): a video request's conditioning its declared
    /// result's size, a chat image's output its rows of features ([`Kv::encoding_units`]).
    /// `None` for any other block, and for a conditioning whose result cannot be sized.
    pub(crate) fn encoding_size(
        &self,
        request: &Request,
        (class, at): (u8, u32),
        group: GroupId,
        groups: &[WorkerGroup],
    ) -> Option<u32> {
        let (_, rows) = self.encoding_at(request, class, at, groups)?;
        Some(self.encoding_units((group, class), rows, groups))
    }

    /// Which of a request's encoder outputs position `at` of `class` holds, as an index into
    /// `Request::encodings`, and its rows (SD §4.2, §4.3): encoder input `at`'s output in the
    /// encoder-output class, of its block's rows. `None` for any other block.
    pub(super) fn encoding_at(
        &self,
        request: &Request,
        class: u8,
        at: u32,
        groups: &[WorkerGroup],
    ) -> Option<(usize, u32)> {
        if Some(class) != self.encoder_class(request, groups) {
            return None;
        }
        let rows = request.image_spans().nth(at as usize);
        Some((at as usize, rows.map_or(0, |(_, rows, ..)| rows)))
    }
}

/// The blocks a call needs (SD §4.4 "The blocks a call needs", "The low watermark").
///
/// The tokens the request's full-attention and sliding-window classes hold blocks for, the
/// least of them: where a call of its target model may write up to (SD §2.2).
pub(crate) fn allocated(request: &Request, groups: &[WorkerGroup]) -> u32 {
    let classes = shapes(request, groups).iter().zip(&request.blocks);
    classes
        .filter(|((kind, _), _)| kind.required_rows())
        .map(|(&(_, block), blocks)| blocks.end.saturating_mul(block))
        .min()
        .unwrap_or(u32::MAX)
}

/// The proposals a verification of the request asks its model's embedded drafter for.
fn proposals(config: &SchedulerConfig) -> u32 {
    u32::try_from(config.draft_tokens).unwrap_or(u32::MAX)
}

/// Whether the blocks a call of `function` of `tokens` tokens writes are ones the request holds
/// and may write.
pub(crate) fn holds_blocks_for(
    request: &Request,
    (function, tokens): (&str, u32),
    groups: &[WorkerGroup],
    config: &SchedulerConfig,
) -> bool {
    let computed = request.num_computed_tokens;
    let longest = longest(request, groups);
    let is_ingest = groups.iter().any(|group| group.capacity.is_ingest(function));
    let is_verify = groups.iter().any(|group| group.capacity.is_verify(function));
    let is_progress = groups
        .iter()
        .any(|group| group.capacity.is_progress(function));
    let (start, end) = if is_verify {
        let end = computed.saturating_add(tokens);
        (
            computed,
            end.saturating_add(proposals(config)).min(longest),
        )
    } else if is_ingest || is_progress {
        (computed, computed.saturating_add(tokens))
    } else {
        return true;
    };
    if end > allocated(request, groups) {
        return false;
    }

    let classes = shapes(request, groups).iter().zip(&request.blocks);
    let writable = classes
        .filter(|((kind, _), _)| !kind.is_overwrite())
        .all(|(&(_, block), blocks)| start / block >= blocks.shared);
    // Every call reads and writes the live block; a verification also writes a block of the
    // state after each token it evaluates.
    let working = if is_verify { 1 + tokens } else { 1 };
    writable && holds_state(request, (function, working, is_ingest, is_verify), (start, end), groups)
}

/// The recurrent-state part of [`holds_blocks_for`].
fn holds_state(
    request: &Request,
    (function, working, is_ingest, is_verify): (&str, u32, bool, bool),
    (start, end): (u32, u32),
    groups: &[WorkerGroup],
) -> bool {
    let Some((class, block, interval)) = state_shape(request, groups) else {
        return true;
    };
    let Some(blocks) = request.blocks.get(class) else {
        return false;
    };
    let held = checkpoints(blocks);

    if request.live < working {
        return false;
    }

    let group = request.groups.get(function).copied();
    let seen = request
        .attachments
        .iter()
        .any(|&(attached, _, _, seen)| Some(attached) == group && seen);
    if !seen
        && start > 0
        && restored(request, start, block).is_none_or(|position| !held.contains(&Some(position)))
    {
        return false;
    }
    let from = kept_from(request, is_verify, start);
    kept_for(request, is_ingest, (from, end), block, interval).is_none_or(|at| {
        let position = state_position(at, block);
        held.contains(&Some(position)) && position >= blocks.shared
    })
}

/// The tokens of an ingest chunk of at most `tokens` tokens that a model with a
/// recurrent state can run with the checkpoints the request holds: the chunk ends where it keeps
/// the checkpoint the request holds writable, or short of the next block boundary when it holds
/// none ahead. `tokens` for every other call and model. The step applies it with the image rule
/// (`Request::clip_to_images`) after the budget cut a chunk.
pub(crate) fn fit_chunk(
    request: &Request,
    function: &str,
    tokens: u32,
    groups: &[WorkerGroup],
) -> u32 {
    if !groups.iter().any(|group| group.capacity.is_ingest(function)) {
        return tokens;
    }
    let start = request.num_computed_tokens;
    let Some((class, block, _)) = state_shape(request, groups) else {
        return tokens;
    };
    let end = start.saturating_add(tokens);
    if end / block * block <= start {
        return tokens;
    }

    let writable = request.blocks.get(class).and_then(|blocks| {
        let positions = checkpoints(blocks).into_iter().flatten();
        let ahead = positions.filter(|position| *position >= blocks.shared);
        let boundaries = ahead.map(|position| (position + 1) * block);
        boundaries
            .filter(|boundary| start < *boundary && *boundary <= end)
            .max()
    });
    let fitted = match writable {
        Some(boundary) => end.min(boundary + block - 1) - start,
        None => ((start / block + 1) * block - 1).saturating_sub(start),
    };

    // A prompt that transfers keeps its last block boundary and its end in two chunks: a chunk
    // that would reach the end past that boundary stops there ([`kept_for`]).
    let last = request.num_prompt_tokens / block * block;
    let tail = transfers(request)
        && start.saturating_add(fitted) >= request.num_prompt_tokens
        && last < request.num_prompt_tokens
        && start < last;
    if tail { last - start } else { fitted }
}

/// The first chunk of a prompt computed from token `from` (SD §7.1): the prompt left, at most the
/// step's chunk and token budget, at least one token.
pub(super) fn first_chunk(request: &Request, from: u32, budget: &Budget) -> u32 {
    let limit = budget.chunk.min(budget.tokens).max(1);
    request
        .num_prompt_tokens
        .saturating_sub(from)
        .min(limit)
        .max(1)
}

/// Where a running token request's next call starts and ends (SD §4.4): its next ingest chunk,
/// else a verification of its drafts and proposals in a deployment that speculates, else one
/// decoded token. `None` once the prompt is scheduled and its calls in flight may sample the
/// last token its limit allows: it may make no further call (`Request::reaches_limit`).
pub(crate) fn next_call<'a>(
    request: &'a Request,
    step: &'a Step<'a>,
) -> Option<(&'a str, u32, u32)> {
    let start = request.num_computed_tokens;
    if start < request.num_prompt_tokens {
        let function = request
            .ingest_function(step.groups)
            .or_else(|| step.groups.iter().find_map(|g| g.capacity.ingest_function()))?;
        let end = start.saturating_add(first_chunk(request, start, step.budget));
        return Some((function, start, end));
    }
    if request.reaches_limit(step.groups) {
        return None;
    }
    let function = request
        .progress_function(step.groups)
        .or_else(|| step.groups.iter().find_map(|g| g.capacity.progress_function()))?;
    if step.config.draft_tokens == 0
        || !step
            .groups
            .iter()
            .any(|group| group.capacity.is_verify(function))
    {
        return Some((function, start, start.saturating_add(1)));
    }
    let verified = 1 + request.drafts() + proposals(step.config);
    Some((function, start, start.saturating_add(verified)))
}

/// The `Allocate`s a running token request needs so that the blocks asked for cover its next
/// call and [`LOW_WATERMARK`] blocks beyond it.
pub(crate) fn ahead(request: &Request, step: &Step) -> Vec<(u8, u32, u32, u32)> {
    let mut asks = Vec::new();
    if request.status != RequestStatus::Running || request.generation().is_none() {
        return asks;
    }
    let Some((function, start, end)) = next_call(request, step) else {
        return asks;
    };
    let groups = step.groups;
    let longest = longest(request, groups);
    let drafts = step.config.draft_tokens;

    for (index, (&(kind, block), blocks)) in shapes(request, groups)
        .iter()
        .zip(&request.blocks)
        .enumerate()
    {
        let Ok(class) = u8::try_from(index) else {
            continue;
        };
        if kind.is_overwrite() {
            // The live block, and a verification's blocks, the request holds while it runs.
            let working = state_blocks(u32::try_from(drafts).unwrap_or(u32::MAX));
            if request.live_asked < working {
                let count = working - request.live_asked;
                asks.push((class, LIVE + request.live_asked, count, count));
            }
            if let Some((position, kept)) = checkpoint_ahead(request, function, (start, end), groups)
            {
                asks.push((class, position, 1, u32::from(kept)));
            }
            continue;
        }
        let end = end.min(longest);
        let written = end.div_ceil(block);
        let wanted = reach(end, block, longest);
        if blocks.asked < wanted {
            let needed = written.saturating_sub(blocks.asked);
            asks.push((class, blocks.asked, wanted - blocks.asked, needed));
        }
    }
    asks
}

/// The position of the recurrent-state checkpoint a call of `function` over `start..end` keeps and
/// that the request does not hold or ask for yet, when it may ask for it now.
fn checkpoint_ahead(
    request: &Request,
    function: &str,
    (start, end): (u32, u32),
    groups: &[WorkerGroup],
) -> Option<(u32, bool)> {
    let (class, block, interval) = state_shape(request, groups)?;
    let blocks = request.blocks.get(class)?;
    if blocks.asked > blocks.end || checkpoints(blocks)[1].is_some() {
        return None;
    }

    let ingest = groups.iter().any(|group| group.capacity.is_ingest(function));
    let boundary = if ingest {
        kept_for(request, true, (start, end), block, interval)?
    } else {
        // The kept boundaries of decodes are the multiples of both sizes.
        let (mut a, mut b) = (block, interval.max(1));
        while b != 0 {
            (a, b) = (b, a % b);
        }
        let multiple = block / a.max(1) * interval.max(1);
        let next = (start / multiple + 1) * multiple;
        (next <= end.saturating_add(LOW_WATERMARK * block)).then_some(next)?
    };
    let position = state_position(boundary, block);
    let beyond = blocks.first == blocks.end || position >= blocks.end;
    let keeps = kept_for(request, ingest, (start, end), block, interval) == Some(boundary);
    beyond.then_some((position, keeps))
}

/// Records that `request` asked for positions `at..at + count` of `class`, as every `Allocate`,
/// `Pin`, `Load` and `Clone` of a scheduler is recorded: `Blocks::asked` rises, and a table that
/// held and asked for nothing starts at `at`.
pub(crate) fn count_asked(request: &mut Request, class: u8, at: u32, count: u32) {
    // The live block and a verification's lie outside the table's counted positions.
    if at >= LIVE {
        request.live_asked = request.live_asked.max(at - LIVE + count);
        return;
    }
    if let Some(blocks) = request.blocks.get_mut(usize::from(class)) {
        ask(blocks, at, count);
    }
}

/// What the regions hold for running requests (SD §3.8, §4.4).
impl Kv {
    /// Per region (an index into the session's regions), the units the `running` requests still
    /// need to reach their next call and the low watermark (SD §4.4 "The admission reserve"),
    /// which an admission leaves available: every class but the draft cache, which takes only
    /// the units the regions have free. A video request's crossings are the caller's to add.
    pub(crate) fn admission_reserve<'a>(
        &self,
        running: impl IntoIterator<Item = &'a Request>,
        step: &Step,
    ) -> Vec<u32> {
        let mut reserve: Vec<u32> = vec![0; self.regions.len()];
        for request in running {
            let Some(group) = kv_group(request, step.groups) else {
                continue;
            };
            for (class, _, count, _) in ahead(request, step) {
                self.charge_units(&mut reserve, (group, class), (count, 0), step.groups);
            }
        }
        reserve
    }

    /// Per region (an index), the units the `running` requests may still take before they end,
    /// beyond the blocks they asked for (SD §3.8: a draining scheduler keeps stepping its running
    /// requests until they end). A token request's longest sequence is its context and every
    /// token its limit lets it generate, at most its group's longest sequence; per class but the
    /// draft cache, which takes only free units, it takes the blocks of that sequence and the low
    /// watermark: all of them for full attention, those of its window and its next chunk for a
    /// sliding window, two checkpoints for a recurrent state. A video request holds every block
    /// it takes from its admission on.
    pub(crate) fn units_to_end<'a>(
        &self,
        running: impl IntoIterator<Item = &'a Request>,
        groups: &[WorkerGroup],
        budget: &Budget,
    ) -> Vec<u32> {
        let mut units = vec![0; self.regions.len()];
        for request in running {
            let (Some(input), Some(group_id)) = (request.generation(), kv_group(request, groups))
            else {
                continue;
            };
            let longest =
                group(groups, group_id).map_or(u32::MAX, |group| group.capacity.max_model_len);
            let left = count(input.max_und_tokens).saturating_sub(request.generated());
            let end = count(request.token_ids.len())
                .saturating_add(left)
                .min(longest);
            let chunk = if request.num_computed_tokens < request.num_prompt_tokens {
                first_chunk(request, request.num_computed_tokens, budget)
            } else {
                1
            };

            for (index, (&(policy, block), blocks)) in shapes(request, groups)
                .iter()
                .zip(&request.blocks)
                .enumerate()
            {
                let Ok(class) = u8::try_from(index) else {
                    continue;
                };
                let block = block.max(1);
                let most = if policy.is_overwrite() {
                    2
                } else if let Some(window) = policy.window() {
                    end.div_ceil(block)
                        .min((window + chunk).div_ceil(block) + 1)
                } else {
                    end.div_ceil(block)
                };
                let asked = blocks.asked.saturating_sub(blocks.first);
                // The watermark of an appended class stays within the longest sequence's blocks.
                let ceiling = if policy.is_overwrite() {
                    u32::MAX
                } else {
                    longest.div_ceil(block).max(most)
                };
                let need = most
                    .saturating_add(LOW_WATERMARK)
                    .min(ceiling)
                    .saturating_sub(asked);
                self.charge_units(&mut units, (group_id, class), (need, 0), groups);
            }
        }
        units
    }

    /// Per region (an index), the units of the blocks the live token `requests`' tables hold or
    /// asked for there (SD §3.8, "the units its live requests still hold"), each block once: a
    /// read-only entry is the block of its key in the request's group, which the other requests
    /// of the group that read the key (a prefix they share) hold too; every other entry is the
    /// request's own: a private block, a block responded to with `Duplicate` (`Request::unpinned`), and
    /// an entry of an `Allocate` not responded to yet, whose units the buffer pool gives it once it
    /// is responded to. The buffer pool's shrink takes none of these units. A video request holds
    /// blocks of sized classes alone, in regions no running request takes units of
    /// ([`Kv::units_to_end`]).
    pub(crate) fn units_asked<'a>(
        &self,
        requests: impl IntoIterator<Item = &'a Request>,
        groups: &[WorkerGroup],
    ) -> Vec<u32> {
        let mut units = vec![0; self.regions.len()];
        // The read-only blocks counted, by group and the number of their key (`Cached::id`).
        let mut read: HashSet<(GroupId, u64)> = HashSet::new();
        for request in requests {
            let (Some(_), Some(group)) = (request.generation(), kv_group(request, groups)) else {
                continue;
            };
            for (index, blocks) in request.blocks.iter().enumerate() {
                let Ok(class) = u8::try_from(index) else {
                    continue;
                };
                let chain = request.keys.get(index).map_or(&[][..], Vec::as_slice);
                let shared = blocks.shared.max(blocks.first).min(blocks.asked);
                let mut held = blocks.asked.saturating_sub(shared);
                for position in blocks.first..shared {
                    let counts = match chain.get(position as usize) {
                        Some(key) if !request.unpinned.contains(key) => {
                            read.insert((group, Cached::id(key)))
                        }
                        _ => true,
                    };
                    held += u32::from(counts);
                }
                // The live block and a verification's, asked beside the table's positions.
                if shapes(request, groups)
                    .get(index)
                    .is_some_and(|(kind, _)| kind.is_overwrite())
                {
                    held = held.saturating_add(request.live_asked);
                }
                self.charge_units(&mut units, (group, class), (held, 0), groups);
            }
        }
        units
    }
}

/// The blocks an admission needs (SD §7.2 "Admission to the cache").
impl Kv {
    /// Per region, the units the admission of a request whose prefix hit holds `hit` tokens
    /// allocates (SD §7.2, `S/admission.rs:1051-1160`, `S/kv_cache/mod.rs:2101-2206`): what
    /// `fits` compares with the units available. Per cache class but the draft cache, the most
    /// of the blocks its first call and the low watermark take and the least of the blocks after
    /// the prefix and the fewest that must coexist to compute the prompt in chunks, the blocks of
    /// the hit that `cache` holds on the host alone, which its `Load` allocates on the device,
    /// and the blocks of the hit its `Pin` takes out of the eviction order, which `available`
    /// counts as evictable (`unheld`; `S/admission.rs`'s `cached_free_units`); a request with
    /// context images every block of its context. Then every encoder output and declared result
    /// but those it holds, an encoder output whose `Pin` `cache` expects to find taking only what
    /// `available` counts of it as evictable ([`Kv::charge_encoding`]; SD §3.5, §4.4). A video
    /// request's crossings are the caller's to add.
    pub(crate) fn units_needed(
        &self,
        request: &Request,
        hit: u32,
        groups: &[WorkerGroup],
        budget: &Budget,
    ) -> Vec<u32> {
        self.units(request, (Some(hit), false), groups, budget)
    }

    /// Per region, the units a request's admission holds there when no other request holds any:
    /// what `never_fits` compares with the units the region is declared to hold (SD §3.5, §7.2).
    /// Per cache class but the draft cache, the most of the fewest blocks that must coexist to
    /// compute its prompt in chunks and the blocks its first call and the low watermark take from
    /// its start, every block of a context with images; and every encoder output and declared
    /// result, pinned or allocated, since a pinned block lies in the region too. A request whose
    /// `never_fits` passes is admitted once the requests ahead of it have ended: alone, and with
    /// no hit, it takes no more than this, and its hit is one it holds alone
    /// ([`Kv::holds_alone`]). A video request's crossings are the caller's to add.
    pub(crate) fn units_alone(
        &self,
        request: &Request,
        groups: &[WorkerGroup],
        budget: &Budget,
    ) -> Vec<u32> {
        self.units(request, (None, true), groups, budget)
    }

    /// Whether the admission of a token request with a prefix hit of `hit` tokens holds no more
    /// than the units each region is declared to hold ([`Kv::declared`]) when no other request
    /// holds any (SD §4.4 "The hit"): per cache class the blocks of the hit it reads, pinned or
    /// loaded, beside what [`Kv::units_needed`] counts from the hit on, and every encoder output.
    /// From a hit the first chunk may reach further than from position 0, the low watermark
    /// beyond it, so a hit can hold more than [`Kv::units_alone`] counts. With a hit that holds
    /// no more than the declared units, `fits` holds once every other request has left the
    /// regions and a resize in progress completed, so no admission is tried with a deeper one: it
    /// would wait at the head of the queue for good.
    pub(super) fn holds_alone(
        &self,
        request: &Request,
        hit: u32,
        groups: &[WorkerGroup],
        budget: &Budget,
    ) -> bool {
        let units = self.units(request, (Some(hit), true), groups, budget);
        units
            .iter()
            .enumerate()
            .all(|(region, &units)| units <= self.declared(region))
    }

    /// [`Kv::units_needed`] with a hit. With `alone`, what the admission holds when no other
    /// request holds any: [`Kv::units_alone`] without a hit; with one, what [`Kv::holds_alone`]
    /// compares with the capacity, every block of the hit the request reads and every encoder
    /// output and declared result counted.
    fn units(
        &self,
        request: &Request,
        (hit, alone): (Option<u32>, bool),
        groups: &[WorkerGroup],
        budget: &Budget,
    ) -> Vec<u32> {
        let mut units = vec![0; self.regions.len()];
        let Some(group) = kv_group(request, groups) else {
            return units;
        };

        let prompt = request.num_prompt_tokens;
        let longest = longest(request, groups);
        let cached = hit.unwrap_or(0);
        let chunk = first_chunk(request, cached, budget);
        // The tiers `cache` expects of the prompt's blocks: a hit's blocks on the host alone are
        // loaded into blocks the `Load` allocates on the device, those on the device are pinned.
        // A request alone in the regions holds every block of its hit, whatever its tier.
        let tiers = (hit.is_some() && !alone).then(|| self.tiers(request, group, groups));
        let host = reads_host(request);
        for (index, &(policy, block)) in shapes(request, groups).iter().enumerate() {
            let Ok(class) = u8::try_from(index) else {
                continue;
            };
            let pages = prompt.div_ceil(block);
            let least = if policy.is_overwrite() {
                pages.min(2)
            } else if let Some(window) = policy.window() {
                pages.min((window + chunk).div_ceil(block) + 1)
            } else {
                pages
            };
            let reaches = |from: u32, to: u32| u32::from(to / block * block > from);
            // The blocks the admission's first round or rounds hold before the request runs:
            // its first chunk from the hit and the low watermark, the checkpoint the chunk keeps
            // for a recurrent state (`settled`).
            let first = if policy.is_overwrite() {
                reaches(cached, cached + chunk)
            } else {
                reach(cached + chunk, block, longest) - cached / block
            };
            let blocks = if !keyed(request) && request.image_spans().next().is_some() {
                if policy.is_overwrite() {
                    u32::from(prompt >= block)
                } else {
                    pages
                }
            } else if hit.is_none() {
                least
            } else if policy.is_overwrite() {
                reaches(cached, prompt).min(least)
            } else {
                pages.saturating_sub(cached / block).min(least)
            };
            let range = needed(policy, block, cached);
            let read = if alone {
                range.end.saturating_sub(range.start)
            } else {
                let (device, loaded) = tiers
                    .as_ref()
                    .and_then(|tiers| tiers.get(index))
                    .and_then(|tiers| usable(tiers, range.clone(), host))
                    .unwrap_or((0, 0));
                // The hit's blocks on the device are pinned, and those no request holds leave
                // the eviction order with the `Pin`: the units `available` counts of them are no
                // allocation's, the admission's own included.
                let pinned = request.keys.get(index).and_then(|keys| {
                    keys.get(range.start as usize..range.start.saturating_add(device) as usize)
                });
                let unheld = pinned.map_or(0, |keys| self.unheld(keys, group));
                loaded.saturating_add(unheld)
            };
            let mut blocks = blocks.max(first).saturating_add(read);
            // A recurrent state's live block and a verification's, which the admission asks
            // beside its table's positions (`first_call_asks`).
            if policy.is_overwrite() {
                blocks = blocks.saturating_add(budget.state_blocks);
            }
            self.charge_units(&mut units, (group, class), (blocks, 0), groups);
        }

        if let Some(class) = self.encoder_class(request, groups) {
            for (index, (_, rows, _, input)) in request.image_spans().enumerate() {
                let encoder = request
                    .groups
                    .iter()
                    .find_map(|(function, &group_id)| {
                        self::group(groups, group_id)
                            .is_some_and(|g| g.capacity.encoder_kind(function) == Some(input.encoder))
                            .then_some(group_id)
                    })
                    .unwrap_or(group);
                let size = self.encoding_units((encoder, class), rows, groups);
                if alone {
                    self.charge_units(&mut units, (encoder, class), (1, size), groups);
                } else {
                    let output = (index, encoder, class, size);
                    self.charge_encoding(&mut units, request, output, groups);
                }
            }
        }
        units
    }

    /// Charges `units` with what the admission of `request` takes for its encoder output `index`
    /// (into `Request::encodings`), a block of `size` units of `class` for its owner on `group`
    /// (SD §3.5 `fits`, §4.4): nothing when the request holds it. When the request reads cached
    /// outputs (a video request's conditioning always) and `cache` holds this one on the device in
    /// `group`, its `Pin` takes what `available` counts of it as evictable ([`Kv::evictable`]):
    /// nothing while another request holds it, and its size while it lies in the head of the
    /// order this queue pair installed, which the buffer pool's word counts. Otherwise its
    /// `Allocate`, or the `Load` of its host copy, takes a block of `size`.
    fn charge_encoding(
        &self,
        units: &mut [u32],
        request: &Request,
        (index, group_id, class, size): (usize, GroupId, u8, u32),
        groups: &[WorkerGroup],
    ) {
        let entry = request.encodings.get(index);
        if entry.is_some_and(|(_, held)| held.is_some()) {
            return;
        }
        let reads = request.generation().is_none_or(|input| input.cache.read);
        let pinned = entry
            .map(|&(key, _)| key)
            .filter(|&key| reads && self.on_device(key, group_id));
        let (Some(key), Some(group)) = (pinned, group(groups, group_id)) else {
            self.charge_units(units, (group_id, class), (1, size), groups);
            return;
        };
        for (region, taken) in self.evictable(&key, group, size) {
            if let Some(total) = units.get_mut(region) {
                *total = total.saturating_add(taken);
            }
        }
    }

    /// Whether `cache` holds the block of `key` on the device in `group`.
    fn on_device(&self, key: Key, group: GroupId) -> bool {
        self.expected_hit(&[key], group)[0] & DEVICE != 0
    }
}

/// An admission's rounds (SD §3.5, §4.1, §4.4 "The hit", "Pins, loads, clones and prefetches").
impl Kv {
    /// The hit `cache` expects for a token request, in tokens (SD §4.4): what `fits` is
    /// evaluated with before the admission's first round. Its keys are set.
    pub(crate) fn expected(
        &self,
        request: &Request,
        groups: &[WorkerGroup],
        budget: &Budget,
    ) -> u32 {
        kv_group(request, groups).map_or(0, |group| {
            self.lookup(request, (group, true), groups, budget).0
        })
    }

    /// Whether the admission of `request`, whose hit `cache` expects to be `expected` tokens,
    /// waits for `cache` to learn the blocks its previous life committed (SD §4.4 "The hit",
    /// §4.5): a continuation that reads the cache, of which `cache` expects less than that life
    /// computed (the position its record states, or every token but its last when the record
    /// states none), waits until a `List` asked after it arrived has been responded to; and with it,
    /// whether the caller is to ask that `List` now: none asked since it arrived is on its way,
    /// and none asked before is, whose response comes first, since one is outstanding at a time.
    pub(crate) fn awaits_listing(
        &self,
        request: &Request,
        expected: u32,
        groups: &[WorkerGroup],
        budget: &Budget,
    ) -> (bool, bool) {
        let recorded = request.recorded_position();
        let computed = match recorded {
            0 => request.num_prompt_tokens.saturating_sub(1),
            // The record states the position: at most every token but the last is found.
            recorded => recorded.min(request.num_prompt_tokens.saturating_sub(1)),
        };
        let token = request.generation().is_some();
        let continues = request.resumes() || recorded > 0;
        let short = token && continues && reads(request, groups, budget) && expected < computed;
        if !short || self.lists_responded > request.listing {
            return (false, false);
        }
        let ask = self.lists_asked == request.listing && self.lists_responded == self.lists_asked;
        (true, ask)
    }

    /// What `cache` expects of a token request's prefix on `group` (SD §4.4 "The hit"): the
    /// deepest multiple of the step, at most the reuse limit, that every cache class but the
    /// draft cache accepts and with which the admission holds no more than the regions' capacity
    /// alone ([`Kv::holds_alone`]), a rejected boundary not ending the search; with `tails`,
    /// extended to the longest end short of the next multiple at which every such class holds a
    /// partial last block on the device under its tail key, which a recurrent state never does,
    /// and with which the admission holds no more than that alone either. Per class, the table
    /// the hit fills when the responses bear `cache` out: read-only from `first` to `shared`, the
    /// hit's blocks on the device and then on the host alone (never for a request that continues
    /// another epoch's state), and to `end` the clone of its partial last block; for the draft
    /// cache, its leading blocks on the device within the hit.
    pub(super) fn lookup(
        &self,
        request: &Request,
        (group, tails): (GroupId, bool),
        groups: &[WorkerGroup],
        budget: &Budget,
    ) -> (u32, Vec<Blocks>) {
        let shapes = shapes(request, groups);
        let mut outlooks = vec![Blocks::default(); shapes.len()];
        if !reads(request, groups, budget) || shapes.is_empty() {
            return (0, outlooks);
        }
        let step = step(shapes);
        let prompt = request.num_prompt_tokens;
        let limit = prompt.saturating_sub(1) / step * step;
        let host = reads_host(request);
        let tiers = self.tiers(request, group, groups);

        let accepts = |boundary: u32| {
            let read = (0..shapes.len()).all(|class| {
                let (kind, block) = shapes[class];
                usable(&tiers[class], needed(kind, block, boundary), host).is_some()
            });
            read && self.holds_alone(request, boundary, groups, budget)
        };
        let mut hit = (1..=limit / step)
            .rev()
            .map(|boundary| boundary * step)
            .find(|&boundary| accepts(boundary))
            .unwrap_or(0);

        let top = prompt.saturating_sub(1).min(hit + step - 1);
        for end in (hit + 1..=top).rev().filter(|_| tails) {
            let held = (0..shapes.len()).all(|class| {
                let (kind, block) = shapes[class];
                let rest = end % block;
                if (kind.is_overwrite() && rest != 0)
                    || usable(&tiers[class], needed(kind, block, end), host).is_none()
                {
                    return false;
                }
                rest == 0
                    || self
                        .tail_key(request, (class, end), groups)
                        .is_some_and(|key| self.expected_hit(&[key], group)[0] & DEVICE != 0)
            });
            if held && self.holds_alone(request, end, groups, budget) {
                hit = end;
                break;
            }
        }

        for (class, &(kind, block)) in shapes.iter().enumerate() {
            let tiers = &tiers[class];
            let range = needed(kind, block, hit);
            let (device, loaded) = usable(tiers, range.clone(), host).unwrap_or((0, 0));
            let shared = range.start + device + loaded;
            let clone = !hit.is_multiple_of(step) && !hit.is_multiple_of(block);
            outlooks[class] = run(range.start, shared, shared + u32::from(clone));
        }
        (hit, outlooks)
    }

    /// Per cache class, the tiers `cache` expects for the keys of the request's prompt blocks a
    /// hit may read: those before the prompt's last token.
    pub(super) fn tiers(
        &self,
        request: &Request,
        group: GroupId,
        groups: &[WorkerGroup],
    ) -> Vec<Vec<u8>> {
        let prompt = request.num_prompt_tokens.saturating_sub(1);
        let shapes = shapes(request, groups).iter().zip(&request.keys);
        shapes
            .map(|(&(_, block), keys)| {
                let blocks = ((prompt / block) as usize).min(keys.len());
                self.expected_hit(&keys[..blocks], group)
            })
            .collect()
    }

    pub(super) fn prefetches(
        &self,
        request: &Request,
        (group, hit, outlooks): (GroupId, u32, &[Blocks]),
        forced: bool,
        step: &Step,
    ) -> Vec<runtime::Request> {
        let groups = step.groups;
        let shapes = shapes(request, groups);
        if !reads(request, groups, step.budget) || shapes.is_empty() {
            return Vec::new();
        }
        let block_step = self::step(shapes);
        let limit = request.num_prompt_tokens.saturating_sub(1) / block_step * block_step;
        let least = if forced {
            1
        } else {
            step.prefetch_min_tokens.max(1)
        };
        let tiers = self.tiers(request, group, groups);
        let present = |boundary: u32| {
            shapes.iter().zip(&tiers).all(|(&(kind, block), tiers)| {
                let range = needed(kind, block, boundary);
                tiers
                    .get(range.start as usize..range.end as usize)
                    .is_some_and(|tiers| {
                        tiers
                            .iter()
                            .all(|tier| *tier & (DEVICE | HOST | REMOTE) != 0)
                    })
            })
        };
        // A prefetch deepens the hit only to a boundary the admission holds alone, as `lookup`
        // reads it (SD §4.4 "The hit").
        let deepest = |accepts: &dyn Fn(u32) -> bool| {
            (1..=limit / block_step)
                .rev()
                .map(|boundary| boundary * block_step)
                .find(|&boundary| {
                    accepts(boundary) && self.holds_alone(request, boundary, groups, step.budget)
                })
                .unwrap_or(0)
        };
        let target = deepest(&present);
        if target < hit.saturating_add(least) {
            return Vec::new();
        }

        let wait = step.config.copy_timeout(target - hit).as_nanos();
        let now = monotonic_nanos(Instant::now());
        let deadline = now.saturating_add(u64::try_from(wait).unwrap_or(u64::MAX));
        let mut asks = Vec::new();
        for (class, (&(kind, block), outlook)) in shapes.iter().zip(outlooks).enumerate() {
            let range = needed(kind, block, target);
            let from = range.start.max(outlook.shared) as usize;
            let keys = request.keys.get(class).map_or(&[][..], Vec::as_slice);
            let keys = keys
                .get(from..(range.end as usize).min(keys.len()))
                .unwrap_or_default();
            if keys.is_empty() {
                continue;
            }
            asks.push(runtime::Request::Prefetch {
                group,
                class: u8::try_from(class).unwrap_or(u8::MAX),
                units: 0,
                keys: keys.to_vec(),
                deadline,
            });
        }
        asks
    }

    /// The first round of `request`'s admission (SD §3.5 `admit`, §4.1), once its owners are
    /// attached, its keys set and its blocks sized: the requests to ask, in the order the buffer
    /// pool takes them. A video request allocates one product block per declared result, at its
    /// position for its owner on the writing group, and restores the trajectory it resumes; the
    /// crossings its calls wait for are the caller's to set. A token request asks per cache class
    /// for the hit `cache` expects ([`Kv::lookup`]), for each encoder output a `Pin` when `cache`
    /// holds it on the device, a `Load` when on the host alone and an `Allocate` otherwise, the
    /// `Prefetch`es that pay, and, unless it prefetches or clones, the blocks of its first chunk
    /// and the low watermark. Sets the expected hit as `num_cached_tokens`.
    pub(crate) fn admission_requests(
        &self,
        request: &mut Request,
        step: &Step,
    ) -> Vec<runtime::Request> {
        let groups = step.groups;
        let mut asks = Vec::new();
        let mut blocks = vec![Blocks::default(); self.classes.len()];
        let mut hit = 0;
        // A new owner holds no block of the state group yet.
        (request.live, request.live_asked) = (0, 0);

        if let (Some(owner), Some(group)) = (kv_owner(request, groups), kv_group(request, groups)) {
            let outlooks;
            (hit, outlooks) = self.lookup(request, (group, true), groups, step.budget);
            let cloned = outlooks.iter().any(|outlook| outlook.end > outlook.shared);
            self.read_asks(
                request,
                (owner, group, hit),
                &outlooks,
                (&mut blocks, &mut asks),
                groups,
            );
            self.encoder_asks(request, &mut blocks, &mut asks, groups);
            let prefetch = self.prefetches(request, (group, hit, &outlooks), false, step);
            if prefetch.is_empty() && !cloned {
                self.first_call_asks(request, (owner, hit), (&mut blocks, &mut asks), step);
            }
            asks.extend(prefetch);
        }

        request.blocks = blocks;
        request.num_cached_tokens = hit;
        request.num_host_tokens = 0;
        asks
    }

    /// The `Pin`, `Load` and `Clone` of each class's expected table `outlooks` of a hit of `hit`
    /// tokens ([`Kv::lookup`]), from positions the request does not hold yet: from `shared` of
    /// the class's counts in `blocks`, which start there. The read-only run's leading blocks
    /// that `cache` holds on the device in `group`, the owner's, are pinned and the rest loaded
    /// from the host; a partial last block is cloned under its tail key.
    pub(super) fn read_asks(
        &self,
        request: &Request,
        (owner, group, hit): (OwnerId, GroupId, u32),
        outlooks: &[Blocks],
        (blocks, asks): (&mut [Blocks], &mut Vec<runtime::Request>),
        groups: &[WorkerGroup],
    ) {
        for (index, (outlook, table)) in outlooks.iter().zip(blocks).enumerate() {
            let (Ok(class), Some(keys)) = (u8::try_from(index), request.keys.get(index)) else {
                continue;
            };
            let first = outlook.first;
            if table.first == table.asked {
                *table = run(first, first, first);
            }
            let keys_of = |range: Range<u32>| keys.get(range.start as usize..range.end as usize);
            let read = keys_of(first..outlook.shared).unwrap_or_default();
            let device = self
                .expected_hit(read, group)
                .iter()
                .take_while(|tier| **tier & DEVICE != 0)
                .count();
            let from = table.shared.max(first);
            let pinned = first + count(device);
            if let Some(keys) = keys_of(from..pinned).filter(|keys| !keys.is_empty()) {
                asks.push(runtime::Request::Pin {
                    owner,
                    class,
                    at: from,
                    keys: keys.to_vec(),
                });
            }
            let from = from.max(pinned);
            if let Some(keys) = keys_of(from..outlook.shared).filter(|keys| !keys.is_empty()) {
                asks.push(runtime::Request::Load {
                    owner,
                    class,
                    at: from,
                    keys: keys.to_vec(),
                });
            }
            let tail = (outlook.end > outlook.shared)
                .then(|| self.tail_key(request, (index, hit), groups))
                .flatten();
            if let Some(key) = tail {
                asks.push(runtime::Request::Clone {
                    owner,
                    class,
                    at: outlook.shared,
                    key,
                });
            }
            table.asked = table.asked.max(outlook.end);
        }
    }

    /// The encoder outputs' requests of a token request's first round, at the position of each
    /// encoder input, for its owner on the group of its encode phase; `cache` is read only when
    /// the request reads cached outputs (SD §4.3).
    pub(super) fn encoder_asks(
        &self,
        request: &Request,
        blocks: &mut [Blocks],
        asks: &mut Vec<runtime::Request>,
        groups: &[WorkerGroup],
    ) {
        self.encoder_asks_from(request, 0, blocks, asks, groups);
    }

    /// The encoder outputs' requests for every encoder input starting at or after context position
    /// `from` (skipping images already covered by an imported prefix).
    pub(super) fn encoder_asks_from(
        &self,
        request: &Request,
        from: u32,
        blocks: &mut [Blocks],
        asks: &mut Vec<runtime::Request>,
        groups: &[WorkerGroup],
    ) {
        let Some(class) = self.encoder_class(request, groups) else {
            return;
        };
        let reads = request.generation().is_some_and(|input| input.cache.read);
        let inputs = request.encodings.iter().zip(request.image_spans());
        for (at, ((key, _), (start, rows, _, input))) in (0u32..).zip(inputs) {
            if start < from {
                continue;
            }
            let Some((owner, group)) = request.groups.iter().find_map(|(function, &group_id)| {
                group(groups, group_id)
                    .is_some_and(|g| g.capacity.encoder_kind(function) == Some(input.encoder))
                    .then(|| request.owner_on(function).map(|owner| (owner, group_id)))
                    .flatten()
            }) else {
                continue;
            };
            let units = self.encoding_units((group, class), rows, groups);
            let read = reads.then_some(group);
            asks.push(self.encoder_ask(owner, (class, at), *key, read, units));
            if let Some(table) = blocks.get_mut(usize::from(class)) {
                ask(table, at, 1);
            }
        }
    }

    /// The request that gives `owner` the encoder output of `key` at position `at` of `class`
    /// (SD §4.3, §4.4): with `read`, the owner's group whose copies `cache` is read for, a `Pin`
    /// when it holds the output on the device there and a `Load` when on the host alone;
    /// otherwise an `Allocate` of one block of `units`, which the output's encode fills.
    pub(super) fn encoder_ask(
        &self,
        owner: OwnerId,
        (class, at): (u8, u32),
        key: Key,
        read: Option<GroupId>,
        units: u32,
    ) -> runtime::Request {
        let tiers = read.map_or(0, |group| self.expected_hit(&[key], group)[0]);
        let keys = vec![key];
        if tiers & DEVICE != 0 {
            runtime::Request::Pin {
                owner,
                class,
                at,
                keys,
            }
        } else if tiers & HOST != 0 {
            runtime::Request::Load {
                owner,
                class,
                at,
                keys,
            }
        } else {
            allocate(owner, class, at, 1, units)
        }
    }

    /// The `Allocate`s of a token request's first chunk from `hit` and the low watermark, per
    /// cache class: a full-attention or sliding-window class from the positions its read requests
    /// asked for, a recurrent-state class the checkpoint the chunk keeps, and the draft cache,
    /// where the deployment drafts, as full attention over the draft entries.
    pub(crate) fn first_call_asks(
        &self,
        request: &mut Request,
        (owner, hit): (OwnerId, u32),
        (blocks, asks): (&mut [Blocks], &mut Vec<runtime::Request>),
        step: &Step,
    ) {
        let groups = step.groups;
        // A model that keeps a recurrent state computes its first call in its live block, and
        // verifies in the blocks after it.
        if let Some((class, _, _)) = state_shape(request, groups)
            && request.live_asked == 0
            && let Ok(class) = u8::try_from(class)
        {
            let working = state_blocks(u32::try_from(step.config.draft_tokens).unwrap_or(u32::MAX));
            asks.push(allocate(owner, class, LIVE, working, 0));
            request.live_asked = working;
        }
        let end = hit.saturating_add(first_chunk(request, hit, step.budget));
        let interval = state_shape(request, groups).map_or(1, |(_, _, interval)| interval);
        for (index, (&(kind, block), table)) in
            shapes(request, groups).iter().zip(blocks).enumerate()
        {
            let Ok(class) = u8::try_from(index) else {
                continue;
            };
            let (at, count) = if kind.is_overwrite() {
                let Some(at) = kept_for(request, true, (hit, end), block, interval) else {
                    continue;
                };
                (state_position(at, block), 1)
            } else {
                let wanted = reach(end, block, longest(request, groups));
                (table.asked, wanted.saturating_sub(table.asked))
            };
            if count > 0 && !(kind.is_overwrite() && checkpoints(table).contains(&Some(at))) {
                asks.push(allocate(owner, class, at, count, 0));
                ask(table, at, count);
            }
        }
    }
}
