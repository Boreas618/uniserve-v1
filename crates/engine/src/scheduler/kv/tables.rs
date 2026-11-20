//! A request's KV tables, keying, admission sizing, and admission rounds
//! (`specs/scheduler-design.md` §4.2 to §4.4).
//!
//! A token request's first classes are the model's cache groups (`WorkerGroup::cache_groups`),
//! then the encoder-output class when declared before the product classes. A video request holds
//! one block per declared result in the product classes and its slot's trajectory.
//!
//! This module owns keying, unit sizing, prefix lookup, and initial admission round generation.
//! Handoff imports (`handoff.rs`), running-request coverage and lookahead (`running.rs`), and
//! completion/commit/release transitions (`completions.rs`) layer on top of it.

use std::ops::Range;
use std::time::Instant;

use crate::batch::Phase;
use crate::batch::cache::{CacheGroupKind, LIVE, state_blocks};
use proto::config::KvCacheConfig;
use proto::request::ImageEncoder;
use storage::Key;
use storage::key::{Digest, encoder_output, page_key, page_root};
use storage::runtime::{self, GroupId, OwnerId};
use uniserve::video::Product;

use super::super::group::{pipeline, products};
use super::super::{Blocks, Budget, Request, WorkerGroup, monotonic_nanos};
use super::cache::LOW_WATERMARK;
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

/// The blocks of a class a reader continuing from token `boundary` needs (SD §4.4 "The hit").
pub(super) fn needed(kind: CacheGroupKind, block: u32, boundary: u32) -> Range<u32> {
    let end = boundary / block;
    match kind {
        CacheGroupKind::State => end.saturating_sub(1)..end,
        CacheGroupKind::SlidingWindow { window } => {
            (boundary.saturating_sub(window) / block).min(end)..end
        }
        CacheGroupKind::Full | CacheGroupKind::Draft => 0..end,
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
/// then those on the host alone, when the range is those two runs in that order.
fn usable(tiers: &[u8], range: Range<u32>, host: bool) -> Option<(u32, u32)> {
    let slice = tiers.get(range.start as usize..range.end as usize)?;
    let device = slice.iter().take_while(|tier| **tier & DEVICE != 0).count();
    let loaded = slice[device..]
        .iter()
        .take_while(|tier| host && **tier & (DEVICE | HOST) == HOST)
        .count();
    (device + loaded == slice.len()).then_some((count(device), count(loaded)))
}

/// The block boundary a call of `phase` over tokens `start..end` keeps the recurrent state at.
pub(super) fn kept(phase: Phase, start: u32, end: u32, block: u32, interval: u32) -> Option<u32> {
    let boundary = end / block * block;
    let keeps =
        matches!(phase, Phase::Prefill | Phase::Refill) || boundary.is_multiple_of(interval);
    (boundary > start && keeps).then_some(boundary)
}

/// The token a call of `request` over `start..end` keeps its recurrent state at: [`kept`]'s
/// block boundary, or, for the chunk that ends the prompt of a request that transfers its KV,
/// the prompt's end.
pub(crate) fn kept_for(
    request: &Request,
    phase: Phase,
    (start, end): (u32, u32),
    block: u32,
    interval: u32,
) -> Option<u32> {
    kept(phase, start, end, block, interval).or_else(|| {
        let tail = phase == Phase::Prefill
            && start < end
            && end == request.num_prompt_tokens()
            && transfers(request);
        tail.then_some(end)
    })
}

/// The tokens of `request`'s lend when it holds the whole prompt and nothing after it.
pub(super) fn whole_lend(request: &Request) -> Option<u32> {
    let input = request.generation()?;
    let lend = input.lend.as_ref()?;
    (lend.tokens as usize == input.prompt_token_ids.len()).then_some(lend.tokens)
}

/// Whether `request` transfers its KV to a decode replica once its prompt is computed.
pub(super) fn transfers(request: &Request) -> bool {
    request.generation().is_some_and(|input| input.transfer)
}

/// The position in the state table of the checkpoint that holds the recurrent state after
/// token `at - 1`.
pub(super) fn state_position(at: u32, block: u32) -> u32 {
    at.saturating_sub(1) / block.max(1)
}

/// The position of the recurrent-state checkpoint the first row on a slot restores when
/// `request` continues at token `start` (SD §3.4).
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

/// Records positions `at..at + count` as asked in `blocks`.
pub(super) fn ask(blocks: &mut Blocks, at: u32, count: u32) {
    if blocks.first == blocks.asked {
        *blocks = run(at, at, at);
    }
    blocks.asked = blocks.asked.max(at.saturating_add(count));
}

/// The largest block size of the classes that bound a hit: all but the draft cache's.
pub(super) fn step(shapes: &[(CacheGroupKind, u32)]) -> u32 {
    let sizes = shapes.iter().filter(|(kind, _)| !kind.is_draft());
    sizes.map(|&(_, block)| block).max().unwrap_or(1).max(1)
}

/// Whether block `at` of a sliding window of `window` tokens in blocks of `block` lies in the
/// window before an aligned boundary (SD §4.4).
pub(super) fn before_boundary(
    shapes: &[(CacheGroupKind, u32)],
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

/// Whether a request's blocks have keys (SD §4.3): a token request whose context holds no image.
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
pub(super) fn commit(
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

/// The owner of a token request's cache classes: its owner on the group that computes its prompt.
pub(crate) fn kv_owner(request: &Request) -> Option<OwnerId> {
    request.owner_on(Phase::Prefill)
}

/// The group whose memory holds a token request's cache.
pub(super) fn kv_group(request: &Request, groups: &[WorkerGroup]) -> Option<GroupId> {
    let attached = kv_owner(request).and_then(|owner| request.attachment(owner));
    attached
        .map(|(group, _)| group)
        .or_else(|| request.placement_of(Phase::Prefill))
        .or_else(|| {
            let serving = groups
                .iter()
                .find(|group| group.serves(Phase::Prefill) && !group.cache_groups().is_empty());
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

/// The model's cache groups as a token request's first classes: per class, kind and block size.
pub(super) fn shapes<'a>(
    request: &Request,
    groups: &'a [WorkerGroup],
) -> &'a [(CacheGroupKind, u32)] {
    kv_worker(request, groups).map_or(&[], WorkerGroup::cache_groups)
}

/// The longest sequence of `request`'s cache group, in tokens.
pub(super) fn longest(request: &Request, groups: &[WorkerGroup]) -> u32 {
    kv_worker(request, groups).map_or(u32::MAX, WorkerGroup::max_model_len)
}

/// Positions of an attention class's table needed for a call writing up to `end` plus watermark.
pub(super) fn reach(end: u32, block: u32, longest: u32) -> u32 {
    let written = end.div_ceil(block);
    let most = longest.div_ceil(block).max(written);
    written.saturating_add(LOW_WATERMARK).min(most)
}

fn kv_config<'a>(request: &Request, groups: &'a [WorkerGroup]) -> Option<&'a KvCacheConfig> {
    kv_worker(request, groups)?.kv_cache()
}

/// The recurrent-state class of a request's model: its index, block size and interval.
pub(crate) fn state_shape(request: &Request, groups: &[WorkerGroup]) -> Option<(usize, u32, u32)> {
    let group = kv_worker(request, groups)?;
    let shapes = group.cache_groups();
    let class = shapes.iter().position(|(kind, _)| kind.is_state())?;
    Some((class, shapes[class].1, group.state_interval()?))
}

/// Whether the step caches prefixes for `request`'s group.
fn caches_prefixes(request: &Request, groups: &[WorkerGroup], budget: &Budget) -> bool {
    budget.prefix_caching && kv_config(request, groups).is_some_and(|kv| kv.prefix_caching)
}

/// Whether an admission reads its cached prefix (SD §4.3 "Reading").
fn reads(request: &Request, groups: &[WorkerGroup], budget: &Budget) -> bool {
    let Some(input) = request.generation() else {
        return false;
    };
    let caching = caches_prefixes(request, groups, budget);
    keyed(request) && (request.resumes() || (caching && input.cache.read))
}

/// Whether a request commits the blocks it fills (SD §4.3 "Writing").
pub(super) fn writes(request: &Request, groups: &[WorkerGroup], budget: &Budget) -> bool {
    let Some(input) = request.generation() else {
        return false;
    };
    let caching = caches_prefixes(request, groups, budget);
    let cache = &input.cache;
    keyed(request) && caching && cache.write && cache.state_seeds.is_empty()
}

/// The first chunk of a prompt computed from token `from` (SD §7.1).
pub(super) fn first_chunk(request: &Request, from: u32, budget: &Budget) -> u32 {
    let limit = budget.chunk.min(budget.tokens).max(1);
    request
        .num_prompt_tokens()
        .saturating_sub(from)
        .min(limit)
        .max(1)
}

/// Video product classes and sizing (`Open::classes`, `Open::trajectory`).
impl Kv {
    /// Per declared result of a video request, in position order: the phase whose call writes
    /// it, its product class, and the units of its block.
    pub(crate) fn declared_results(
        &self,
        request: &Request,
        groups: &[WorkerGroup],
    ) -> Option<Vec<(Phase, u8, u32)>> {
        let (_, _, bytes) = request.media_shape(groups)?;
        request
            .declared(groups)
            .into_iter()
            .map(|(phase, kind)| {
                let class = self.product_class(kind, groups)?;
                let group = request.serving(phase, groups)?;
                let region = *group.regions(class).first()?;
                let units = self.units_in(region, *bytes.get(kind)?)?;
                Some((phase, class, units))
            })
            .collect()
    }

    /// A video request's trajectory's size in units of the host latent region (SD §3.8, §4.4).
    pub(crate) fn trajectory_units(
        &self,
        request: &Request,
        groups: &[WorkerGroup],
    ) -> Option<u32> {
        let (_, bytes, _) = request.media_shape(groups)?;
        let (region, units) = self.classes.get(usize::from(self.trajectory))?.host?;
        if units > 0 {
            return Some(units);
        }
        self.units_in(region, *bytes)
    }

    /// The class of a video request's conditioning, the product class of its kind.
    pub(super) fn conditioning_class(&self, groups: &[WorkerGroup]) -> Option<u8> {
        let kind = pipeline(groups)?.kind(Product::Conditioning)?;
        self.product_class(kind, groups)
    }

    /// The class of product kind `kind`: the `kind`-th of the classes just before `trajectory`.
    pub(crate) fn product_class(&self, kind: usize, groups: &[WorkerGroup]) -> Option<u8> {
        let first = usize::from(self.trajectory).checked_sub(products(groups).len())?;
        u8::try_from(first.checked_add(kind)?).ok()
    }
}

/// How a request is keyed (SD §4.3).
impl Kv {
    /// The class of encoder outputs: the one after the cache groups, when declared before the
    /// product classes.
    pub(super) fn encoder_class(&self, request: &Request, groups: &[WorkerGroup]) -> Option<u8> {
        let class = shapes(request, groups).len();
        let products = usize::from(self.trajectory).checked_sub(products(groups).len())?;
        (class < products)
            .then(|| u8::try_from(class).ok())
            .flatten()
    }

    /// The key every chain of class `class` starts from (SD §4.3).
    fn root(&self, request: &Request, class: u32) -> Key {
        let cache = request.generation().map(|input| &input.cache);
        let stated = cache.and_then(|cache| cache.state_seeds.get(class as usize));
        let seed = stated
            .map(|seed| Key(*seed))
            .or_else(|| self.seeds.get(class as usize).copied())
            .unwrap_or(Key([0; 32]));
        page_root(&seed, cache.and_then(|cache| cache.isolation_key))
    }

    /// Per cache class, the key of every complete block of a token request's `token_ids`.
    pub(crate) fn keys_of(&self, request: &Request, groups: &[WorkerGroup]) -> Vec<Vec<Key>> {
        let mut keys = vec![Vec::new(); shapes(request, groups).len()];
        self.chain(request, &mut keys, groups);
        keys
    }

    /// Extends each chain of `keys` over the complete blocks of the request's tokens.
    fn chain(&self, request: &Request, keys: &mut [Vec<Key>], groups: &[WorkerGroup]) {
        if !keyed(request) {
            return;
        }
        let tokens = request.all_tokens();
        let shapes = shapes(request, groups).iter().zip(keys.iter_mut());
        for (class, (&(kind, block), chain)) in (0u32..).zip(shapes) {
            let (span, block) = (kind.key_tokens(block) as usize, block as usize);
            let complete = (tokens.len() + block).saturating_sub(span) / block.max(1);
            let mut parent = match chain.last() {
                Some(key) => *key,
                None => self.root(request, class),
            };
            for index in chain.len()..complete {
                let Some(covered) = tokens.get(index * block..index * block + span) else {
                    break;
                };
                parent = page_key(&parent, class, 0, covered);
                chain.push(parent);
            }
        }
    }

    /// Extends `request`'s key chains over any newly appended tokens.
    pub(super) fn extend_keys(&self, request: &mut Request, groups: &[WorkerGroup]) {
        if !keyed(request) {
            return;
        }
        let shape_list = shapes(request, groups).to_vec();
        request.ensure_key_classes(shape_list.len());
        let token_len = request.token_count();
        for (class_idx, (kind, block)) in shape_list.into_iter().enumerate() {
            let class = u32::try_from(class_idx).unwrap_or(u32::MAX);
            let (span, block_usize) = (kind.key_tokens(block) as usize, block as usize);
            let complete = (token_len + block_usize).saturating_sub(span) / block_usize.max(1);
            let existing = request.class_keys(class_idx).len();
            if existing >= complete {
                continue;
            }
            let mut parent = request
                .class_keys(class_idx)
                .last()
                .copied()
                .unwrap_or_else(|| self.root(request, class));
            let mut added = Vec::with_capacity(complete - existing);
            for index in existing..complete {
                let Some(covered) =
                    request.token_slice(index * block_usize..index * block_usize + span)
                else {
                    break;
                };
                parent = page_key(&parent, class, 0, covered);
                added.push(parent);
            }
            for key in added {
                request.push_class_key(class_idx, key);
            }
        }
    }

    /// The key of a request's partial last block of class `class` when its tokens end at `end`.
    pub(super) fn tail_key(
        &self,
        request: &Request,
        (class, end): (usize, u32),
        groups: &[WorkerGroup],
    ) -> Option<Key> {
        let &(_, block) = shapes(request, groups).get(class)?;
        let full = end / block;
        let parent = match full.checked_sub(1) {
            Some(last) => request.key_at(class, last as usize)?,
            None => self.root(request, u32::try_from(class).ok()?),
        };
        let tokens = request.token_slice((full * block) as usize..end as usize)?;
        Some(page_key(&parent, u32::try_from(class).ok()?, 0, tokens))
    }

    /// The key of each encoder output of a request, with no position held yet (SD §4.3).
    pub(crate) fn encodings_of(&self, request: &Request) -> Vec<(Key, Option<u32>)> {
        let Some(input) = request.generation() else {
            let Some(video) = request.video() else {
                return Vec::new();
            };
            let text = video.encoder_inputs.as_ref().map(|inputs| inputs.text);
            let identity = &self.encoder_identity;
            let name = Product::Conditioning.name();
            let key = |text: [u8; 32]| Key(encoder_output(name, identity, &text));
            return text.into_iter().map(|text| (key(text), None)).collect();
        };
        let samples = false;
        let mut draws = 0u64;
        let mut keys = Vec::new();
        for image in &input.multimodal_inputs.images {
            for encoder in &image.encoders {
                let name = encoder.encoder.output();
                let mut digest = Digest::new(b"image-encoding");
                digest.bytes(&image.digest);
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
                keys.push((Key(encoder_output(name, identity, &inputs)), None));
            }
        }
        keys
    }

    /// Charges `units`, per region of the session, with `count` blocks of `class` of `size`
    /// units each in each of its regions on `group`.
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

    /// The units of an encoder output of `rows` rows computed by `group`.
    fn encoding_units(
        &self,
        (group_id, class): (GroupId, u8),
        rows: u32,
        groups: &[WorkerGroup],
    ) -> u32 {
        let Some(group) = group(groups, group_id) else {
            return 1;
        };
        let bytes = u64::from(rows) * u64::from(group.feature_bytes());
        let region = group.regions(class).first().copied();
        let unit = region
            .and_then(|region| self.regions.get(usize::from(region)))
            .map_or(1, |(_, stated)| stated.part_bytes.max(1));
        u32::try_from(bytes.div_ceil(unit).max(1)).unwrap_or(u32::MAX)
    }

    /// The units of the encoder output `request` holds at position `at` of `class` (SD §4.4).
    pub(crate) fn encoding_size(
        &self,
        request: &Request,
        (class, at): (u8, u32),
        group: GroupId,
        groups: &[WorkerGroup],
    ) -> Option<u32> {
        let (_, rows) = self.encoding_at(request, class, at, groups)?;
        if request.is_video() {
            let results = self.declared_results(request, groups)?;
            return results.get(at as usize).map(|&(_, _, units)| units);
        }
        Some(self.encoding_units((group, class), rows, groups))
    }

    /// Which of a request's encoder outputs position `at` of `class` holds, and its rows.
    pub(super) fn encoding_at(
        &self,
        request: &Request,
        class: u8,
        at: u32,
        groups: &[WorkerGroup],
    ) -> Option<(usize, u32)> {
        if let Some(video) = request.video() {
            let conditioning = Some(class) == self.conditioning_class(groups)
                && Some(at) == request.conditioning_position(groups);
            return conditioning.then(|| (0, count(video.prompt_token_ids.len())));
        }
        if Some(class) != self.encoder_class(request, groups) {
            return None;
        }
        let rows = request.image_spans().nth(at as usize);
        Some((at as usize, rows.map_or(0, |(_, rows, ..)| rows)))
    }
}

/// The blocks an admission needs (SD §7.2 "Admission to the cache").
impl Kv {
    /// Per region, the units the admission of a request whose prefix hit holds `hit` tokens
    /// allocates (`fits`).
    pub(crate) fn units_needed(
        &self,
        request: &Request,
        hit: u32,
        groups: &[WorkerGroup],
        budget: &Budget,
    ) -> Vec<u32> {
        self.units(request, (Some(hit), false), groups, budget)
    }

    /// Per region, the units a request's admission holds when no other request holds any
    /// (`never_fits`).
    pub(crate) fn units_alone(
        &self,
        request: &Request,
        groups: &[WorkerGroup],
        budget: &Budget,
    ) -> Vec<u32> {
        self.units(request, (None, true), groups, budget)
    }

    /// Whether the admission of a token request with a prefix hit of `hit` tokens holds no more
    /// than each region's declared units alone (SD §4.4 "The hit").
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

    fn units(
        &self,
        request: &Request,
        (hit, alone): (Option<u32>, bool),
        groups: &[WorkerGroup],
        budget: &Budget,
    ) -> Vec<u32> {
        let mut units = vec![0; self.regions.len()];
        if request.is_video() {
            let results = self.declared_results(request, groups).unwrap_or_default();
            for (at, (phase, class, size)) in (0u32..).zip(results) {
                let group = request.placement_of(phase).or_else(|| {
                    let serving = groups.iter().find(|group| group.serves(phase));
                    serving.map(WorkerGroup::id)
                });
                let Some(group) = group else {
                    continue;
                };
                if !alone && Some(at) == request.conditioning_position(groups) {
                    self.charge_encoding(&mut units, request, (0, group, class, size), groups);
                } else {
                    self.charge_units(&mut units, (group, class), (1, size), groups);
                }
            }
            return units;
        }
        let Some(group) = kv_group(request, groups) else {
            return units;
        };

        let prompt = request.num_prompt_tokens();
        let longest = longest(request, groups);
        let cached = hit.unwrap_or(0);
        let chunk = first_chunk(request, cached, budget);
        let tiers = (hit.is_some() && !alone).then(|| self.tiers(request, group, groups));
        let host = reads_host(request);
        for (index, &(kind, block)) in shapes(request, groups).iter().enumerate() {
            let Ok(class) = u8::try_from(index) else {
                continue;
            };
            if kind.is_draft() {
                continue;
            }
            let pages = prompt.div_ceil(block);
            let least = match kind {
                CacheGroupKind::State => pages.min(2),
                CacheGroupKind::SlidingWindow { window } => {
                    pages.min((window + chunk).div_ceil(block) + 1)
                }
                _ => pages,
            };
            let reaches = |from: u32, to: u32| u32::from(to / block * block > from);
            let first = if kind.is_state() {
                reaches(cached, cached + chunk)
            } else {
                reach(cached + chunk, block, longest) - cached / block
            };
            let blocks = if !keyed(request) && request.image_spans().next().is_some() {
                if kind.is_state() {
                    u32::from(prompt >= block)
                } else {
                    pages
                }
            } else if hit.is_none() {
                least
            } else if kind.is_state() {
                reaches(cached, prompt).min(least)
            } else {
                pages.saturating_sub(cached / block).min(least)
            };
            let range = needed(kind, block, cached);
            let read = if alone {
                range.end.saturating_sub(range.start)
            } else {
                let (device, loaded) = tiers
                    .as_ref()
                    .and_then(|tiers| tiers.get(index))
                    .and_then(|tiers| usable(tiers, range.clone(), host))
                    .unwrap_or((0, 0));
                let pinned = request
                    .class_keys(index)
                    .get(range.start as usize..range.start.saturating_add(device) as usize);
                let unheld = pinned.map_or(0, |keys| self.unheld(keys, group));
                loaded.saturating_add(unheld)
            };
            let mut blocks = blocks.max(first).saturating_add(read);
            if kind.is_state() {
                blocks = blocks.saturating_add(budget.state_blocks);
            }
            self.charge_units(&mut units, (group, class), (blocks, 0), groups);
        }

        if let Some(class) = self.encoder_class(request, groups) {
            for (index, (_, rows, _, input)) in request.image_spans().enumerate() {
                let phase = match input.encoder {
                    ImageEncoder::Vision => Phase::VisionEncode,
                    ImageEncoder::Latent => Phase::LatentEncode,
                };
                let encoder = request.placement_of(phase).unwrap_or(group);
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

    fn charge_encoding(
        &self,
        units: &mut [u32],
        request: &Request,
        (index, group_id, class, size): (usize, GroupId, u8, u32),
        groups: &[WorkerGroup],
    ) {
        let entry = request.encoding_entry(index);
        if entry.is_some_and(|(_, held)| held.is_some()) {
            return;
        }
        let reads = request.generation().is_none_or(|input| input.cache.read);
        let pinned = entry
            .map(|(key, _)| key)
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

    fn on_device(&self, key: Key, group: GroupId) -> bool {
        self.expected_hit(&[key], group)[0] & DEVICE != 0
    }
}

/// An admission's first round and lookup (SD §3.5, §4.1, §4.4).
impl Kv {
    /// The hit `cache` expects for a token request, in tokens (SD §4.4).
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
    /// waits for a `List`, and whether the caller is to ask that `List` now.
    pub(crate) fn awaits_listing(
        &self,
        request: &Request,
        expected: u32,
        groups: &[WorkerGroup],
        budget: &Budget,
    ) -> (bool, bool) {
        let recorded = request.recorded_position();
        let computed = match recorded {
            0 => request.num_prompt_tokens().saturating_sub(1),
            recorded => recorded.min(request.num_prompt_tokens().saturating_sub(1)),
        };
        let token = request.generation().is_some();
        let continues = request.resumes() || recorded > 0;
        let short = token && continues && reads(request, groups, budget) && expected < computed;
        if !short || self.lists_responded > request.listing() {
            return (false, false);
        }
        let ask = self.lists_asked == request.listing() && self.lists_responded == self.lists_asked;
        (true, ask)
    }

    /// What `cache` expects of a token request's prefix on `group` (SD §4.4 "The hit").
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
        let prompt = request.num_prompt_tokens();
        let limit = prompt.saturating_sub(1) / step * step;
        let host = reads_host(request);
        let tiers = self.tiers(request, group, groups);
        let required: Vec<usize> = (0..shapes.len())
            .filter(|&class| !shapes[class].0.is_draft())
            .collect();

        let accepts = |boundary: u32| {
            let read = required.iter().all(|&class| {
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
            let held = required.iter().all(|&class| {
                let (kind, block) = shapes[class];
                let rest = end % block;
                if (kind.is_state() && rest != 0)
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
            outlooks[class] = if kind.is_draft() {
                let range = 0..(hit / block).min(count(tiers.len()));
                let device = tiers[..range.end as usize]
                    .iter()
                    .take_while(|tier| **tier & DEVICE != 0)
                    .count();
                run(0, count(device), count(device))
            } else {
                let range = needed(kind, block, hit);
                let (device, loaded) = usable(tiers, range.clone(), host).unwrap_or((0, 0));
                let shared = range.start + device + loaded;
                let clone = !hit.is_multiple_of(step) && !hit.is_multiple_of(block);
                run(range.start, shared, shared + u32::from(clone))
            };
        }
        (hit, outlooks)
    }

    fn tiers(&self, request: &Request, group: GroupId, groups: &[WorkerGroup]) -> Vec<Vec<u8>> {
        let prompt = request.num_prompt_tokens().saturating_sub(1);
        shapes(request, groups)
            .iter()
            .enumerate()
            .map(|(class, &(_, block))| {
                let keys = request.class_keys(class);
                let blocks = ((prompt / block) as usize).min(keys.len());
                self.expected_hit(&keys[..blocks], group)
            })
            .collect()
    }

    fn prefetches(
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
        let limit = request.num_prompt_tokens().saturating_sub(1) / block_step * block_step;
        let least = if forced {
            1
        } else {
            step.prefetch_min_tokens.max(1)
        };
        let tiers = self.tiers(request, group, groups);
        let present = |boundary: u32| {
            shapes.iter().zip(&tiers).all(|(&(kind, block), tiers)| {
                let range = needed(kind, block, boundary);
                kind.is_draft()
                    || tiers
                        .get(range.start as usize..range.end as usize)
                        .is_some_and(|tiers| {
                            tiers
                                .iter()
                                .all(|tier| *tier & (DEVICE | HOST | REMOTE) != 0)
                        })
            })
        };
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
            let keys = request.class_keys(class);
            let keys = keys
                .get(from..(range.end as usize).min(keys.len()))
                .unwrap_or_default();
            if kind.is_draft() || keys.is_empty() {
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

    /// The first round of `request`'s admission (SD §3.5 `admit`, §4.1).
    pub(crate) fn admission_requests(
        &self,
        request: &mut Request,
        step: &Step,
    ) -> Vec<runtime::Request> {
        let groups = step.groups;
        let mut asks = Vec::new();
        let mut blocks = vec![Blocks::default(); self.classes.len()];
        let mut hit = 0;
        request.reset_live_state();

        if request.is_video() {
            let results = self.declared_results(request, groups).unwrap_or_default();
            let conditioning = request.conditioning_position(groups);
            let key = request.encoding_entry(0).map(|(key, _)| key);
            for (at, (phase, class, units)) in (0u32..).zip(results) {
                let (Some(owner), Some(group)) =
                    (request.owner_on(phase), request.placement_of(phase))
                else {
                    continue;
                };
                asks.push(match key.filter(|_| Some(at) == conditioning) {
                    Some(key) => self.encoder_ask(owner, (class, at), key, Some(group), units),
                    None => allocate(owner, class, at, 1, units),
                });
                if let Some(table) = blocks.get_mut(usize::from(class)) {
                    ask(table, at, 1);
                }
            }
            let key = request.restore_key(self.latent_seed, groups);
            if let (Some(owner), Some(key)) = (request.owner_on(Phase::Denoise), key) {
                asks.push(runtime::Request::Restore { owner, key });
            }
        } else if let (Some(owner), Some(group)) = (kv_owner(request), kv_group(request, groups)) {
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

        request.apply_admission_round(blocks, hit, true);
        asks
    }

    /// The `Pin`, `Load` and `Clone` of each class's expected table `outlooks`.
    pub(super) fn read_asks(
        &self,
        request: &Request,
        (owner, group, hit): (OwnerId, GroupId, u32),
        outlooks: &[Blocks],
        (blocks, asks): (&mut [Blocks], &mut Vec<runtime::Request>),
        groups: &[WorkerGroup],
    ) {
        for (index, (outlook, table)) in outlooks.iter().zip(blocks).enumerate() {
            let Ok(class) = u8::try_from(index) else {
                continue;
            };
            let keys = request.class_keys(index);
            if keys.is_empty() {
                continue;
            }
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

    fn encoder_asks(
        &self,
        request: &Request,
        blocks: &mut [Blocks],
        asks: &mut Vec<runtime::Request>,
        groups: &[WorkerGroup],
    ) {
        let Some(class) = self.encoder_class(request, groups) else {
            return;
        };
        let reads = request.generation().is_some_and(|input| input.cache.read);
        let encodings = request.encoding_entries();
        let inputs = encodings.iter().zip(request.image_spans());
        for (at, ((key, _), (_, rows, _, input))) in (0u32..).zip(inputs) {
            let phase = match input.encoder {
                ImageEncoder::Vision => Phase::VisionEncode,
                ImageEncoder::Latent => Phase::LatentEncode,
            };
            let (Some(owner), Some(group)) = (request.owner_on(phase), request.placement_of(phase))
            else {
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

    fn encoder_ask(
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

    /// The `Allocate`s of a token request's first chunk from `hit` and the low watermark.
    pub(super) fn first_call_asks(
        &self,
        request: &mut Request,
        (owner, hit): (OwnerId, u32),
        (blocks, asks): (&mut [Blocks], &mut Vec<runtime::Request>),
        step: &Step,
    ) {
        let groups = step.groups;
        if let Some((class, _, _)) = state_shape(request, groups)
            && request.live_asked() == 0
            && let Ok(class) = u8::try_from(class)
        {
            let working = state_blocks(u32::try_from(step.config.draft_tokens).unwrap_or(u32::MAX));
            asks.push(allocate(owner, class, LIVE, working, 0));
            request.record_live_asked(0, working);
        }
        let end = hit.saturating_add(first_chunk(request, hit, step.budget));
        let interval = state_shape(request, groups).map_or(1, |(_, _, interval)| interval);
        for (index, (&(kind, block), table)) in
            shapes(request, groups).iter().zip(blocks).enumerate()
        {
            let Ok(class) = u8::try_from(index) else {
                continue;
            };
            let (at, count) = if kind.is_draft() {
                if step.config.draft_tokens == 0 || table.asked > table.end {
                    continue;
                }
                let wanted = end.div_ceil(block) + LOW_WATERMARK;
                (table.asked, wanted.saturating_sub(table.asked))
            } else if kind.is_state() {
                let Some(at) = kept_for(request, Phase::Prefill, (hit, end), block, interval)
                else {
                    continue;
                };
                (state_position(at, block), 1)
            } else {
                let wanted = reach(end, block, longest(request, groups));
                (table.asked, wanted.saturating_sub(table.asked))
            };
            if count > 0 && !(kind.is_state() && checkpoints(table).contains(&Some(at))) {
                asks.push(allocate(owner, class, at, count, 0));
                ask(table, at, count);
            }
        }
    }
}
