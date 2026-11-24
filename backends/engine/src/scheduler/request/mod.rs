//! One request of a scheduler from its arrival to its end:
//! [`Request`], its status ([`RequestStatus`]) and its table of each class at the buffer pool as
//! the scheduler counts it ([`Blocks`]).
//!
//! A request is one row of plain fields, vLLM's `Request`: what the daemon submitted, where the
//! request runs, the calls of each function scheduled and applied, its token progress, the owners
//! it holds at the buffer pool and the positions of each class's table. It holds no unit and no
//! run: a batch names its slot and positions, and the workers find its blocks through their
//! device block tables. Everything else about it is derived from these fields (SD §2.2, §3.3).

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use proto::request::{
    CacheResume, Event, FinishReason, GenerationFeatures, GenerationRequest, ImageEncoder,
    ImageEncoderInput, ImageInput, RequestId, StopReason,
};
use storage::Key;
use storage::runtime::{GroupId, OwnerId};

use super::group::WorkerGroup;

/// The events a request's window keeps free for its terminal events (SD §7.1).
const TERMINAL_RESERVE: u32 = 2;

/// A request of the scheduler.
///
/// Invariants: `completed[f] <= scheduled[f]` and `num_computed_tokens <= token_ids.len()`; no
/// call writes a block the request does not hold or one that is read-only; it holds one owner
/// per group it is attached to, from that group's `Attach` until that owner's `Detach`, or its
/// `Lend` once the lend took effect.
#[derive(Clone, Debug)]
pub(crate) struct Request {
    // What the daemon submitted. Immutable.
    pub id: RequestId,
    /// The request input: prompt, sampling, images, limits, priority, cache policy, and what a
    /// resumed request generated.
    pub input: proto::request::Request,
    pub arrival: Instant,

    // Where it is.
    pub status: RequestStatus,
    /// Per function name, the group that serves it.
    pub groups: BTreeMap<String, GroupId>,
    /// Per group the request is attached to: its owner there (drawn at each admission), its slot
    /// row there (from `Attached`; 0, a row no owner holds, until then), and whether that group
    /// has seen it.
    pub attachments: Vec<(GroupId, OwnerId, u32, bool)>,
    /// Per function name, the calls passed to the executor.
    pub scheduled: BTreeMap<String, u32>,
    /// Per function name, the calls whose output was applied, in index order.
    pub completed: BTreeMap<String, u32>,
    /// Outputs that returned ahead of an earlier call of the same function: the function name and
    /// the call's index.
    pub early: Vec<(String, u32)>,
    /// Per class, its table at the buffer pool as the scheduler counts it.
    pub blocks: Vec<Blocks>,
    /// Whether it is in the scheduler's waiting queue.
    pub queued: bool,
    /// The responses its admission or its lend still waits for.
    pub pending: u32,

    // Token progress.
    /// The prompt, then the output; a resumed request's generated tokens are prompt.
    pub token_ids: Vec<u32>,
    pub num_prompt_tokens: u32,
    /// Tokens written or scheduled to be.
    pub num_computed_tokens: u32,
    /// Of `num_computed_tokens`, the tokens of the decodes and verifications in flight: a call
    /// adds its tokens when it is scheduled, a verification as if each of its drafts stood, and
    /// takes them off when its output is applied, which takes back the drafts it rejected
    /// (vLLM's `num_output_placeholders`).
    pub num_tokens_in_flight: u32,
    /// Of `num_computed_tokens`, the prompt tokens of the ingest calls in flight: a chunk adds its
    /// tokens when it is scheduled and takes them off when its output is applied, whatever the
    /// output. Its positions are not written before then, so nothing commits them.
    pub num_ingest_in_flight: u32,
    /// Whether a call of the request failed after the request ended: the positions
    /// `num_computed_tokens` counts may hold bytes no call wrote, so nothing more of the request
    /// is committed under a key.
    pub unwritten: bool,
    /// The recurrent-state checkpoint a KV import placed inside a block, by its block: that base
    /// holds the state after the lent tokens, not after its block's boundary, so it is never
    /// committed under that block's key.
    pub unkeyed_state: Option<u32>,
    /// The tokens of its prefix hit, over all tiers.
    pub num_cached_tokens: u32,
    /// Of `num_cached_tokens`, the tokens its admission loaded from the host tier: the hit
    /// beyond what its `Pin`s found on the device.
    pub num_host_tokens: u32,
    /// The `List`s the scheduler had asked when the request arrived.
    pub listing: u64,
    /// Per cache group, the key of every complete block of `token_ids`.
    pub keys: Vec<Vec<Key>>,
    /// The drafts the next verification carries.
    pub spec_token_ids: Vec<u32>,
    /// The blocks of the state group the request's owner holds from `crate::batch::cache::LIVE`
    /// on, its live block first and then a verification's, for a model that keeps a recurrent
    /// state; and how many of them it asked for, held or not.
    pub live: u32,
    pub live_asked: u32,
    /// Images whose encoding is placed.
    pub num_encoded_inputs: u32,
    /// The key of each encoder output, and the position the scheduler named for it in the
    /// request's encoder-output table, once held.
    pub encodings: Vec<(Key, Option<u32>)>,
    /// The keys of blocks the request holds that `Cached::pins` does not count it among the
    /// holders of.
    pub unpinned: Vec<Key>,

    // Output and clocks.
    /// The terminal event, held until the calls in flight return when it is `Migratable`.
    pub terminal: Option<Event>,
    /// Events the consumer can still take.
    pub event_credit: u32,
    /// The events the consumer takes ahead of its reports (its front's event window): the most
    /// credit it holds.
    pub event_window: u32,
    /// The most drafts one verification of the request carries.
    pub draft_limit: u32,
    /// Its admission or its last applied call.
    pub last_progress: Instant,
    /// While it waits for its admission, the time the scheduler had room to admit it and the
    /// schedule named it in no step, up to `wait_start` (Linux's `sched_statistics::wait_sum`,
    /// the time a task waited runnable): what the starvation bound judges a waiting request by.
    /// A step whose work names it starts it over.
    pub wait_sum: Duration,
    /// The step since which it has waited with room and unnamed, while it does (Linux's
    /// `sched_statistics::wait_start`).
    pub wait_start: Option<Instant>,
    /// Whether the step can form its next token call as far as the request itself goes.
    pub callable: bool,
    /// For a request that imports a lend, how its full pages arrive, as the KV program chose.
    pub path: Option<evoserve::kv::Path>,
}

/// Whether a call of `function` is a device token call on any worker group in `groups`.
pub(super) fn is_token_call(function: &str, groups: &[WorkerGroup]) -> bool {
    groups
        .iter()
        .any(|group| group.capacity.is_token_function(function))
}

/// Where a request is (vLLM's `RequestStatus`).
///
/// Only `Running` requests are in batches; `Finished` is absorbing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RequestStatus {
    Waiting,
    /// Responses of its admission (an import among them) or of its lend are outstanding at the
    /// buffer pool.
    WaitingForRemoteKvs,
    Running,
    Finished,
}

/// A request's table of one class at the buffer pool, as the scheduler counts it.
///
/// Invariant: `first <= shared <= end <= asked`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Blocks {
    pub first: u32,
    pub shared: u32,
    pub end: u32,
    pub asked: u32,
}

/// How far a request has come, as what its model's `next` reads of it changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Progress {
    computed: u32,
    cached: u32,
    generated: u32,
    queued: bool,
}

impl Request {
    /// How far the request has come in its computation ([`Progress`]).
    pub(crate) fn computed(&self) -> Progress {
        Progress {
            computed: self.num_computed_tokens,
            cached: self.num_cached_tokens,
            generated: self.generated(),
            queued: self.queued,
        }
    }

    /// The group the owner `owner` of this request is attached to, and its slot row there.
    pub(crate) fn attachment(&self, owner: OwnerId) -> Option<(GroupId, u32)> {
        self.attachments
            .iter()
            .find(|(_, attached, _, _)| *attached == owner)
            .map(|&(group, _, slot, _)| (group, slot))
    }

    /// The slot row of this request's own owner on `group`, if it is attached there.
    pub(crate) fn slot_on(&self, group: GroupId) -> Option<u32> {
        self.attachments
            .iter()
            .find(|(attached, _, _, _)| *attached == group)
            .map(|&(_, _, slot, _)| slot)
    }

    /// The owner of this request on the group placed for `function`.
    pub(crate) fn owner_on(&self, function: &str) -> Option<OwnerId> {
        let group = *self.groups.get(function)?;
        self.attachments
            .iter()
            .find(|(attached, _, _, _)| *attached == group)
            .map(|&(_, owner, _, _)| owner)
    }

    /// A request as the daemon submitted it, waiting from `arrival` (SD §3.2).
    pub(crate) fn new(
        input: proto::request::Request,
        epoch: u64,
        arrival: Instant,
        window: std::num::NonZeroU32,
        draft_limit: u32,
    ) -> Self {
        let mut input = input;
        let proto::request::Request::Generation(request) = &mut input;
        if request.cache.resume.is_none() {
            request.cache.resume = Some(CacheResume {
                epoch,
                request_id: request.request_id.0,
                num_computed_tokens: 0,
            });
        }
        let token_ids = context(request);
        let num_prompt_tokens = len32(token_ids.len());

        Self {
            id: input.request_id(),
            input,
            arrival,
            status: RequestStatus::Waiting,
            groups: BTreeMap::new(),
            attachments: Vec::new(),
            scheduled: BTreeMap::new(),
            completed: BTreeMap::new(),
            early: Vec::new(),
            blocks: Vec::new(),
            queued: true,
            pending: 0,
            token_ids,
            num_prompt_tokens,
            num_computed_tokens: 0,
            num_tokens_in_flight: 0,
            num_ingest_in_flight: 0,
            unwritten: false,
            unkeyed_state: None,
            num_cached_tokens: 0,
            num_host_tokens: 0,
            listing: 0,
            keys: Vec::new(),
            spec_token_ids: Vec::new(),
            live: 0,
            live_asked: 0,
            num_encoded_inputs: 0,
            encodings: Vec::new(),
            unpinned: Vec::new(),
            terminal: None,
            event_credit: window.get(),
            event_window: window.get(),
            draft_limit,
            last_progress: arrival,
            wait_sum: Duration::ZERO,
            wait_start: None,
            callable: true,
            path: None,
        }
    }

    /// The token request this request is.
    pub(crate) fn generation(&self) -> Option<&GenerationRequest> {
        let proto::request::Request::Generation(request) = &self.input;
        Some(request)
    }

    /// Whether the request continues what an engine began before the daemon resubmitted it.
    pub(crate) fn resumes(&self) -> bool {
        let proto::request::Request::Generation(request) = &self.input;
        request.is_migrated()
    }

    /// The positions a continuation's contexts reached before it came here.
    pub(crate) fn recorded_position(&self) -> u32 {
        self.generation()
            .and_then(|request| request.cache.resume)
            .map_or(0, |resume| resume.num_computed_tokens)
    }

    /// The tokens a token request generated, those a resumed request brought included.
    pub(crate) fn generated(&self) -> u32 {
        let resumed = self
            .generation()
            .map_or(0, |request| len32(request.generated_token_ids.len()));
        resumed.saturating_add(self.output_tokens())
    }

    /// The calls of `function` passed to the executor whose output has not been applied.
    pub(crate) fn in_flight(&self, function: &str) -> u32 {
        let scheduled = self.scheduled.get(function).copied().unwrap_or(0);
        let completed = self.completed.get(function).copied().unwrap_or(0);
        scheduled.saturating_sub(completed)
    }

    /// The tokens the calls whose outputs were applied computed: `num_computed_tokens` without
    /// those of the calls in flight, the ingest chunks not yet written and the decodes and
    /// verifications whose outputs may still take back a verification's rejected drafts. The keys
    /// of every cache position before it are written.
    pub(crate) fn landed_tokens(&self) -> u32 {
        self.num_computed_tokens
            .saturating_sub(self.num_tokens_in_flight)
            .saturating_sub(self.num_ingest_in_flight)
    }

    /// Whether no call of the request is in flight.
    pub(crate) fn idle(&self) -> bool {
        self.scheduled.iter().all(|(function, &scheduled)| {
            scheduled <= self.completed.get(function).copied().unwrap_or(0)
        })
    }

    /// The blocks of a token request's input images in its context, in context order.
    pub(crate) fn image_spans(
        &self,
    ) -> impl Iterator<Item = (u32, u32, &ImageInput, &ImageEncoderInput)> + '_ {
        let images = self
            .generation()
            .map_or(&[][..], |request| &request.multimodal_inputs.images[..]);
        images
            .iter()
            .flat_map(|image| image.encoders.iter().map(move |input| (image, input)))
            .scan(0u32, |before, (image, input)| {
                let start = image.position.saturating_add(*before);
                let rows = rows(input);
                *before = before.saturating_add(rows);
                Some((start, rows, image, input))
            })
    }

    /// The placed ingest function name for this request, if any.
    pub(crate) fn ingest_function<'a>(&'a self, groups: &[WorkerGroup]) -> Option<&'a str> {
        self.groups.iter().find_map(|(function, &group_id)| {
            groups
                .iter()
                .any(|group| group.id() == group_id && group.capacity.is_ingest(function))
                .then_some(function.as_str())
        })
    }

    /// The placed progress (decode or verify) function name for this request, if any.
    pub(crate) fn progress_function<'a>(&'a self, groups: &[WorkerGroup]) -> Option<&'a str> {
        self.groups.iter().find_map(|(function, &group_id)| {
            groups
                .iter()
                .any(|group| group.id() == group_id && group.capacity.is_progress(function))
                .then_some(function.as_str())
        })
    }

    /// The group placed for this request's ingest function, if any.
    pub(crate) fn ingest_group<'a>(&self, groups: &'a [WorkerGroup]) -> Option<&'a WorkerGroup> {
        self.groups.iter().find_map(|(function, &group_id)| {
            groups
                .iter()
                .find(|group| group.id() == group_id && group.capacity.is_ingest(function))
        })
    }

    /// How many calls of `function` the request makes in all.
    pub(crate) fn needed(&self, function: &str, groups: &[WorkerGroup]) -> u32 {
        let Some(group) = self
            .placed(function, groups)
            .or_else(|| groups.iter().find(|group| group.serves(function)))
        else {
            return 0;
        };
        if group.capacity.is_token_function(function) {
            u32::MAX
        } else if let Some(kind) = group.capacity.encoder_kind(function) {
            self.encodings_of(kind, function)
        } else {
            0
        }
    }

    /// Whether the request feeds its last sampled token to a decode as its first call here: it
    /// resumed (a handoff's import, or a continuation whose admission found its blocks) with
    /// every position before that token computed, and has made no call yet. The token is part of
    /// a continuation's context (`num_prompt_tokens` counts the tokens it generated), but the
    /// engine that sampled it would have fed it to a decode, so the call that continues the
    /// request computes it as that engine would have: a decode, the same numerical path, rather
    /// than a one-token ingest of the prompt kernels, whose other rounding changes every later
    /// token's logits.
    pub(crate) fn decodes_resumed_token(&self) -> bool {
        let Some(request) = self.generation() else {
            return false;
        };
        !request.generated_token_ids.is_empty()
            && self.scheduled.is_empty()
            && self.num_computed_tokens.saturating_add(1) == self.num_prompt_tokens
    }

    /// Whether the request may be given one more call of `function` now.
    pub(crate) fn ready(&self, function: &str, groups: &[WorkerGroup]) -> bool {
        if self.status != RequestStatus::Running {
            return false;
        }
        let Some(request) = self.generation() else {
            return false;
        };
        let scheduled = self.scheduled.get(function).copied().unwrap_or(0);
        let left = scheduled < self.needed(function, groups);
        let Some(group) = self.placed(function, groups).filter(|_| left) else {
            return false;
        };

        let computed = self.num_computed_tokens >= self.num_prompt_tokens;
        let speculates = groups
            .iter()
            .any(|group| group.capacity.verify_function().is_some());
        // A speculating group ingests a resumed request's last sampled token instead: the call
        // that ends a prompt proposes the drafts its first verification reads.
        let resumed = !speculates && self.decodes_resumed_token();
        let window = group.capacity.call_window.max(1);
        let generates = (computed || resumed) && !request.transfer;

        if group.capacity.is_ingest(function) {
            !computed && !resumed && self.idle() && !self.awaits_encoding()
        } else if let Some(kind) = group.capacity.encoder_kind(function) {
            self.idle() && self.encodes_next(kind, groups)
        } else if group.capacity.is_verify(function) {
            generates && speculates && self.pipelines(request, window, groups)
        } else if group.capacity.is_progress(function) {
            generates && !speculates && self.pipelines(request, window, groups)
        } else {
            false
        }
    }

    /// The functions the request may be given a call of now, in priority order.
    pub(crate) fn ready_functions<'a>(
        &'a self,
        groups: &'a [WorkerGroup],
    ) -> impl Iterator<Item = &'a str> + 'a {
        let priority = |function: &str| -> u8 {
            let Some(group) = self.placed(function, groups) else {
                return 9;
            };
            match group.capacity.encoder_kind(function) {
                Some(ImageEncoder::Vision) => 0,
                Some(ImageEncoder::Latent) => 1,
                None if group.capacity.is_ingest(function) => 2,
                None if group.capacity.is_progress(function)
                    && !group.capacity.is_verify(function) =>
                {
                    3
                }
                None if group.capacity.is_verify(function) => 4,
                None => 5,
            }
        };
        let mut ready: Vec<&'a str> = self
            .groups
            .keys()
            .map(String::as_str)
            .filter(|function| self.ready(function, groups))
            .collect();
        ready.sort_by_key(|function| priority(function));
        ready.into_iter()
    }

    /// The end the latest token of a token request gives it, if any.
    pub(crate) fn check_stop(
        &self,
        token: u32,
        eos: &[u32],
    ) -> Option<(FinishReason, Option<StopReason>)> {
        let request = self.generation()?;
        let generated = usize::try_from(self.generated()).unwrap_or(usize::MAX);
        let floor = generated <= request.sampling.min_tokens;

        if generated >= request.max_und_tokens {
            Some((FinishReason::MaxTokens, None))
        } else if !floor && !request.sampling.ignore_eos && eos.contains(&token) {
            Some((FinishReason::Eos, None))
        } else {
            None
        }
    }

    /// Whether a token that [`Request::check_stop`] judged `stop` is sent to the daemon.
    pub(crate) fn publishes(
        &self,
        token: u32,
        stop: Option<&(FinishReason, Option<StopReason>)>,
        eos: &[u32],
    ) -> bool {
        match stop {
            Some((FinishReason::Eos, _)) => !eos.contains(&token),
            _ => true,
        }
    }

    /// Whether the consumer's window holds the events one more call of `function` may add.
    pub(crate) fn has_event_room(&self, function: &str, groups: &[WorkerGroup]) -> bool {
        let bound = |name: &str| output_bound(name, self.draft_limit, groups);
        let in_flight = self
            .scheduled
            .keys()
            .map(|name| self.in_flight(name).saturating_mul(bound(name)))
            .fold(0, u32::saturating_add);
        let needed = in_flight
            .saturating_add(TERMINAL_RESERVE)
            .saturating_add(bound(function));
        self.event_credit >= needed
    }

    /// How many drafts the request's next verification computes at most: the proposals its
    /// slot's progress holds on the device after its steps in flight, which the host learns only
    /// when they land, so the verification is the bound and the device commits what stands
    /// (`Forward::positions`). The bound is the deployment's drafts, held to the tokens the
    /// request may still generate after its steps in flight at their bounds, and to the positions
    /// whose banned tokens the host states alike: the end-of-sequence floor of `min_tokens` holds
    /// at every one or at none, and a request that bans words, which the device's drafts would
    /// complete, verifies none. A draft cache behind the request's landed tokens has proposed
    /// nothing: the request refills it first.
    pub(crate) fn drafts(&self) -> u32 {
        let Some(request) = self.generation() else {
            return 0;
        };
        if !request.sampling.bad_words_ids.is_empty() {
            return 0;
        }

        let generated = u64::from(self.generated()) + u64::from(self.num_tokens_in_flight);
        let limit = u64::try_from(request.max_und_tokens).unwrap_or(u64::MAX);
        let remaining = limit.saturating_sub(generated).saturating_sub(1);
        let floor = u64::try_from(request.sampling.min_tokens).unwrap_or(u64::MAX);
        let banned = match u64::from(self.generated()) >= floor {
            true => u64::MAX,
            false => floor.saturating_sub(1).saturating_sub(generated),
        };

        let most = u64::from(self.draft_limit).min(remaining).min(banned);
        u32::try_from(most).unwrap_or(u32::MAX)
    }

    /// Whether the banned tokens of the request's next row depend on the outcome of its steps in
    /// flight: under the `min_tokens` floor that a verification in flight may or may not have
    /// reached, or with words it bans, which tokens still on the device may complete. The host
    /// states a row's bans, so such a row waits until the steps land (`evoserve::progress`: a row
    /// whose inputs the host computes is issued once they are known).
    pub(crate) fn bans_await_landing(&self, groups: &[WorkerGroup]) -> bool {
        let Some(request) = self.generation() else {
            return false;
        };
        let verifying = self.scheduled.keys().any(|function| {
            groups
                .iter()
                .any(|group| group.capacity.is_verify(function))
                && self.in_flight(function) > 0
        });
        if self.num_tokens_in_flight == 0 || !verifying {
            return false;
        }
        let sampling = &request.sampling;
        let landed = self.generated() as usize;
        let reached = landed + self.num_tokens_in_flight as usize;

        !sampling.bad_words_ids.is_empty()
            || (landed < sampling.min_tokens && reached >= sampling.min_tokens)
    }

    /// The cache positions a prefill chunk of at most `tokens` takes from `num_computed_tokens`.
    pub(crate) fn clip_to_images(&self, tokens: u32) -> u32 {
        let start = self.num_computed_tokens;
        let mut end = start.saturating_add(tokens);
        for (index, (block, rows, _, input)) in self.image_spans().enumerate() {
            if block < start || rows == 0 {
                continue;
            }
            if block >= end {
                break;
            }

            let first = block == start;
            let held = self.holds_encoding(index);
            match input.encoder {
                ImageEncoder::Latent => return if first && held { rows } else { block - start },
                ImageEncoder::Vision if !held => return block - start,
                ImageEncoder::Vision if first => end = end.max(block.saturating_add(rows)),
                ImageEncoder::Vision if block.saturating_add(rows) > end => return block - start,
                ImageEncoder::Vision => {}
            }
        }
        end - start
    }

    /// The tokens this engine generated: `token_ids` after the context.
    fn output_tokens(&self) -> u32 {
        len32(self.token_ids.len()).saturating_sub(self.num_prompt_tokens)
    }

    /// The generated tokens in order: a resumed request's, which end its context, then this
    /// engine's.
    pub(super) fn generated_ids(&self) -> &[u32] {
        let resumed = self
            .generation()
            .map_or(0, |request| request.generated_token_ids.len());
        let start = (self.num_prompt_tokens as usize).saturating_sub(resumed);
        self.token_ids.get(start..).unwrap_or_default()
    }

    /// The group placed for `function`, if any.
    fn placed<'a>(&self, function: &str, groups: &'a [WorkerGroup]) -> Option<&'a WorkerGroup> {
        let id = *self.groups.get(function)?;
        groups.iter().find(|group| group.id() == id)
    }

    /// Whether the request holds the output of encoder input `index`.
    fn holds_encoding(&self, index: usize) -> bool {
        self.encodings
            .get(index)
            .is_some_and(|(_, position)| position.is_some())
    }

    /// The encodings of `kind` a token request makes: those applied, and one per encoder input
    /// of that kind whose output it lacks.
    fn encodings_of(&self, kind: ImageEncoder, function: &str) -> u32 {
        let lacking = self
            .image_spans()
            .enumerate()
            .filter(|(index, (_, _, _, input))| {
                input.encoder == kind && !self.holds_encoding(*index)
            })
            .count();
        let completed = self.completed.get(function).copied().unwrap_or(0);
        completed.saturating_add(len32(lacking))
    }

    /// Whether the context continues, at the computed tokens, with an image block whose output
    /// the request lacks: its prefill waits for the block's encoding.
    fn awaits_encoding(&self) -> bool {
        self.image_spans()
            .enumerate()
            .any(|(index, (start, rows, _, _))| {
                start == self.num_computed_tokens && rows > 0 && !self.holds_encoding(index)
            })
    }

    /// Whether the next encoder input whose output the request lacks is of `kind` and may be
    /// encoded now.
    fn encodes_next(&self, kind: ImageEncoder, groups: &[WorkerGroup]) -> bool {
        let computed = self.num_computed_tokens;
        let text = self.text_before(computed);
        let reach = self.ingest_group(groups).map_or(u32::MAX, widest_prefill);

        for (index, (start, _, image, input)) in self.image_spans().enumerate() {
            if start < computed {
                continue;
            }
            let lacking = !self.holds_encoding(index);
            match input.encoder {
                ImageEncoder::Latent => {
                    return lacking && kind == ImageEncoder::Latent && start == computed;
                }
                ImageEncoder::Vision if lacking => {
                    let near = image.position <= text || image.position - text < reach;
                    return kind == ImageEncoder::Vision && near;
                }
                ImageEncoder::Vision => {}
            }
        }
        false
    }

    /// The text tokens of a token request's context before cache position `position`.
    fn text_before(&self, position: u32) -> u32 {
        let rows = self
            .image_spans()
            .filter(|&(start, _, _, _)| start < position)
            .map(|(_, rows, _, _)| rows)
            .fold(0, u32::saturating_add);
        position.saturating_sub(rows)
    }

    /// Whether a decode or a verification may join behind the request's calls in flight: it
    /// continues its slot's progress on the device, so it waits for no step before it, unless a
    /// call that writes no token step is in flight, the request's window is full, the steps in
    /// flight may reach its limit, or its bans depend on what they commit
    /// ([`Request::bans_await_landing`]; a word of more than one token is completed by tokens
    /// still on the device).
    fn pipelines(
        &self,
        request: &GenerationRequest,
        window: u32,
        groups: &[WorkerGroup],
    ) -> bool {
        let ahead = self
            .scheduled
            .keys()
            .filter(|function| is_token_call(function, groups))
            .map(|function| self.in_flight(function))
            .fold(0, u32::saturating_add);
        if ahead == 0 {
            return true;
        }

        let others = self
            .scheduled
            .keys()
            .filter(|function| !is_token_call(function, groups))
            .any(|function| self.in_flight(function) > 0);
        let single = request
            .sampling
            .bad_words_ids
            .iter()
            .all(|word| word.len() <= 1);
        !others
            && single
            && ahead < window
            && !self.reaches_limit(groups)
            && !self.bans_await_landing(groups)
    }

    /// Whether the token calls of the request in flight may sample the last token its limit allows.
    pub(crate) fn reaches_limit(&self, groups: &[WorkerGroup]) -> bool {
        let Some(request) = self.generation() else {
            return false;
        };
        let ahead = self
            .scheduled
            .keys()
            .filter(|function| is_token_call(function, groups))
            .map(|function| u64::from(self.in_flight(function)))
            .sum::<u64>();
        let limit = u64::try_from(request.max_und_tokens).unwrap_or(u64::MAX);
        u64::from(self.generated()) + ahead >= limit
    }

    /// Whether this request currently holds the stage of `function` on `group`.
    pub(crate) fn holding_stage(&self, function: &str, _group: &WorkerGroup) -> bool {
        self.in_flight(function) > 0
    }

    /// Whether `group`'s stage serving `function` can accept the next call of this request.
    pub(crate) fn group_has_room(&self, function: &str, group: &WorkerGroup) -> bool {
        let stage = group.stage(function);
        group.occupancy.has_room(
            stage,
            &group.capacity.functions,
            self.holding_stage(function, group),
        )
    }

    /// Records a scheduled call of `function` on `group` (after `scheduled` already counts it).
    pub(crate) fn occupy_group(&self, function: &str, group: &mut WorkerGroup) {
        let stage = group.stage(function);
        group.occupancy.occupy(stage, self.in_flight(function) == 1);
    }

    /// Records an applied output of `function` on `group` (after `completed` already counts it).
    pub(crate) fn vacate_group(&self, function: &str, group: &mut WorkerGroup) {
        let stage = group.stage(function);
        group.occupancy.vacate(stage, self.in_flight(function) == 0);
    }

    /// Takes this request off `group`, releasing every stage it still holds there.
    pub(crate) fn leave_group(&self, group: &mut WorkerGroup) {
        let id = group.id();
        let held: Vec<String> = self
            .groups
            .iter()
            .filter(|(function, placed)| {
                **placed == id
                    && group.stage(function) == function.as_str()
                    && self.holding_stage(function, group)
            })
            .map(|(function, _)| function.clone())
            .collect();
        group.occupancy.leave(&held);
    }
}

/// The generation features the groups serve.
pub(super) fn served_features(groups: &[WorkerGroup]) -> GenerationFeatures {
    let mut features = GenerationFeatures::empty();
    if groups
        .iter()
        .any(|group| group.capacity.ingest_function().is_some())
        && groups
            .iter()
            .any(|group| group.capacity.progress_function().is_some())
    {
        features |= GenerationFeatures::UNDERSTANDING;
    }
    if groups
        .iter()
        .any(|group| group.capacity.encoder_function(ImageEncoder::Vision).is_some())
    {
        features |= GenerationFeatures::VISION_ENCODE;
    }
    if groups
        .iter()
        .any(|group| group.capacity.encoder_function(ImageEncoder::Latent).is_some())
    {
        features |= GenerationFeatures::LATENT_ENCODE;
    }
    features
}

/// The ids of a token request's context, one per cache position.
fn context(request: &GenerationRequest) -> Vec<u32> {
    let prompt = &request.prompt_token_ids;
    let blocks: usize = request
        .multimodal_inputs
        .images
        .iter()
        .flat_map(|image| &image.encoders)
        .map(|input| rows(input) as usize)
        .sum();
    let mut ids = Vec::with_capacity(prompt.len() + blocks + request.generated_token_ids.len());

    let mut text = 0;
    for image in &request.multimodal_inputs.images {
        let at = (image.position as usize).clamp(text, prompt.len());
        ids.extend_from_slice(prompt.get(text..at).unwrap_or_default());
        text = at;
        for input in &image.encoders {
            ids.resize(ids.len() + rows(input) as usize, 0);
        }
    }
    ids.extend_from_slice(prompt.get(text..).unwrap_or_default());
    ids.extend_from_slice(&request.generated_token_ids);
    ids
}

/// The cache rows of an encoder input's block: its exact KV length, which admission requires.
fn rows(input: &ImageEncoderInput) -> u32 {
    input.num_cache_tokens.unwrap_or(0)
}

/// The most events one call of `function` adds to its request's stream.
fn output_bound(function: &str, drafts: u32, groups: &[WorkerGroup]) -> u32 {
    if groups.iter().any(|group| group.capacity.is_verify(function)) {
        4u32.saturating_add(drafts)
    } else if is_token_call(function, groups) {
        4
    } else {
        2
    }
}

/// The most tokens a prefill chunk on `group` holds: its widest captured prefill bucket's.
fn widest_prefill(group: &WorkerGroup) -> u32 {
    group
        .capacity
        .buckets
        .iter()
        .filter(|shape| shape.is_prefill())
        .map(|shape| shape.tokens)
        .max()
        .unwrap_or(u32::MAX)
}

/// A count as the `u32` the request's counters hold, saturated.
fn len32(count: usize) -> u32 {
    u32::try_from(count).unwrap_or(u32::MAX)
}

#[cfg(test)]
mod tests;
