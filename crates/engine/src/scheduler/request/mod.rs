//! One request of a scheduler from its arrival to its end (`specs/scheduler-design.md` §2.2):
//! [`Request`], its status ([`RequestStatus`]) and its table of each class at the buffer pool as
//! the scheduler counts it ([`Blocks`]).
//!
//! A request is one row of plain fields, vLLM's `Request`: what the daemon submitted, where the
//! request runs, the calls of each function scheduled and applied, its token progress, the owners
//! it holds at the buffer pool and the positions of each class's table. It holds no unit and no
//! run: a batch names its slot and positions, and the workers find its blocks through their
//! device block tables. Everything else about it is derived from these fields (SD §2.2, §3.3).

use std::collections::BTreeMap;
use std::time::Instant;

use proto::request::{
    CacheResume, Event, FinishReason, GenerationFeatures, GenerationRequest, ImageEncoder,
    ImageEncoderInput, ImageInput, RequestId, StopReason,
};
use storage::Key;
use storage::runtime::{GroupId, OwnerId};

use super::group::WorkerGroup;

/// The events a request's window keeps free for its terminal events (SD §7.1).
const TERMINAL_RESERVE: u32 = 2;

/// Ordered functions a token request may be ready to run (`ready_functions`, excluding `"refill"`
/// which is chosen when the draft cache lags).
const READY_FUNCTIONS: [&str; 5] = [
    "encode_image",
    "encode_latent",
    "prefill",
    "decode",
    "verify",
];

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
    pub placement: BTreeMap<String, GroupId>,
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
    /// Tokens the draft group has computed.
    pub num_draft_tokens: u32,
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
    /// Output tokens the daemon's decoder has passed.
    pub num_acknowledged_tokens: u32,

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
    /// Whether the step can form its next token call as far as the request itself goes.
    pub callable: bool,
    /// For a request that imports a lend, how its full pages arrive, as the KV program chose.
    pub path: Option<uniserve::kv::Path>,
}

/// Whether a call of `function` is a token call, which writes the request's cache.
pub(super) fn writes_tokens(function: &str) -> bool {
    matches!(function, "prefill" | "decode" | "verify" | "refill")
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
        let group = *self.placement.get(function)?;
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
        let token_ids = match &mut input {
            proto::request::Request::Generation(request) => {
                if request.cache.resume.is_none() {
                    request.cache.resume = Some(CacheResume {
                        epoch,
                        request_id: request.request_id.0,
                        num_computed_tokens: 0,
                    });
                }
                context(request)
            }
            proto::request::Request::Diffusion(_) => Vec::new(),
        };
        let num_prompt_tokens = len32(token_ids.len());

        Self {
            id: input.request_id(),
            input,
            arrival,
            status: RequestStatus::Waiting,
            placement: BTreeMap::new(),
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
            num_cached_tokens: 0,
            num_host_tokens: 0,
            listing: 0,
            keys: Vec::new(),
            spec_token_ids: Vec::new(),
            num_draft_tokens: 0,
            live: 0,
            live_asked: 0,
            num_encoded_inputs: 0,
            encodings: Vec::new(),
            unpinned: Vec::new(),
            num_acknowledged_tokens: 0,
            terminal: None,
            event_credit: window.get(),
            event_window: window.get(),
            draft_limit,
            last_progress: arrival,
            callable: true,
            path: None,
        }
    }

    /// The token request this request is.
    pub(crate) fn generation(&self) -> Option<&GenerationRequest> {
        match &self.input {
            proto::request::Request::Generation(request) => Some(request),
            proto::request::Request::Diffusion(_) => None,
        }
    }

    /// Whether the request continues what an engine began before the daemon resubmitted it.
    pub(crate) fn resumes(&self) -> bool {
        match &self.input {
            proto::request::Request::Generation(request) => request.is_migrated(),
            proto::request::Request::Diffusion(video) => video.trajectory.denoised_steps > 0,
        }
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

    /// Whether no call of the request is in flight.
    pub(crate) fn idle(&self) -> bool {
        self.scheduled
            .iter()
            .all(|(function, &scheduled)| scheduled <= self.completed.get(function).copied().unwrap_or(0))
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

    /// How many calls of `function` the request makes in all.
    pub(crate) fn needed(&self, function: &str) -> u32 {
        match function {
            "prefill" | "decode" | "verify" | "refill" => u32::MAX,
            "encode_image" => self.encodings_of(ImageEncoder::Vision),
            "encode_latent" => self.encodings_of(ImageEncoder::Latent),
            _ => 0,
        }
    }

    /// Whether this resumed request already holds every context position before its last
    /// generated token (`num_computed_tokens + 1 == num_prompt_tokens`) and can continue directly
    /// with a single-token `"decode"` step (seeding the slot's commit state via
    /// `Slots::start_decode`) rather than running that single continuation token through a
    /// `"prefill"` graph.
    pub(crate) fn resumes_in_decode(&self, groups: &[WorkerGroup]) -> bool {
        let Some(request) = self.generation() else {
            return false;
        };
        let speculates = groups.iter().any(|group| group.serves("verify"));
        self.resumes()
            && !request.transfer
            && !speculates
            && self.num_computed_tokens.saturating_add(1) == self.num_prompt_tokens
            && self.num_prompt_tokens > 0
            && !self.awaits_encoding()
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
        let left = scheduled < self.needed(function);
        let Some(group) = self.placed(function, groups).filter(|_| left) else {
            return false;
        };

        let resumes_decode = self.resumes_in_decode(groups);
        let computed = self.num_computed_tokens >= self.num_prompt_tokens;
        let speculates = groups.iter().any(|group| group.serves("verify"));
        let window = group.capacity.call_window.max(1);
        let acknowledged = request.stop_strings.is_empty() || self.unacknowledged() < window;
        let generates = (computed || resumes_decode) && !request.transfer;
        match function {
            "prefill" => {
                acknowledged
                    && !computed
                    && !resumes_decode
                    && self.idle()
                    && !self.awaits_encoding()
            }
            "encode_image" => self.idle() && self.encodes_next(ImageEncoder::Vision, groups),
            "encode_latent" => self.idle() && self.encodes_next(ImageEncoder::Latent, groups),
            "decode" => acknowledged && generates && !speculates && self.pipelines(request, window),
            "verify" => acknowledged && generates && speculates && self.idle(),
            "refill" => {
                acknowledged
                    && computed
                    && speculates
                    && self.idle()
                    && self.num_draft_tokens < self.refill_end()
            }
            _ => false,
        }
    }

    /// The functions the request may be given a call of now, in priority order (excluding `"refill"`).
    pub(crate) fn ready_functions<'a>(
        &'a self,
        groups: &'a [WorkerGroup],
    ) -> impl Iterator<Item = &'static str> + 'a {
        READY_FUNCTIONS
            .into_iter()
            .filter(move |&function| self.ready(function, groups))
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

        if !floor && request.stop_token_ids.contains(&token) {
            Some((FinishReason::Stop, Some(StopReason::Token(token))))
        } else if generated >= request.max_und_tokens {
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
            None => true,
            Some((_, Some(StopReason::Token(_)))) => self
                .generation()
                .is_some_and(|request| request.include_stop_token),
            Some((FinishReason::Eos, _)) => !eos.contains(&token),
            Some(_) => true,
        }
    }

    /// Whether the consumer's window holds the events one more call of `function` may add.
    pub(crate) fn has_event_room(&self, function: &str) -> bool {
        let bound = |name: &str| output_bound(name, self.draft_limit);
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

    /// How many drafts the request's next verification carries, `spec_token_ids[..drafts]`.
    pub(crate) fn drafts(&self, eos: &[u32]) -> u32 {
        let Some(request) = self.generation() else {
            return 0;
        };
        if self.num_draft_tokens < self.num_computed_tokens {
            return 0;
        }

        let limit = u64::try_from(request.max_und_tokens).unwrap_or(u64::MAX);
        let remaining = limit
            .saturating_sub(u64::from(self.generated()))
            .saturating_sub(1);
        let most = self
            .spec_token_ids
            .len()
            .min(self.draft_limit as usize)
            .min(usize::try_from(remaining).unwrap_or(usize::MAX));
        let proposals = self.spec_token_ids.get(..most).unwrap_or_default();

        let first = self.banned(eos, 0, &[]);
        let uniform = (1..=most)
            .take_while(|&ahead| {
                self.banned(eos, 0, proposals.get(..ahead).unwrap_or_default()) == first
            })
            .count();
        len32(uniform)
    }

    /// The tokens a token request may not sample at the position after its generated tokens.
    pub(crate) fn banned(&self, eos: &[u32], ahead: u32, drafts: &[u32]) -> Vec<u32> {
        let Some(request) = self.generation() else {
            return Vec::new();
        };
        let sampling = &request.sampling;
        let generated = self.generated_ids();

        let mut banned = Vec::new();
        let count = usize::try_from(self.generated().saturating_add(ahead)).unwrap_or(usize::MAX);
        if count.saturating_add(drafts.len()) < sampling.min_tokens {
            banned.extend_from_slice(eos);
        }
        for word in &sampling.bad_words_ids {
            let Some((&last, prefix)) = word.split_last() else {
                continue;
            };
            let matches = if prefix.len() <= drafts.len() {
                drafts.ends_with(prefix)
            } else {
                let (head, tail) = prefix.split_at(prefix.len() - drafts.len());
                tail == drafts && generated.ends_with(head)
            };
            if matches {
                banned.push(last);
            }
        }
        banned.sort_unstable();
        banned.dedup();
        banned
    }

    /// The first token a refill of the request's draft cache evaluates.
    pub(crate) fn refill_start(&self, state: Option<(usize, u32)>) -> u32 {
        let start = self.num_draft_tokens;
        let resumes = match state {
            None => true,
            Some(_) if start == 0 => true,
            Some((class, block)) => {
                block > 0
                    && start.is_multiple_of(block)
                    && self.blocks.get(class).is_some_and(|table| {
                        let position = start / block - 1;
                        table.first <= position && position < table.end
                    })
            }
        };
        if resumes { start } else { 0 }
    }

    /// Where a refill of the request's draft cache ends.
    pub(crate) fn refill_end(&self) -> u32 {
        let image = self
            .image_spans()
            .filter(|&(_, rows, ..)| rows > 0)
            .find(|&(block, rows, ..)| block.saturating_add(rows) > self.num_draft_tokens);
        match image {
            Some((block, ..)) => block.saturating_sub(1).min(self.num_computed_tokens),
            None => self.num_computed_tokens,
        }
    }

    /// The tokens the next chunk of the request's refill takes within `budget` tokens.
    pub(crate) fn refill_chunk(&self, budget: u32, state: Option<(usize, u32)>) -> u32 {
        let start = self.refill_start(state);
        let target = self.refill_end();
        let mut end = start.saturating_add(budget).min(target);
        if end < target
            && let Some((_, block)) = state
            && block > 0
        {
            end = end / block * block;
        }
        end.saturating_sub(start)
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

    /// The output tokens sent that the daemon's decoder has not passed yet.
    fn unacknowledged(&self) -> u32 {
        self.output_tokens()
            .saturating_sub(self.num_acknowledged_tokens)
    }

    /// The group placed for `function`, if any.
    fn placed<'a>(&self, function: &str, groups: &'a [WorkerGroup]) -> Option<&'a WorkerGroup> {
        let id = *self.placement.get(function)?;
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
    fn encodings_of(&self, kind: ImageEncoder) -> u32 {
        let lacking = self
            .image_spans()
            .enumerate()
            .filter(|(index, (_, _, _, input))| {
                input.encoder == kind && !self.holds_encoding(*index)
            })
            .count();
        let function = match kind {
            ImageEncoder::Vision => "encode_image",
            ImageEncoder::Latent => "encode_latent",
        };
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
        let reach = self
            .placed("prefill", groups)
            .map_or(u32::MAX, widest_prefill);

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

    /// Whether a decode may join behind the request's calls in flight.
    fn pipelines(&self, request: &GenerationRequest, window: u32) -> bool {
        let ahead = self
            .in_flight("prefill")
            .saturating_add(self.in_flight("decode"));
        if ahead == 0 {
            return true;
        }

        let others = self
            .scheduled
            .keys()
            .filter(|function| !matches!(function.as_str(), "prefill" | "decode"))
            .any(|function| self.in_flight(function) > 0);
        let single = request
            .sampling
            .bad_words_ids
            .iter()
            .all(|word| word.len() <= 1);
        !others && single && ahead < window && !self.reaches_limit()
    }

    /// Whether the token calls of the request in flight may sample the last token its limit allows.
    pub(crate) fn reaches_limit(&self) -> bool {
        let Some(request) = self.generation() else {
            return false;
        };
        let ahead = ["prefill", "decode", "verify"]
            .into_iter()
            .map(|function| u64::from(self.in_flight(function)))
            .sum::<u64>();
        let limit = u64::try_from(request.max_und_tokens).unwrap_or(u64::MAX);
        u64::from(self.generated()) + ahead >= limit
    }

    /// Whether this request currently holds the stage of `function`.
    pub(crate) fn holding_stage(&self, function: &str) -> bool {
        self.in_flight(function) > 0
    }

    /// Whether `group`'s stage serving `function` can accept the next call of this request.
    pub(crate) fn group_has_room(&self, function: &str, group: &WorkerGroup) -> bool {
        group.occupancy.has_room(
            function,
            &group.capacity.functions,
            self.holding_stage(function),
        )
    }

    /// Records a scheduled call of `function` on `group` (after `scheduled` already counts it).
    pub(crate) fn occupy_group(&self, function: &str, group: &mut WorkerGroup) {
        let takes = self.in_flight(function) == 1;
        group.occupancy.occupy(function, takes);
    }

    /// Records an applied output of `function` on `group` (after `completed` already counts it).
    pub(crate) fn vacate_group(&self, function: &str, group: &mut WorkerGroup) {
        let gives_up = self.in_flight(function) == 0;
        group.occupancy.vacate(function, gives_up);
    }

    /// Takes this request off `group`, releasing every stage it still holds there.
    pub(crate) fn leave_group(&self, group: &mut WorkerGroup) {
        let id = group.id();
        let held: Vec<String> = self
            .placement
            .iter()
            .filter(|(function, placed)| **placed == id && self.holding_stage(function))
            .map(|(function, _)| function.clone())
            .collect();
        group.occupancy.leave(&held);
    }
}

/// The generation features the groups serve.
pub(super) fn served_features(groups: &[WorkerGroup]) -> GenerationFeatures {
    let serves = |function: &str| groups.iter().any(|group| group.serves(function));
    let mut features = GenerationFeatures::empty();
    if serves("prefill") && (serves("decode") || serves("verify")) {
        features |= GenerationFeatures::UNDERSTANDING;
    }
    if serves("encode_image") {
        features |= GenerationFeatures::VISION_ENCODE;
    }
    if serves("encode_latent") {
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
fn output_bound(function: &str, drafts: u32) -> u32 {
    match function {
        "prefill" | "refill" | "decode" => 4,
        "verify" => 4u32.saturating_add(drafts),
        _ => 2,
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
