//! One request of a scheduler from its arrival to its end:
//! [`Request`], its status ([`RequestStatus`]) and its table of each class at the buffer pool as
//! the scheduler counts it ([`Blocks`]).
//!
//! A request is one row of plain fields, vLLM's `Request`: what the daemon submitted, where the
//! request runs, the calls of each function scheduled and applied, its token progress, the owners
//! it holds at the buffer pool and the positions of each class's table. It holds no unit and no
//! run: a batch names its slot and positions, and the workers find its blocks through their
//! device block tables. Everything else about it is derived from these fields (SD §2.2, §3.3).

use std::collections::{BTreeMap, HashMap};
use std::iter;
use std::ops::Range;
use std::time::Instant;

use crate::batch::Shape;
use proto::request::{
    CacheResume, ConditionExtent, DiffusionRequest, Event, FinishReason, GenerationFeatures,
    GenerationRequest, ImageEncoder, ImageEncoderInput, ImageInput, MigrationCause, RequestId,
    StopReason,
};
use storage::Key;
use storage::key::latent_content;
use storage::runtime::{GroupId, OwnerId};
use uniserve::video::{Extent as VideoBlocks, Phase, Product, ProductSpec};

use super::group::{WorkerGroup, captured, decoder_block, ordered, pipeline, products, total};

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
    /// A video request's plan: per phase, the calls of the model function the phase computes,
    /// as the model's `Model::next` names them in turn (`Request::video_needed`); `None` until
    /// the model is asked, and for a request of a scheduler that asks no model, whose calls are
    /// the base's own counts.
    pub plan: Option<[u32; Phase::COUNT]>,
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
    /// The crossings a video request's calls wait for: per declared result that a group of its
    /// placement reads in a memory its writer does not write it in, the result's position, that
    /// group, the region (by its number) of the run its writer writes it in, and where the
    /// crossing is: `None` until asked, `Some(false)` while asked, `Some(true)` once `Replicated`.
    pub crossings: Vec<(u32, GroupId, u8, Option<bool>)>,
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
            plan: None,
            early: Vec::new(),
            blocks: Vec::new(),
            queued: true,
            pending: 0,
            token_ids,
            num_prompt_tokens,
            num_computed_tokens: 0,
            num_tokens_in_flight: 0,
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
            crossings: Vec::new(),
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

    /// The tokens the calls whose outputs were applied computed: `num_computed_tokens` without
    /// those of the decodes and verifications in flight, whose outputs may still take back a
    /// verification's rejected drafts. The keys of every cache position before it are written.
    pub(crate) fn landed_tokens(&self) -> u32 {
        self.num_computed_tokens
            .saturating_sub(self.num_tokens_in_flight)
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
            return Phase::named(function).is_some_and(|phase| self.video_ready(phase, groups));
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
            "verify" => acknowledged && generates && speculates && self.pipelines(request, window),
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
        let video: &'a [Phase] = if self.is_video() {
            pipeline(groups).map_or(&[], |pipeline| pipeline.phases.as_slice())
        } else {
            &[]
        };
        let token: &'static [&'static str] = if self.is_video() {
            &[]
        } else {
            &READY_FUNCTIONS
        };
        video
            .iter()
            .filter(|&&phase| phase != Phase::Refill)
            .map(|phase| phase.name())
            .chain(token.iter().copied())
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
        if self.num_draft_tokens < self.landed_tokens()
            || !request.sampling.bad_words_ids.is_empty()
        {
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
    /// states a row's bans, so such a row waits until the steps land (`uniserve::progress`: a row
    /// whose inputs the host computes is issued once they are known).
    pub(crate) fn bans_await_landing(&self) -> bool {
        let Some(request) = self.generation() else {
            return false;
        };
        if self.num_tokens_in_flight == 0 || self.in_flight("verify") == 0 {
            return false;
        }
        let sampling = &request.sampling;
        let landed = self.generated() as usize;
        let reached = landed + self.num_tokens_in_flight as usize;

        !sampling.bad_words_ids.is_empty()
            || (landed < sampling.min_tokens && reached >= sampling.min_tokens)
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

    /// Whether a decode or a verification may join behind the request's calls in flight: it
    /// continues its slot's progress on the device, so it waits for no step before it, unless a
    /// call that writes no token step is in flight, the request's window is full, the steps in
    /// flight may reach its limit, or its bans depend on what they commit
    /// ([`Request::bans_await_landing`]; a word of more than one token is completed by tokens
    /// still on the device).
    fn pipelines(&self, request: &GenerationRequest, window: u32) -> bool {
        let ahead = ["prefill", "decode", "verify"]
            .into_iter()
            .map(|function| self.in_flight(function))
            .fold(0, u32::saturating_add);
        if ahead == 0 {
            return true;
        }

        let others = self
            .scheduled
            .keys()
            .filter(|function| !matches!(function.as_str(), "prefill" | "decode" | "verify"))
            .any(|function| self.in_flight(function) > 0);
        let single = request
            .sampling
            .bad_words_ids
            .iter()
            .all(|word| word.len() <= 1);
        !others
            && single
            && ahead < window
            && !self.reaches_limit()
            && !self.bans_await_landing()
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

    /// Whether this request currently holds the stage of `function` on `group`.
    pub(crate) fn holding_stage(&self, function: &str, group: &WorkerGroup) -> bool {
        match group.stage(function) {
            "denoise" => {
                self.scheduled.get("latent_prepare").copied().unwrap_or(0) > 0
                    && self.completed.get("denoise").copied().unwrap_or(0)
                        < self.denoise_steps(group)
            }
            _ => self.in_flight(function) > 0,
        }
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
        let takes = match stage {
            "denoise" => function == "latent_prepare",
            _ => self.in_flight(function) == 1,
        };
        group.occupancy.occupy(stage, takes);
    }

    /// Records an applied output of `function` on `group` (after `completed` already counts it).
    pub(crate) fn vacate_group(&self, function: &str, group: &mut WorkerGroup) {
        let stage = group.stage(function);
        let gives_up = match stage {
            "denoise" => {
                function == "denoise"
                    && self.completed.get("denoise").copied().unwrap_or(0)
                        == self.denoise_steps(group)
            }
            _ => self.in_flight(function) == 0,
        };
        group.occupancy.vacate(stage, gives_up);
    }

    /// Takes this request off `group`, releasing every stage it still holds there.
    pub(crate) fn leave_group(&self, group: &mut WorkerGroup) {
        let id = group.id();
        let held: Vec<String> = self
            .placement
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
        "denoise" => 3,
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

/// The model function each phase's calls compute, as a video model's `Model::next` names it.
pub(super) const FUNCTIONS: [(Phase, &str); 5] = [
    (Phase::TextEncode, "encode"),
    (Phase::LatentPrepare, "condition"),
    (Phase::Denoise, "denoise"),
    (Phase::AudioDecode, "decode_audio"),
    (Phase::VideoDecode, "decode_video"),
];

/// The phase whose calls compute the model function `function`; `None` for a function no phase
/// computes.
pub(super) fn phase_of(function: &str) -> Option<Phase> {
    FUNCTIONS
        .iter()
        .find(|(_, name)| *name == function)
        .map(|(phase, _)| *phase)
}

/// The record a video model's `next` reads of a request whose model functions were given the
/// calls `given` so far, by phase.
pub(super) fn plan_fields(
    given: &[u32; Phase::COUNT],
    units: u32,
) -> (u32, HashMap<String, String>) {
    let computed: Vec<String> = FUNCTIONS
        .iter()
        .filter(|(phase, _)| given[phase.index()] > 0)
        .map(|(phase, name)| format!("{name}:{}", given[phase.index()]))
        .collect();
    let extra = HashMap::from([
        ("computed".to_owned(), computed.join(",")),
        ("video_units".to_owned(), units.to_string()),
    ]);
    (given[Phase::Denoise.index()], extra)
}

/// A video request's calls, products and trajectory.
impl Request {
    /// The video request this request is; `None` for a token request.
    pub(super) fn video(&self) -> Option<&DiffusionRequest> {
        match &self.input {
            proto::request::Request::Diffusion(video) => Some(video),
            proto::request::Request::Generation(_) => None,
        }
    }

    /// Whether this is a video request.
    pub(super) fn is_video(&self) -> bool {
        self.video().is_some()
    }

    /// How many calls of `phase` a video request makes in all; 0 for a token request and for a
    /// phase a video request does not run.
    pub(super) fn video_needed(&self, phase: Phase, groups: &[WorkerGroup]) -> u32 {
        let Some(video) = self.video() else {
            return 0;
        };
        let planned = |phase: Phase, own: u32| self.plan.map_or(own, |plan| plan[phase.index()]);
        match phase {
            Phase::MediaRead => u32::from(!video.conditions.is_empty()),
            Phase::TextEncode if self.found_conditioning() => 0,
            Phase::TextEncode | Phase::LatentPrepare | Phase::AudioDecode => planned(phase, 1),
            Phase::AudioEncode => u32::from(self.video_needed(Phase::AudioDecode, groups) > 0),
            Phase::Denoise => {
                let steps = self.serving(Phase::Denoise, groups);
                planned(phase, steps.map_or(0, |group| group.capacity.denoise_steps))
            }
            Phase::VideoDecode | Phase::VideoEncode => {
                let units = planned(Phase::VideoDecode, video.sampling.video_units);
                units.div_ceil(self.width(groups))
            }
            Phase::Mux => self
                .video_needed(Phase::VideoEncode, groups)
                .saturating_add(1),
            _ => 0,
        }
    }

    /// The denoising steps the request makes on `group`, the group that denoises it: the model's
    /// plan's, or the steps the group states for a scheduler that asks no model.
    pub(super) fn denoise_steps(&self, group: &WorkerGroup) -> u32 {
        self.plan.map_or(group.capacity.denoise_steps, |plan| {
            plan[Phase::Denoise.index()]
        })
    }

    /// Whether a video request may be given one more call of `phase` now.
    pub(super) fn video_ready(&self, phase: Phase, groups: &[WorkerGroup]) -> bool {
        if self.video().is_none() || phase.index() >= Phase::COUNT {
            return false;
        }
        let needed = |phase: Phase| self.video_needed(phase, groups);
        let scheduled = |phase: Phase| self.scheduled.get(phase.name()).copied().unwrap_or(0);
        let completed = |phase: Phase| self.completed.get(phase.name()).copied().unwrap_or(0);
        let in_flight = |phase: Phase| scheduled(phase).saturating_sub(completed(phase));
        let done = |phase: Phase| completed(phase) >= needed(phase);
        let passed = |before: Phase| {
            let group = self.placement.get(before.name()).copied();
            let along = group.is_some()
                && group == self.placement.get(phase.name()).copied()
                && self
                    .serving(phase, groups)
                    .is_some_and(|group| ordered(group, before, phase));
            let count = if along {
                scheduled(before)
            } else {
                completed(before)
            };
            count >= needed(before)
        };

        if scheduled(phase) >= needed(phase) {
            return false;
        }
        if phase != Phase::MediaRead && !done(Phase::MediaRead) {
            return false;
        }
        if !self.crossed(phase, groups) {
            return false;
        }
        match phase {
            Phase::MediaRead | Phase::TextEncode => true,
            Phase::LatentPrepare => passed(Phase::TextEncode),
            Phase::Denoise => {
                let window = |group: &WorkerGroup| group.capacity.call_window.max(1);
                passed(Phase::LatentPrepare)
                    && self
                        .serving(phase, groups)
                        .is_some_and(|group| in_flight(Phase::Denoise) < window(group))
            }
            Phase::VideoDecode => passed(Phase::Denoise) && in_flight(Phase::VideoDecode) == 0,
            Phase::AudioDecode => passed(Phase::Denoise),
            Phase::VideoEncode => completed(Phase::VideoDecode) > scheduled(Phase::VideoEncode),
            Phase::AudioEncode => done(Phase::AudioDecode),
            Phase::Mux => {
                let next = scheduled(Phase::Mux);
                let passed_on = if next < needed(Phase::VideoEncode) {
                    completed(Phase::VideoEncode) > next
                } else {
                    done(Phase::VideoEncode) && done(Phase::AudioEncode)
                };
                in_flight(Phase::Mux) == 0 && passed_on
            }
            _ => false,
        }
    }

    /// The media units call `call` of `phase` covers.
    pub(super) fn round_units(
        &self,
        phase: Phase,
        call: u32,
        groups: &[WorkerGroup],
    ) -> Range<u32> {
        let Some(video) = self.video() else {
            return 0..0;
        };
        if !matches!(phase, Phase::VideoDecode | Phase::VideoEncode) {
            return 0..0;
        }
        let (width, units) = (self.width(groups), video.sampling.video_units);
        let start = call.saturating_mul(width);
        if start >= units {
            return 0..0;
        }
        start..start.saturating_add(width).min(units)
    }

    /// The call of a video decode or encode round whose first unit is `unit`.
    pub(super) fn round_of(&self, unit: u32, groups: &[WorkerGroup]) -> u32 {
        unit / self.width(groups)
    }

    /// The declared results call `call` of `phase` reads, then those it writes, as positions in
    /// the request's product table, and how many it reads.
    pub(super) fn results(
        &self,
        phase: Phase,
        call: u32,
        groups: &[WorkerGroup],
    ) -> (Vec<u32>, u32) {
        let last = call.saturating_add(1) == self.video_needed(phase, groups);
        let (mut reads, mut writes) = (Vec::new(), Vec::new());
        for spec in products(groups) {
            let product = spec.product;
            match spec.extent {
                VideoBlocks::Request => {
                    let declared = self.result(product, 0, groups);
                    if spec.reader == phase && spec.writer != phase {
                        reads.extend(declared);
                    }
                    if spec.writer == phase && (phase != Phase::Denoise || last) {
                        writes.extend(declared);
                    }
                }
                VideoBlocks::Unit => {
                    let round = self.round_units(spec.writer, call, groups);
                    let blocks = |units: Range<u32>| -> Vec<u32> {
                        units
                            .filter_map(|unit| self.result(product, unit, groups))
                            .collect()
                    };
                    if spec.writer == phase {
                        if spec.reader == phase {
                            let before = round.start.checked_sub(1);
                            reads
                                .extend(before.and_then(|unit| self.result(product, unit, groups)));
                        }
                        writes.extend(blocks(round));
                    } else if spec.reader == phase && call < self.video_needed(spec.writer, groups)
                    {
                        reads.extend(blocks(round));
                    }
                }
            }
        }

        let count = u32::try_from(reads.len()).unwrap_or(u32::MAX);
        reads.append(&mut writes);
        (reads, count)
    }

    /// The captured media shape the request rides on the group that denoises it.
    pub(super) fn media_shape<'a>(
        &self,
        groups: &'a [WorkerGroup],
    ) -> Option<&'a (Shape, u64, Vec<u64>)> {
        let video = self.video()?;
        captured(self.serving(Phase::Denoise, groups)?, video)
    }

    /// Whether a video request stores its trajectory before it leaves.
    pub(super) fn stores_trajectory(&self) -> bool {
        let Some(video) = self.video() else {
            return false;
        };
        let preempted = matches!(
            self.terminal,
            Some(Event::Migratable {
                cause: MigrationCause::Drain | MigrationCause::Transfer,
                ..
            })
        );
        let attached = self
            .placement
            .get(Phase::Denoise.name())
            .and_then(|&group| self.slot_on(group))
            .is_some();
        preempted
            && video.trajectory.id.is_some()
            && self
                .completed
                .get(Phase::Denoise.name())
                .copied()
                .unwrap_or(0)
                > 0
            && attached
    }

    /// The key a video request's trajectory at its completed step is stored under.
    pub(super) fn trajectory_key(&self, seed: u64) -> Option<Key> {
        let video = self.video()?;
        let steps = self
            .completed
            .get(Phase::Denoise.name())
            .copied()
            .unwrap_or(0);
        let trajectory = video.trajectory.id?;
        Some(Key(latent_content(seed, trajectory.get(), steps)))
    }

    /// The key a resumed video request's admission restores its trajectory from.
    pub(super) fn restore_key(&self, seed: u64, groups: &[WorkerGroup]) -> Option<Key> {
        let trajectory = &self.video()?.trajectory;
        let steps = trajectory.denoised_steps;
        if steps == 0 || steps >= self.video_needed(Phase::Denoise, groups) {
            return None;
        }
        let seed = trajectory.state_seed.unwrap_or(seed);
        Some(Key(latent_content(seed, trajectory.id?.get(), steps)))
    }

    /// Whether a video request runs to its end instead of being preempted.
    pub(super) fn runs_to_end(&self, groups: &[WorkerGroup]) -> bool {
        self.is_video()
            && self
                .scheduled
                .get(Phase::Denoise.name())
                .copied()
                .unwrap_or(0)
                >= self.video_needed(Phase::Denoise, groups)
    }

    /// The progress a video request reports once a call of `phase` was applied.
    pub(super) fn progress(&self, phase: Phase, groups: &[WorkerGroup]) -> Option<Event> {
        self.video()?;
        let denoised = self
            .completed
            .get(Phase::Denoise.name())
            .copied()
            .unwrap_or(0);
        let name = match phase {
            Phase::MediaRead | Phase::TextEncode => "preparing",
            Phase::LatentPrepare | Phase::Denoise
                if denoised >= self.video_needed(Phase::Denoise, groups) =>
            {
                "decoding"
            }
            Phase::LatentPrepare | Phase::Denoise => "denoising",
            Phase::VideoDecode | Phase::AudioDecode | Phase::VideoEncode | Phase::AudioEncode => {
                "decoding"
            }
            Phase::Mux => "finalizing",
            _ => return None,
        };
        Some(Event::MediaProgress {
            phase: name.to_owned(),
            completed_steps: denoised,
        })
    }

    /// The request's declared results, in position order: per result, the phase whose call
    /// writes it and its product kind, an index into the pipeline's products ([`products`]).
    pub(super) fn declared(&self, groups: &[WorkerGroup]) -> Vec<(Phase, usize)> {
        products(groups)
            .iter()
            .enumerate()
            .flat_map(|(kind, spec)| {
                let count = usize::try_from(self.declares(spec)).unwrap_or(0);
                iter::repeat_n((spec.writer, kind), count)
            })
            .collect()
    }

    /// The position of a video request's conditioning in its product table.
    pub(super) fn conditioning_position(&self, groups: &[WorkerGroup]) -> Option<u32> {
        self.result(Product::Conditioning, 0, groups)
    }

    /// Whether a video request holds its conditioning without encoding it.
    fn found_conditioning(&self) -> bool {
        let held = self.encodings.first().is_some_and(|(_, at)| at.is_some());
        held && self
            .completed
            .get(Phase::TextEncode.name())
            .copied()
            .unwrap_or(0)
            == 0
    }

    /// The position of the `index`-th declared result of `product`, if the request declares it.
    pub(super) fn result(
        &self,
        product: Product,
        index: u32,
        groups: &[WorkerGroup],
    ) -> Option<u32> {
        let mut position: u32 = 0;
        for spec in products(groups) {
            let count = self.declares(spec);
            if spec.product == product {
                return (index < count).then(|| position.saturating_add(index));
            }
            position = position.saturating_add(count);
        }
        None
    }

    /// How many results of the product `spec` declares a video request declares.
    fn declares(&self, spec: &ProductSpec) -> u32 {
        let Some(video) = self.video() else {
            return 0;
        };
        let has = |extent: fn(&ConditionExtent) -> u64| u32::from(total(video, extent) > 0);
        match (spec.extent, spec.product) {
            (VideoBlocks::Unit, _) => video.sampling.video_units,
            (_, Product::ConditionPixels) => has(|condition| condition.pixel_bytes / 3),
            (_, Product::ConditionSamples) => has(|condition| condition.audio_samples),
            (_, Product::VisionPixels) => has(|condition| condition.vision_patches),
            _ => 1,
        }
    }

    /// The group that serves `phase` for the request.
    pub(super) fn serving<'a>(
        &self,
        phase: Phase,
        groups: &'a [WorkerGroup],
    ) -> Option<&'a WorkerGroup> {
        match self.placement.get(phase.name()).copied() {
            Some(id) => groups.iter().find(|group| group.id() == id),
            None => groups.iter().find(|group| group.serves(phase.name())),
        }
    }

    /// The media units one video decode round covers on the group that decodes the request's video.
    fn width(&self, groups: &[WorkerGroup]) -> u32 {
        let Some(block) = self
            .serving(Phase::VideoDecode, groups)
            .and_then(|group| decoder_block(groups, &group.config))
        else {
            return 1;
        };
        let units = block.ranks.len().saturating_mul(block.rank_units());
        u32::try_from(units).unwrap_or(u32::MAX).max(1)
    }

    /// Whether every crossing of a product the next call of `phase` reads into the call's group
    /// was responded to with `Replicated`.
    fn crossed(&self, phase: Phase, groups: &[WorkerGroup]) -> bool {
        let group = self.placement.get(phase.name()).copied();
        if group.is_none() || self.crossings.is_empty() {
            return true;
        }
        let call = self.scheduled.get(phase.name()).copied().unwrap_or(0);
        let (results, reads) = self.results(phase, call, groups);
        let read = &results[..(reads as usize).min(results.len())];
        self.crossings
            .iter()
            .filter(|(at, into, ..)| Some(*into) == group && read.contains(at))
            .all(|(.., state)| *state == Some(true))
    }

    /// Whether a call reads declared result `at`.
    pub(super) fn reads_result(&self, at: u32, groups: &[WorkerGroup]) -> bool {
        self.declared(groups)
            .get(at as usize)
            .and_then(|&(_, kind)| products(groups).get(kind))
            .is_some_and(|spec| self.video_needed(spec.reader, groups) > 0)
    }

    /// Whether the call that writes declared result `at` was applied.
    pub(super) fn written(&self, at: u32, groups: &[WorkerGroup]) -> bool {
        let Some(&(phase, kind)) = self.declared(groups).get(at as usize) else {
            return false;
        };
        if Some(at) == self.conditioning_position(groups) && self.found_conditioning() {
            return true;
        }
        let spec = products(groups).get(kind);
        let unit = spec
            .filter(|spec| spec.extent == VideoBlocks::Unit)
            .and_then(|spec| self.result(spec.product, 0, groups))
            .map(|first| at.saturating_sub(first));
        let call = match unit {
            Some(unit) => self.round_of(unit, groups),
            None => self.video_needed(phase, groups).saturating_sub(1),
        };
        self.completed.get(phase.name()).copied().unwrap_or(0) > call
            || self
                .early
                .iter()
                .any(|(early, index)| early == phase.name() && *index == call)
    }
}

#[cfg(test)]
mod tests;
