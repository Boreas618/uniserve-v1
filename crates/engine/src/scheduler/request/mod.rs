//! One request of a scheduler from its arrival to its end (`specs/scheduler-design.md` §2.2):
//! [`Request`], its status ([`RequestStatus`]) and its table of each class at the buffer pool as
//! the scheduler counts it ([`Blocks`]).
//!
//! A request is one row of plain fields, vLLM's `Request`: what the daemon submitted, where the
//! request runs, the calls of each phase scheduled and applied, its token and video progress, the
//! owners it holds at the buffer pool and the positions of each class's table. It holds no unit and
//! no run: a batch names its slot and positions, and the workers find its blocks through their
//! device block tables. Everything else about it is derived from these fields (SD §2.2, §3.3).
//!
//! This file also holds what a token request's fields say about its next call (SD §3.3): how
//! many calls of a phase it makes ([`Request::needed`]), whether it may be given one more now
//! ([`Request::ready`]), the chunk a prefill or a refill takes, the drafts a verification
//! carries, the stop rules and the consumer's window. A video request's media rows of the two are
//! `video.rs`'s. The validation of a request at its arrival is [`Scheduler::validate`].
//!
//! # A token request's context
//!
//! The context is what its prefill writes: the prompt's text tokens with the blocks of its input
//! images, then the tokens a resumed request generated before. Each encoder input of an image
//! writes one block of `num_cache_tokens` rows, before the prompt token at the image's position,
//! the encoders of an image in order and images at one position in input order. `token_ids` holds
//! one id per cache position (an image block's rows are id 0), so `num_prompt_tokens` is the
//! context's length and `num_computed_tokens` counts cache positions, image rows included
//! ([`Request::image_spans`]). A chunk takes a block whole or ends before it, so a block is
//! either written or wholly ahead of `num_computed_tokens`.
//!
//! Encoder input `i` (in context order) has its output at entry `i` of `encodings`. The entry's
//! position is set once the request holds that output: from `Pinned` at its admission, or once
//! the encode call that computed it was applied. An encoder input whose entry has no position
//! still needs its encode call.

use std::collections::HashMap;
use std::time::Instant;

use crate::batch::{Phase, Shape};
use proto::request::{
    CacheResume, ConditionExtent, Event, FinishReason, GenerationFeatures, GenerationRequest,
    ImageEncoder, ImageEncoderInput, ImageInput, RequestId, StopReason,
};
use storage::Key;
use storage::runtime::{GroupId, OwnerId};

use std::iter;
use std::ops::Range;

use proto::request::{DiffusionRequest, MigrationCause};
use storage::key::latent_content;
use uniserve::video::{Extent as VideoBlocks, Product, ProductSpec};

use super::group::{
    WorkerGroup, captured, decoder_block, ordered, pipeline, products, total, variants,
};

/// The events a request's window keeps free for its terminal events (SD §7.1).
const TERMINAL_RESERVE: u32 = 2;

/// A request of the scheduler.
///
/// Invariants: `completed[p] <= scheduled[p]` and `num_computed_tokens <= token_ids.len()`; no
/// call writes a block the request does not hold or one that is read-only; it holds one owner
/// per group it is attached to, from that group's `Attach` until that owner's `Detach`, or its
/// `Lend` once the lend took effect.
#[derive(Clone, Debug)]
pub(crate) struct Request {
    // What the daemon submitted. Immutable.
    pub id: RequestId,
    /// The token or video request: prompt, sampling, images, limits, priority, cache policy, and
    /// what a resumed request generated.
    pub input: proto::request::Request,
    pub arrival: Instant,

    // Where it is.
    pub status: RequestStatus,
    /// Per phase, by [`Phase::index`], the group that serves it; `None` until placed.
    pub placement: [Option<GroupId>; Phase::COUNT],
    /// Per group the request is attached to: its owner there (drawn at each admission), its slot
    /// row there (from `Attached`; 0, a row no owner holds, until then), and
    /// whether that group has seen it.
    pub attachments: Vec<(GroupId, OwnerId, u32, bool)>,
    /// Per phase, the calls passed to the executor.
    pub scheduled: [u32; Phase::COUNT],
    /// Per phase, the calls whose output was applied, in index order.
    pub completed: [u32; Phase::COUNT],
    /// A video request's plan: per phase, the calls of the model function the phase computes,
    /// as the model's `Model::next` names them in turn (`Request::video_needed`); `None` until
    /// the model is asked, and for a request of a scheduler that asks no model, whose calls are
    /// the base's own counts.
    pub plan: Option<[u32; Phase::COUNT]>,
    /// Outputs that returned ahead of an earlier call of the same phase: the phase and the call's
    /// index.
    pub early: Vec<(Phase, u32)>,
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
    /// beyond what its `Pin`s found on the device. Set with the hit once the admission's last
    /// response arrived, and counted as host hits at admission.
    pub num_host_tokens: u32,
    /// The `List`s the scheduler had asked when the request arrived. A resumed request whose
    /// expected hit falls short of what its previous life computed is admitted once a `List`
    /// asked after it arrived has been responded to (SD §4.4 "The hit").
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
    /// request's encoder-output table, once held. A video request's one encoder output is its
    /// conditioning, held at its position in the request's product table.
    pub encodings: Vec<(Key, Option<u32>)>,
    /// The keys of blocks the request holds that `Cached::pins` does not count it among the
    /// holders of: a block responded to with `Duplicate`, which stays private to it (BP §9, R4), and an
    /// encoder output it computed and did not commit. Giving up its pins passes over them.
    pub unpinned: Vec<Key>,
    /// The crossings a video request's calls wait for (SD §3.3, BP §15 "A product read in
    /// another process"): per declared result that a group of its placement reads in a memory
    /// its writer does not write it in, the result's position, that group, the region (by its
    /// number) of the run its writer writes it in, and where the crossing is: `None` until it is
    /// asked, `Some(false)` while it is asked and not responded to, `Some(true)` once it was responded to
    /// `Replicated`. Set by its admission.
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
    /// The most drafts one verification of the request carries (the deployment's
    /// `speculative_config.num_draft_tokens`): the bound its consumer's window reserves for a
    /// verification's tokens.
    pub draft_limit: u32,
    /// Its admission or its last applied call.
    pub last_progress: Instant,
    /// Whether the step can form its next token call as far as the request itself goes: the
    /// blocks the call writes are held and writable, and its consumer's window holds the call's
    /// events. Judged before each step asks the schedule (`Scheduler::judge_calls`); the request's
    /// `pending()` states a token call only while it holds. True for a request with no token call
    /// ahead.
    pub callable: bool,
    /// For a request that imports a lend, how its full pages arrive, as the KV program chose
    /// (`super::handoff`); `None` until it responded.
    pub path: Option<scheduling::kv::Path>,
}

/// Whether a call of `phase` is a token call, which writes the request's cache.
pub(super) fn writes_tokens(phase: Phase) -> bool {
    matches!(
        phase,
        Phase::Prefill | Phase::Decode | Phase::Verify | Phase::Refill
    )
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
/// Invariant: `first <= shared <= end <= asked`. The counts are positions in the table of the
/// owner on the group that writes the class; in a cache group's table a position is the logical
/// index of its block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Blocks {
    /// Entries before it were given up or never asked for: for a sliding window, its window's
    /// first block.
    pub first: u32,
    /// Entries before it are read-only: pinned, loaded, or committed through the executor.
    pub shared: u32,
    /// Entries held. Raised only by completions.
    pub end: u32,
    /// Entries asked for, held or not.
    pub asked: u32,
}

/// How far a request has come, as what its model's `next` reads of it changes: the tokens
/// computed or scheduled, those its prefix hit holds, those it generated, and whether it waits
/// for admission. A request asked at one is asked again at any other: after a step it
/// computed, a hit, or a preemption that sent it back.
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

    /// The owner of this request on the group placed for `phase`, which every request for the
    /// classes that phase writes names (SD §4.2); `None` while the phase is placed nowhere or the
    /// request is not attached to its group.
    pub(crate) fn owner_on(&self, phase: Phase) -> Option<OwnerId> {
        let group = self.placement.get(phase.index()).copied().flatten()?;
        self.attachments
            .iter()
            .find(|(attached, _, _, _)| *attached == group)
            .map(|&(_, owner, _, _)| owner)
    }
}

/// A request's arrival, its progress and its next call (SD §2.2, §3.2, §3.3, §7.2).
impl Request {
    /// A request as the daemon submitted it, waiting from `arrival` (SD §3.2).
    ///
    /// A token request's context is laid out as the module documentation states: a resumed
    /// request's generated tokens continue its prompt, so they are computed as prompt and its
    /// generated count continues from them, while its usage charges its own prompt only. A token
    /// request without `cache.resume` is given `{epoch, request_id}`, `epoch` being the engine
    /// epoch's (`S/admission.rs:116-121`). The request is queued, with nothing placed, held or
    /// scheduled and the consumer's whole window as its credit; its `blocks`, `keys` and
    /// `encodings` are its admission's to fill.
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
            // A video request's prompt is its text encoding's input, which reads `input`.
            proto::request::Request::Diffusion(_) => Vec::new(),
        };
        let num_prompt_tokens = len32(token_ids.len());

        Self {
            id: input.request_id(),
            input,
            arrival,
            status: RequestStatus::Waiting,
            placement: [None; Phase::COUNT],
            attachments: Vec::new(),
            scheduled: [0; Phase::COUNT],
            completed: [0; Phase::COUNT],
            plan: None,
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

    /// The token request this request is; `None` for a video request.
    pub(crate) fn generation(&self) -> Option<&GenerationRequest> {
        match &self.input {
            proto::request::Request::Generation(request) => Some(request),
            proto::request::Request::Diffusion(_) => None,
        }
    }

    /// Whether the request continues what an engine began before the daemon resubmitted it: a
    /// token request that carries generated tokens, a video request with stored denoising steps.
    /// Such a request waits ahead of every other (SD §3.2).
    pub(crate) fn resumes(&self) -> bool {
        match &self.input {
            proto::request::Request::Generation(request) => request.is_migrated(),
            proto::request::Request::Diffusion(video) => video.trajectory.denoised_steps > 0,
        }
    }

    /// The positions a continuation's contexts reached before it came here, as the daemon's
    /// record of it states them (`CacheResume::num_computed_tokens`): what its admission expects
    /// to find in the buffer pool by key. Zero for a request that brought none.
    pub(crate) fn recorded_position(&self) -> u32 {
        self.generation()
            .and_then(|request| request.cache.resume)
            .map_or(0, |resume| resume.num_computed_tokens)
    }

    /// The tokens a token request generated, those a resumed request brought included: what its
    /// token limit, its `min_tokens` and its usage count.
    pub(crate) fn generated(&self) -> u32 {
        let resumed = self
            .generation()
            .map_or(0, |request| len32(request.generated_token_ids.len()));
        resumed.saturating_add(self.output_tokens())
    }

    /// The calls of `phase` passed to the executor whose output has not been applied.
    pub(crate) fn in_flight(&self, phase: Phase) -> u32 {
        let index = phase.index();
        match (self.scheduled.get(index), self.completed.get(index)) {
            (Some(scheduled), Some(completed)) => scheduled.saturating_sub(*completed),
            _ => 0,
        }
    }

    /// Whether no call of the request is in flight.
    pub(crate) fn idle(&self) -> bool {
        Phase::ALL
            .into_iter()
            .all(|phase| self.in_flight(phase) == 0)
    }

    /// The blocks of a token request's input images in its context (SD §2.2, "the request's
    /// image spans"), in context order: each block's first cache position, its rows, its image
    /// and its encoder input. The `i`-th block is encoder input `i`, whose output is
    /// `encodings[i]`. Empty for a video request.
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
                // A block starts after the prompt tokens before its image and every earlier block.
                let start = image.position.saturating_add(*before);
                let rows = rows(input);
                *before = before.saturating_add(rows);
                Some((start, rows, image, input))
            })
    }

    /// How many calls of `phase` the request makes in all (SD §3.3). A token request's
    /// prefills, decodes, verifications and refills are not counted: each runs while its state
    /// calls for it, and this is `u32::MAX`. Its vision and latent encodings are one per encoder
    /// input of that kind whose output its admission's `Pin` did not find: those applied, and
    /// those whose output it still lacks. A video request's calls are `video_needed`'s.
    pub(crate) fn needed(&self, phase: Phase, groups: &[WorkerGroup]) -> u32 {
        if self.is_video() {
            return self.video_needed(phase, groups);
        }
        match phase {
            Phase::Prefill | Phase::Decode | Phase::Verify | Phase::Refill => u32::MAX,
            Phase::VisionEncode => self.encodings_of(ImageEncoder::Vision),
            Phase::LatentEncode => self.encodings_of(ImageEncoder::Latent),
            _ => 0,
        }
    }

    /// Whether the request may be given one more call of `phase` now (SD §3.3): it runs, it has
    /// calls of the phase left, and its state allows one. Neither the consumer's window
    /// ([`Request::has_event_room`]) nor the group's room is asked here. A video request's rows
    /// are `video_ready`'s; a token request's, on the group placed for the phase, are:
    ///
    /// - a prefill chunk, while the context is not computed and nothing of the request is in
    ///   flight, unless the context continues with an image block whose output it lacks;
    /// - a vision or latent encoding, of the next encoder input whose output it lacks, with
    ///   nothing in flight: a vision block while its image lies within the widest chunk of the
    ///   text computed, a latent block once the context reached it (`S/batching/next.rs:542-568`);
    /// - a decode, once the context is computed, in a deployment that does not speculate, behind
    ///   at most its prompt's last chunk and its decodes, fewer than the group's call window, none
    ///   when it bans a multi-token word, and not so many that they could reach its token limit
    ///   (`S/execution/projection.rs:290-352`, `:426-436`);
    /// - a verification, once the context is computed, in a deployment that speculates, with
    ///   nothing in flight;
    /// - a refill of its draft cache in such a deployment, once the context is computed, with
    ///   nothing in flight, while the draft cache ends before [`Request::refill_end`];
    /// - under stop strings, no token call while the outputs of as many calls as the group's call
    ///   window are unacknowledged (`:486`);
    /// - for a request that transfers ([`GenerationRequest::transfer`]), no decode or
    ///   verification: its prompt's last chunk samples its first token, and then, with nothing of
    ///   it in flight, it lends its KV and continues on the decode replica its route named.
    pub(crate) fn ready(&self, phase: Phase, groups: &[WorkerGroup]) -> bool {
        if self.status != RequestStatus::Running {
            return false;
        }
        let Some(request) = self.generation() else {
            return self.video_ready(phase, groups);
        };
        let left = self
            .scheduled
            .get(phase.index())
            .is_some_and(|&scheduled| scheduled < self.needed(phase, groups));
        let Some(group) = self.placed(phase, groups).filter(|_| left) else {
            return false;
        };

        let computed = self.num_computed_tokens >= self.num_prompt_tokens;
        let speculates = groups.iter().any(|group| group.serves(Phase::Verify));
        let window = group.capacity.call_window.max(1);
        let acknowledged = request.stop_strings.is_empty() || self.unacknowledged() < window;
        // A request that transfers generates nothing past the first token its prompt samples: a
        // decode pipelined behind that chunk would keep a call of it in flight at every step, and
        // it would never be idle to lend.
        let generates = computed && !request.transfer;
        match phase {
            Phase::Prefill => acknowledged && !computed && self.idle() && !self.awaits_encoding(),
            Phase::VisionEncode => self.idle() && self.encodes_next(ImageEncoder::Vision, groups),
            Phase::LatentEncode => self.idle() && self.encodes_next(ImageEncoder::Latent, groups),
            Phase::Decode => {
                acknowledged && generates && !speculates && self.pipelines(request, window)
            }
            Phase::Verify => acknowledged && generates && speculates && self.idle(),
            Phase::Refill => {
                acknowledged
                    && computed
                    && speculates
                    && self.idle()
                    && self.num_draft_tokens < self.refill_end()
            }
            _ => false,
        }
    }

    /// The phases the request may be given a call of now, in the order its next call is named:
    /// the policy's view of it names the first (SD §5.2). A token request's encodings come before
    /// its prefill; a video request's phases follow the order its pipeline offers them in
    /// (`uniserve::video::Pipeline::phases`). A refill is never named: only the policy's `refill`
    /// asks for one.
    pub(crate) fn ready_phases<'a>(
        &'a self,
        groups: &'a [WorkerGroup],
    ) -> impl Iterator<Item = Phase> + 'a {
        let order: &[Phase] = match pipeline(groups) {
            Some(pipeline) if self.is_video() => &pipeline.phases,
            _ if self.is_video() => &[],
            _ => &Phase::ALL,
        };
        order
            .iter()
            .copied()
            .filter(move |&phase| phase != Phase::Refill && self.ready(phase, groups))
    }

    /// The end the latest token of a token request gives it, if any (`S/output.rs:794-812`).
    /// The token is in `token_ids` already, so it counts as generated. In order: a stop token
    /// ends it with `Stop` unless at most `min_tokens` tokens are generated; reaching the token
    /// limit ends it with `MaxTokens` whatever the floor; an end-of-sequence token of `eos` ends
    /// it with `Eos` unless it ignores them or is under the floor.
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

    /// Whether a token that [`Request::check_stop`] judged `stop` is sent to the daemon
    /// (`S/output.rs:862-893`): every token that continues the request; a stop token only with
    /// `include_stop_token`; the end-of-sequence token that ends it as `Eos` never; any other
    /// token that ends it always. An end-of-sequence id that reaches the token limit, as under
    /// `ignore_eos`, is a generated token like any other: it is counted in the request's usage,
    /// so it is sent with its logprobs, whatever text it decodes to.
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

    /// Whether the consumer's window holds the events one more call of `phase` may add (SD §3.4,
    /// §7.1): the credit covers the bound of every call in flight, the terminal's reserve and
    /// the call's own bound, a verification carrying at most the request's draft limit. A
    /// request whose consumer is slow keeps its slot and blocks nobody.
    pub(crate) fn has_event_room(&self, phase: Phase) -> bool {
        let bound = |phase| output_bound(phase, self.draft_limit);
        let in_flight = Phase::ALL
            .into_iter()
            .map(|phase| self.in_flight(phase).saturating_mul(bound(phase)))
            .fold(0, u32::saturating_add);
        let needed = in_flight
            .saturating_add(TERMINAL_RESERVE)
            .saturating_add(bound(phase));
        self.event_credit >= needed
    }

    /// How many drafts the request's next verification carries, `spec_token_ids[..drafts]`
    /// (SD §7.2 "Speculation", `S/speculation.rs:229-267`): none while its draft cache does not
    /// cover its computed tokens; else what its last forward proposed, at most its draft limit
    /// and one fewer than the tokens it may still generate, cut before the first draft at whose
    /// position the request bans other tokens than at the verification's first (a bad word's
    /// prefix forming across the drafts, or the `min_tokens` floor crossed), since a
    /// verification's rows sample under one banned set. `eos` are the deployment's
    /// end-of-sequence tokens.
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

    /// The tokens a token request may not sample at the position after its generated tokens,
    /// `ahead` more that its calls in flight commit, and `drafts` (SD §7.2 "Tokens banned per
    /// step", `S/batching/next.rs:641-671`), sorted and deduplicated: the end-of-sequence tokens
    /// `eos` while those tokens are fewer than `min_tokens`, and the last token of every bad word
    /// whose prefix the generated tokens and the drafts end with (vLLM's `apply_bad_words`). The
    /// tokens `ahead` are not known yet; a request that bans a multi-token word has none in
    /// flight when it decodes, so they matter only for the floor.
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
            // A prefix longer than the drafts ends in the generated tokens, a shorter one in the
            // drafts alone.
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

    /// The first token a refill of the request's draft cache evaluates (SD §7.2 "A refill
    /// chunk", `S/speculation.rs:394-412`): the end of its valid draft cache when the model keeps
    /// no state per slot or the request holds the state checkpoint that ends there, 0 otherwise.
    /// `state` is the class of the model's state checkpoints, by its index in `blocks`, with the
    /// tokens one checkpoint block spans, `None` for a model that keeps no state per slot; the
    /// checkpoint ending at token `t` is at position `t / block - 1` of that class's table.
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

    /// Where a refill of the request's draft cache ends (SD §3.3 `Refill`, §7.2 "Speculation"):
    /// at the tokens its cache holds, or one position before the first image block that ends
    /// after the draft cache does. A draft entry is the drafter's evaluation of a position with
    /// the token after it, and an image block's rows carry no token: no refill row reads one,
    /// and none takes one as the token after its last (`rows.rs`). The draft cache counts its
    /// entries from its start, so it never grows past the image either: such a request verifies
    /// without drafts from there on.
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

    /// The tokens the next chunk of the request's refill takes within `budget` tokens (SD §3.4,
    /// §7.2 "A refill chunk", `S/speculation.rs:394-441`): from [`Request::refill_start`] toward
    /// [`Request::refill_end`], ending on a checkpoint boundary of `state` when it stops short of
    /// it, so that the next chunk continues from a kept checkpoint. 0 when no chunk fits.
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

    /// The cache positions a prefill chunk of at most `tokens` takes from `num_computed_tokens`
    /// (SD §3.4, §7.1 "A prefill chunk", `S/batching/next.rs:438-500`): the text up to the limit
    /// and each vision block it reaches whole, when the request holds the block's output and the
    /// limit holds the block or the block starts the chunk (the step's budget then decides alone,
    /// in `charge`); otherwise the chunk ends before the block. A latent block is a prefill of its
    /// own: a chunk that starts with it takes it whole and nothing more, any other ends before it.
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

    /// The group placed for `phase`, if any.
    fn placed<'a>(&self, phase: Phase, groups: &'a [WorkerGroup]) -> Option<&'a WorkerGroup> {
        let id = self.placement.get(phase.index()).copied().flatten()?;
        groups.iter().find(|group| group.id() == id)
    }

    /// Whether the request holds the output of encoder input `index`.
    fn holds_encoding(&self, index: usize) -> bool {
        self.encodings
            .get(index)
            .is_some_and(|(_, position)| position.is_some())
    }

    /// The encodings of `kind` a token request makes: those applied, and one per encoder input
    /// of that kind whose output it lacks. An applied encoding's output is held, so the sum stays
    /// as the encodings complete.
    fn encodings_of(&self, kind: ImageEncoder) -> u32 {
        let lacking = self
            .image_spans()
            .enumerate()
            .filter(|(index, (_, _, _, input))| {
                input.encoder == kind && !self.holds_encoding(*index)
            })
            .count();
        let phase = match kind {
            ImageEncoder::Vision => Phase::VisionEncode,
            ImageEncoder::Latent => Phase::LatentEncode,
        };
        self.completed[phase.index()].saturating_add(len32(lacking))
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
    /// encoded now (`S/batching/next.rs:542-568`): a latent block once the context reached it,
    /// since a prefill of its own writes it; a vision block while its image lies within the
    /// widest chunk of the prefill's group from the text computed, so that a chunk can take it
    /// whole. An unwritten latent block ends the search: the blocks after it are encoded once it
    /// is written.
    fn encodes_next(&self, kind: ImageEncoder, groups: &[WorkerGroup]) -> bool {
        let computed = self.num_computed_tokens;
        let text = self.text_before(computed);
        let reach = self
            .placed(Phase::Prefill, groups)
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

    /// The text tokens of a token request's context before cache position `position`, which no
    /// block straddles.
    fn text_before(&self, position: u32) -> u32 {
        let rows = self
            .image_spans()
            .filter(|&(start, _, _, _)| start < position)
            .map(|(_, rows, _, _)| rows)
            .fold(0, u32::saturating_add);
        position.saturating_sub(rows)
    }

    /// Whether a decode may join behind the request's calls in flight (SD §7.2 "Pipelined
    /// decodes"): only its prompt's last chunk and its decodes may be ahead of it, fewer than
    /// `window`, none when it bans a multi-token word (whose next ban depends on tokens not seen
    /// yet), and not so many that they could reach its token limit.
    fn pipelines(&self, request: &GenerationRequest, window: u32) -> bool {
        let ahead = self
            .in_flight(Phase::Prefill)
            .saturating_add(self.in_flight(Phase::Decode));
        if ahead == 0 {
            return true;
        }

        let others = Phase::ALL
            .into_iter()
            .filter(|phase| !matches!(phase, Phase::Prefill | Phase::Decode))
            .any(|phase| self.in_flight(phase) > 0);
        let single = request
            .sampling
            .bad_words_ids
            .iter()
            .all(|word| word.len() <= 1);
        !others && single && ahead < window && !self.reaches_limit()
    }

    /// Whether the token calls of the request in flight may sample the last token its limit
    /// allows (`S/execution/projection.rs:290-352`): its generated tokens and one token for each
    /// prefill, decode and verification in flight reach `max_und_tokens`. Its next token call,
    /// if any, waits for their outputs. False for a video request.
    pub(crate) fn reaches_limit(&self) -> bool {
        let Some(request) = self.generation() else {
            return false;
        };
        let ahead = [Phase::Prefill, Phase::Decode, Phase::Verify]
            .into_iter()
            .map(|phase| u64::from(self.in_flight(phase)))
            .sum::<u64>();
        let limit = u64::try_from(request.max_und_tokens).unwrap_or(u64::MAX);
        u64::from(self.generated()) + ahead >= limit
    }
}

/// The generation features the groups serve (SD §7.2, the features of the workers,
/// `S/run.rs:22-45`): understanding where prefill and token progress are served, and each image
/// encoder whose encoding is. Token progress is a decode, or a verification on a deployment that
/// speculates: a speculating rank captures verification buckets in place of decode buckets, and a
/// request's calls after its prefill are then verifications, with or without drafts.
pub(super) fn served_features(groups: &[WorkerGroup]) -> GenerationFeatures {
    let serves = |phase: Phase| groups.iter().any(|group| group.serves(phase));
    let mut features = GenerationFeatures::empty();
    if serves(Phase::Prefill) && (serves(Phase::Decode) || serves(Phase::Verify)) {
        features |= GenerationFeatures::UNDERSTANDING;
    }
    if serves(Phase::VisionEncode) {
        features |= GenerationFeatures::VISION_ENCODE;
    }
    if serves(Phase::LatentEncode) {
        features |= GenerationFeatures::LATENT_ENCODE;
    }
    features
}

/// The ids of a token request's context, one per cache position, as the module documentation
/// lays it out: the prompt with each image block's rows (id 0) before the prompt token at its
/// image's position, then the tokens a resumed request generated.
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

/// The most events one call of `phase` adds to its request's stream (SD §7.1, `S/lib.rs:604-626`):
/// a prefill chunk, a refill or a decode 4, a verification 4 and one for each of the `drafts` it
/// may carry, a denoising step 3, every other call 2.
const fn output_bound(phase: Phase, drafts: u32) -> u32 {
    match phase {
        Phase::Prefill | Phase::Refill | Phase::Decode => 4,
        Phase::Verify => 4u32.saturating_add(drafts),
        Phase::Denoise => 3,
        _ => 2,
    }
}

/// The most tokens a prefill chunk on `group` holds: its widest captured prefill bucket's, which
/// bounds every chunk (SD §5.2 ceilings); unbounded when it captured none.
fn widest_prefill(group: &WorkerGroup) -> u32 {
    group
        .capacity
        .buckets
        .iter()
        .filter(|shape| variants(Phase::Prefill).contains(&shape.variant))
        .map(|shape| shape.tokens)
        .max()
        .unwrap_or(u32::MAX)
}

/// A count as the `u32` the request's counters hold, saturated.
fn len32(count: usize) -> u32 {
    u32::try_from(count).unwrap_or(u32::MAX)
}

/// The model function each phase's calls compute, as a video model's `Model::next` names it: the
/// prompt's encoding, the latent preparation (whose call computes the conditioning the network
/// reads, `condition`, beside the noise, the condition draws and the schedule's start), the
/// denoising steps and the decodes of the track and of the video. The host's phases (the media
/// read, the encodes and the muxing) compute no model function: they are the base's, around them.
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
/// calls `given` so far, by phase: the field `computed` lists each function's calls
/// (`encode:1,condition:1,denoise:8`), `video_units` states the media units of its timeline (the
/// tokens of its video decode), and `generated` its denoising steps.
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

    /// How many calls of `phase` a video request makes in all (SD §3.3); 0 for a token request
    /// and for a phase a video request does not run.
    ///
    /// The calls of a phase that computes a model function are the model's: as many as its
    /// `next` named for the function ([`Request::plan`]), the tokens of a video decode being the
    /// timeline's media units, of which a round covers the decoder group's width. A scheduler
    /// that asks no model counts them itself: one encode, preparation and track decode, the
    /// denoising steps the group that denoises states, and every unit of the timeline. The
    /// prompt is encoded only when the admission's `Pin` did not find its conditioning. Each
    /// decoded round is encoded once and passed to the muxer once, before a final muxing call
    /// that assembles the artifact; the track is encoded once it was decoded.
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

    /// The denoising steps the request makes on `group`, the group that denoises it: the
    /// model's plan's, or the steps the group states for a scheduler that asks no model.
    pub(super) fn denoise_steps(&self, group: &WorkerGroup) -> u32 {
        self.plan.map_or(group.capacity.denoise_steps, |plan| {
            plan[Phase::Denoise.index()]
        })
    }

    /// Whether a video request may be given one more call of `phase` now (SD §3.3, with the rules
    /// of `S/execution/media.rs:269-403` and the splice tail of gap G11). It has calls of the
    /// phase left, every crossing of a product the call reads into its group was responded to
    /// `Replicated` (BP §15 "A product read in another process"), and:
    ///
    /// - every call but the media read waits until the read completed: the text encoding reads
    ///   the vision pixels it wrote and the latent preparation the condition pixels and samples,
    ///   and nothing later is offered before them;
    /// - the latent preparation waits until the text encoding is passed on (at once when the
    ///   admission found the conditioning), and a denoising step until the preparation is, with
    ///   at most the denoising group's call window of steps in flight (`Capacity::call_window`:
    ///   the step its denoiser runs and those its queue depth holds behind it, so that the
    ///   denoiser never waits for the host between steps and a preemption meets the request at a
    ///   step boundary within that many steps);
    /// - the decoders wait until every denoising step is passed on, and a video decode round
    ///   until the round before it completed: its first unit splices onto the tail of that
    ///   round's last unit;
    /// - a video encode round waits until its decode round completed, the audio encode until the
    ///   audio decode did, and a muxing call until the encode round it hands over did, one muxing
    ///   call at a time; the final one waits for every encode round and the audio encode.
    ///
    /// A predecessor is passed on once its calls are scheduled when it runs on the same group
    /// as `phase` and every rank of that group that runs `phase` runs it too ([`ordered`]): each
    /// such rank's worker runs the two in submission order. It is passed on once its calls
    /// completed otherwise: nothing orders another group's write before the read, nor the write
    /// of a rank whose own worker passes the read (a decoder rank that does not denoise receives
    /// its latents from its process's first denoising rank, `BufferMemory::share`).
    pub(super) fn video_ready(&self, phase: Phase, groups: &[WorkerGroup]) -> bool {
        if self.video().is_none() || phase.index() >= Phase::COUNT {
            return false;
        }
        let needed = |phase: Phase| self.video_needed(phase, groups);
        let scheduled = |phase: Phase| self.scheduled[phase.index()];
        let completed = |phase: Phase| self.completed[phase.index()];
        let in_flight = |phase: Phase| scheduled(phase).saturating_sub(completed(phase));
        let done = |phase: Phase| completed(phase) >= needed(phase);
        let passed = |before: Phase| {
            let group = self.placement[before.index()];
            let along = group.is_some()
                && group == self.placement[phase.index()]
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

    /// The media units call `call` of `phase` covers: a video decode round and the encode of what
    /// it decoded take the decoder group's width of the request's media units, the last round
    /// what remains. Empty for every other call. A media row's `unit` is the start.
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

    /// The call of a video decode or encode round whose first unit is `unit`, a media row's
    /// `unit`: the round's index among the request's calls of its phase ([`Request::round_units`]).
    pub(super) fn round_of(&self, unit: u32, groups: &[WorkerGroup]) -> u32 {
        unit / self.width(groups)
    }

    /// The declared results call `call` of `phase` reads, then those it writes, as positions in
    /// the request's product table, and how many it reads: a media row's `results` and `reads`
    /// (SD §2.3; `S/execution/media.rs:1043-1150`).
    ///
    /// The text encoding reads the vision pixels of the conditions' vision blocks, whose features
    /// it computes inside the call. The latent preparation reads the conditioning, the condition
    /// pixels and the condition samples, in the order the denoiser tells them apart by class, and
    /// encodes the condition latents inside the call. The video units are one block, reserved
    /// whole at admission, of which each round writes the slice of its units (from its row's
    /// `unit`). A video decode round after the first reads the splice tail of the unit before its
    /// own, which the round before it wrote, and every round writes the tail of each unit it
    /// decodes, one block per unit. An encode round writes the encoded unit of each unit of its
    /// round, one block per unit, which the process that decoded the unit encodes, so that each
    /// block is written in one process. Only the last denoising step writes the latents the
    /// decoders read; the steps before it keep the trajectory in the slot. A muxing call hands
    /// over the encoded units of the round it follows, and the final one reads nothing.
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
                // A product of one block per request: its reading phase reads it, and its
                // writing phase writes it, every call its slice of it, except that only the last
                // denoising step writes the latents: the steps before it keep the trajectory in
                // the slot.
                VideoBlocks::Request => {
                    let declared = self.result(product, 0, groups);
                    if spec.reader == phase && spec.writer != phase {
                        reads.extend(declared);
                    }
                    if spec.writer == phase && (phase != Phase::Denoise || last) {
                        writes.extend(declared);
                    }
                }
                // A product of one block per media unit: the writing round writes the blocks of
                // its units, the reading call of the same index reads them, and a product its own
                // phase reads is the carry the round before left at the unit before the round's.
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

    /// The captured media shape the request rides on the group that denoises it, with the bytes
    /// of a slot's trajectory and of a block of each product kind there: the smallest of the
    /// group's shapes that holds the request (`Capacity::media_bytes`).
    pub(super) fn media_shape<'a>(
        &self,
        groups: &'a [WorkerGroup],
    ) -> Option<&'a (Shape, u64, Vec<u64>)> {
        let video = self.video()?;
        captured(self.serving(Phase::Denoise, groups)?, video)
    }

    /// Whether a video request stores its trajectory before it leaves (SD §3.8, §7.3
    /// "Preemption"; `S/preemption/media.rs:150-175`): a drain or a failed crossing preempted it
    /// (its terminal is `Migratable` with the cause `Drain` or `Transfer`), the daemon gave it a
    /// trajectory identity, it completed at least one denoising step, and it is attached to the
    /// group that denoises it, whose slot holds the trajectory. A lost group's trajectory is gone
    /// with it, and step 0 is the request's noise, which any engine draws again.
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
        let attached = self.placement[Phase::Denoise.index()]
            .and_then(|group| self.slot_on(group))
            .is_some();
        preempted
            && video.trajectory.id.is_some()
            && self.completed[Phase::Denoise.index()] > 0
            && attached
    }

    /// The key a video request's trajectory at its completed step is stored under,
    /// `latent_content(seed, trajectory, steps)`, with `seed` the latent seed of what the serving
    /// epoch's denoising computes (SD §4.3; `S/trajectories.rs:487`). `None` for a token request
    /// and for a request that names no trajectory.
    pub(super) fn trajectory_key(&self, seed: u64) -> Option<Key> {
        let video = self.video()?;
        let steps = self.completed[Phase::Denoise.index()];
        let trajectory = video.trajectory.id?;
        Some(Key(latent_content(seed, trajectory.get(), steps)))
    }

    /// The key a resumed video request's admission restores its trajectory from: when it names
    /// `0 < denoised_steps < steps`, the trajectory after those steps, under the latent seed of
    /// the epoch that stored it when the request names one (`state_seed`) and `seed` otherwise
    /// (SD §7.3 "Resume"; `S/preemption/media.rs:318-325`, `S/trajectories.rs:817`). `None` for a
    /// request that starts from noise.
    pub(super) fn restore_key(&self, seed: u64, groups: &[WorkerGroup]) -> Option<Key> {
        let trajectory = &self.video()?.trajectory;
        let steps = trajectory.denoised_steps;
        if steps == 0 || steps >= self.video_needed(Phase::Denoise, groups) {
            return None;
        }
        let seed = trajectory.state_seed.unwrap_or(seed);
        Some(Key(latent_content(seed, trajectory.id?.get(), steps)))
    }

    /// Whether a video request runs to its end instead of being preempted: every denoising step
    /// is scheduled, so what remains is bounded (SD §3.8, §7.3 "Preemption"). False for a token
    /// request.
    pub(super) fn runs_to_end(&self, groups: &[WorkerGroup]) -> bool {
        self.is_video()
            && self.scheduled[Phase::Denoise.index()] >= self.video_needed(Phase::Denoise, groups)
    }

    /// The progress a video request reports once a call of `phase` was applied
    /// (`S/execution/results.rs:308-333`): `preparing` after the read of its conditions or the
    /// encoding of its prompt; after its preparation or a step, `denoising` while steps remain and
    /// `decoding` once none does; `decoding` after a decode or an encode of its media;
    /// `finalizing` after a muxing call, the final one included; with the steps its trajectory
    /// completed. `None` for a token request and for a phase a video request does not run.
    pub(super) fn progress(&self, phase: Phase, groups: &[WorkerGroup]) -> Option<Event> {
        self.video()?;
        let denoised = self.completed[Phase::Denoise.index()];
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

    /// The position of a video request's conditioning in its product table: where its admission
    /// pins or allocates it, its text encoding writes it and its latent preparation reads it.
    pub(super) fn conditioning_position(&self, groups: &[WorkerGroup]) -> Option<u32> {
        self.result(Product::Conditioning, 0, groups)
    }

    /// Whether a video request holds its conditioning without encoding it: its admission's `Pin`
    /// found it under its key (`encodings`, its one encoder output), before any text encoding
    /// completed, which holds it from then on too.
    fn found_conditioning(&self) -> bool {
        let held = self.encodings.first().is_some_and(|(_, at)| at.is_some());
        held && self.completed[Phase::TextEncode.index()] == 0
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

    /// How many results of the product `spec` declares a video request declares
    /// (`S/graph.rs:140-242`): one per media unit of a product of units (a splice tail, commit
    /// `e69a91146`, and an encoded unit), a condition product when its conditions have what it
    /// holds, and one of every other product.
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

    /// The group that serves `phase` for the request: the one it is placed on, or before its
    /// placement the first group that serves the phase.
    pub(super) fn serving<'a>(
        &self,
        phase: Phase,
        groups: &'a [WorkerGroup],
    ) -> Option<&'a WorkerGroup> {
        match self.placement.get(phase.index()).copied().flatten() {
            Some(id) => groups.iter().find(|group| group.id() == id),
            None => groups.iter().find(|group| group.serves(phase)),
        }
    }

    /// The media units one video decode round covers on the group that decodes the request's
    /// video: the ranks of its block that serves video decodes, each taking the units the block
    /// deals a rank (`BlockConfig::rank_units`, `S/execution/media.rs:564-572`); 1 when the group
    /// places no such block. Every rank of the group decodes its share of a round in one call,
    /// the rounds' shares dealt to the ranks in order and in reverse alternately (SD §3.3).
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
    /// was responded to with `Replicated` (`Request::crossings`): the call then reads the product in each
    /// memory its group reads it in. True for a call that reads nothing another process wrote.
    fn crossed(&self, phase: Phase, groups: &[WorkerGroup]) -> bool {
        let group = self.placement[phase.index()];
        if group.is_none() || self.crossings.is_empty() {
            return true;
        }
        let call = self.scheduled[phase.index()];
        let (results, reads) = self.results(phase, call, groups);
        let read = &results[..(reads as usize).min(results.len())];
        self.crossings
            .iter()
            .filter(|(at, into, ..)| Some(*into) == group && read.contains(at))
            .all(|(.., state)| *state == Some(true))
    }

    /// Whether a call reads declared result `at`: the request makes calls of the phase that reads
    /// its kind. A request whose admission found its conditioning reads no vision pixels.
    pub(super) fn reads_result(&self, at: u32, groups: &[WorkerGroup]) -> bool {
        self.declared(groups)
            .get(at as usize)
            .and_then(|&(_, kind)| products(groups).get(kind))
            .is_some_and(|spec| self.video_needed(spec.reader, groups) > 0)
    }

    /// Whether the call that writes declared result `at` was applied: the call of the result's
    /// phase that writes it (for a product of one block per media unit, the round of the block's
    /// unit; the last call of the phase otherwise), counted in order or ahead of an earlier
    /// call. A conditioning the admission's `Pin`
    /// found was written before the request arrived.
    pub(super) fn written(&self, at: u32, groups: &[WorkerGroup]) -> bool {
        let Some(&(phase, kind)) = self.declared(groups).get(at as usize) else {
            return false;
        };
        if Some(at) == self.conditioning_position(groups) && self.found_conditioning() {
            return true;
        }
        // A block of a product of units is written by the round of its unit.
        let spec = products(groups).get(kind);
        let unit = spec
            .filter(|spec| spec.extent == VideoBlocks::Unit)
            .and_then(|spec| self.result(spec.product, 0, groups))
            .map(|first| at.saturating_sub(first));
        let call = match unit {
            Some(unit) => self.round_of(unit, groups),
            None => self.video_needed(phase, groups).saturating_sub(1),
        };
        self.completed[phase.index()] > call || self.early.contains(&(phase, call))
    }
}

impl Request {
    /// Whether this request currently holds the stage of `phase` on `group`.
    pub(crate) fn holding_stage(&self, phase: Phase, group: &WorkerGroup) -> bool {
        match group.stage(phase) {
            Phase::Denoise => {
                self.scheduled[Phase::LatentPrepare.index()] > 0
                    && self.completed[Phase::Denoise.index()] < self.denoise_steps(group)
            }
            _ => self.in_flight(phase) > 0,
        }
    }

    /// Whether `group`'s stage serving `phase` can accept the next call of this request.
    pub(crate) fn group_has_room(&self, phase: Phase, group: &WorkerGroup) -> bool {
        let stage = group.stage(phase);
        group.occupancy.has_room(
            stage,
            &group.capacity.rows,
            self.holding_stage(phase, group),
        )
    }

    /// Records a scheduled call of `phase` on `group` (after `scheduled` already counts it).
    pub(crate) fn occupy_group(&self, phase: Phase, group: &mut WorkerGroup) {
        let stage = group.stage(phase);
        let takes = match stage {
            Phase::Denoise => phase == Phase::LatentPrepare,
            _ => self.in_flight(phase) == 1,
        };
        group.occupancy.occupy(stage, takes);
    }

    /// Records an applied output of `phase` on `group` (after `completed` already counts it).
    pub(crate) fn vacate_group(&self, phase: Phase, group: &mut WorkerGroup) {
        let stage = group.stage(phase);
        let gives_up = match stage {
            Phase::Denoise => {
                phase == Phase::Denoise
                    && self.completed[Phase::Denoise.index()] == self.denoise_steps(group)
            }
            _ => self.in_flight(phase) == 0,
        };
        group.occupancy.vacate(stage, gives_up);
    }

    /// Takes this request off `group`, releasing every stage it still holds there.
    pub(crate) fn leave_group(&self, group: &mut WorkerGroup) {
        let id = Some(group.id());
        let mut held = [false; Phase::COUNT];
        for phase in Phase::ALL {
            let placed = self.placement[phase.index()] == id;
            if placed && group.stage(phase) == phase && self.holding_stage(phase, group) {
                held[phase.index()] = true;
            }
        }
        group.occupancy.leave(&held);
    }
}

#[cfg(test)]
mod tests;
