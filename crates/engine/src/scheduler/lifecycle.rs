//! Shared request lifecycle transitions (`specs/scheduler-design.md` §3.2, §3.5, §3.7, §3.8):
//! arrival and validation, admission settlement and requeue, cancellation, finish/release/free,
//! event emission, and unit accounting for returning requests.

use std::time::Instant;

use crate::batch::Phase;
use proto::request::{
    DiffusionRequest, Event, FinishReason, ImageEncoder, MigrationCause, RejectionKind, RequestId,
    StopReason,
};
use service::span::{self, Stage};
use storage::runtime::{self, GroupId};

use super::kv;
use super::request::condition_total;
use super::{Output, Request, RequestStatus, STEPS, Scheduler, unix_secs};

/// The rejection of a request that arrives while the waiting queue is at its bound (SD §7.2).
const QUEUE_FULL: &str = "scheduler waiting queue is full";

/// A request from the daemon that arrived while a warm-up request held its id, which waits until
/// that warm-up request is forgotten ([`Scheduler::warm_up`]).
#[derive(Debug)]
pub(super) struct Deferred {
    input: proto::request::Request,
    /// The event window its consumer stated.
    window: std::num::NonZeroU32,
    /// The end the daemon asked of it while it waited (`Message::Cancel`).
    pub(super) ended: Option<FinishReason>,
}

/// Arrival, warm-up deferral, and deployment validation (SD §3.2, §7.2).
impl Scheduler {
    /// Whether request `id` takes calls this step: admitted and in no queue, running or waiting
    /// for the transfer of its blocks to the group that decodes it.
    pub(super) fn is_running(&self, id: RequestId) -> bool {
        self.requests
            .get(&id)
            .is_some_and(Request::is_running_or_transferring)
    }

    /// Takes a request from the daemon (SD §3.2).
    pub(crate) fn add_request(
        &mut self,
        input: proto::request::Request,
        window: std::num::NonZeroU32,
    ) {
        if let Some(deferred) = self.warm_ups.get_mut(&input.request_id()) {
            *deferred = Some(Deferred {
                input,
                window,
                ended: None,
            });
            return;
        }
        self.arrive(input, window);
    }

    /// Queues `input`, a request under the event window `window`, or refuses it (`add_request`).
    fn arrive(&mut self, input: proto::request::Request, window: std::num::NonZeroU32) {
        let id = input.request_id();
        let trace = input.trace();
        if trace != 0 {
            span::end(Stage::Enqueue, trace);
        }

        if let Err(message) = self.validate(&input) {
            let kind = RejectionKind::Invalid;
            return self.send(id, Event::Rejected { kind, message });
        }
        if self.queue_full() {
            let kind = RejectionKind::Overloaded;
            let message = QUEUE_FULL.to_owned();
            return self.send(id, Event::Rejected { kind, message });
        }
        let drafts = u32::try_from(self.config.draft_tokens).unwrap_or(u32::MAX);
        let listing = self.kv.lists_asked();
        let request = Request::new(input, self.epoch, Instant::now(), window, drafts, listing);
        let at = if request.resumes() {
            self.waiting
                .iter()
                .position(|queued| !self.requests.get(queued).is_some_and(Request::resumes))
                .unwrap_or(self.waiting.len())
        } else {
            self.waiting.len()
        };
        self.waiting.insert(at, id);
        self.requests.insert(id, request);
    }

    /// Serves `request`, a warm-up request of the engine (SD §3.2 "warm-up").
    pub(crate) fn warm_up(
        &mut self,
        mut request: proto::request::GenerationRequest,
        window: std::num::NonZeroU32,
    ) {
        #[expect(
            clippy::expect_used,
            reason = "the scheduler holds far fewer requests than there are ids"
        )]
        let id = (0..=u64::MAX)
            .map(RequestId)
            .find(|id| !self.requests.contains_key(id) && !self.warm_ups.contains_key(id))
            .expect("an id no held request takes");

        request.request_id = id;
        self.warm_ups.insert(id, None);
        self.arrive(request.into(), window);
        if !self.requests.contains_key(&id) {
            self.warmed(id);
        }
    }

    /// Ends what the scheduler holds of the warm-up request `id`, once it is forgotten.
    pub(super) fn warmed(&mut self, id: RequestId) {
        let Some(deferred) = self.warm_ups.remove(&id) else {
            return;
        };
        if let Some(Deferred {
            input,
            window,
            ended,
        }) = deferred
        {
            self.arrive(input, window);
            if let Some(reason) = ended {
                self.cancel(id, reason);
            }
        }
    }

    /// Whether the waiting queue is at the bound the step values state.
    fn queue_full(&self) -> bool {
        self.budget
            .queued
            .is_some_and(|bound| self.waiting.len() >= bound)
    }

    /// Checks a request against the deployment before it is queued (SD §3.2, §7.2).
    pub(super) fn validate(&self, input: &proto::request::Request) -> Result<(), String> {
        let request = match input {
            proto::request::Request::Generation(request) => request,
            proto::request::Request::Diffusion(video) => return self.validate_video(video),
        };

        if !self.groups.iter().any(super::WorkerGroup::has_kv_cache) {
            return Err("generation request requires worker KV resources".to_owned());
        }
        if let Err(error) = request.validate() {
            return Err(format!("invalid generation request: {error:?}"));
        }
        let encoders = || {
            request
                .multimodal_inputs
                .images
                .iter()
                .flat_map(|image| &image.encoders)
        };
        if encoders().any(|input| input.num_cache_tokens.is_none()) {
            return Err(
                "an input image's encoder states no exact KV length, which the prefill that \
                 writes its block states"
                    .to_owned(),
            );
        }

        let vision = || {
            encoders()
                .filter(|input| input.encoder == ImageEncoder::Vision)
                .filter_map(|input| input.num_cache_tokens)
        };
        let blocks: usize = vision().map(|tokens| tokens as usize).sum();
        let context = request.prompt_token_ids.len().saturating_add(blocks);
        let budget = self.config.max_num_batched_tokens;
        if blocks > 0 && context > budget {
            return Err(format!(
                "a {context}-token context, whose {blocks} tokens of input image vision block \
                 are written whole by one context prefill, exceeds the {budget}-token step budget"
            ));
        }

        let feature_bytes = self
            .groups
            .iter()
            .filter(|group| group.serves(Phase::VisionEncode))
            .map(|group| u64::from(group.feature_bytes()))
            .max()
            .filter(|&bytes| bytes > 0);
        if let Some(feature_bytes) = feature_bytes {
            let largest = vision().max().unwrap_or(0);
            let bytes = u64::from(largest).saturating_mul(feature_bytes);
            let held = self.limits.max_vision_feature_bytes;
            if bytes > held {
                return Err(format!(
                    "an input image's vision block of {largest} tokens takes {bytes} bytes of \
                     features, beyond the {held} bytes one encoding holds"
                ));
            }
        }

        if let Err(feature) = self.limits.covers(request.required_features()) {
            return Err(format!(
                "generation request requires worker feature `{feature}`, but the worker does \
                 not support it"
            ));
        }
        request
            .validate_resources(&self.limits)
            .map_err(|error| format!("invalid generation resource requirements: {error}"))
    }

    /// Checks a video request against the deployment (SD §7.2 "Validation of a video request").
    pub(super) fn validate_video(&self, video: &DiffusionRequest) -> Result<(), String> {
        video.validate().map_err(|error| error.to_string())?;
        let served = |phase: Phase| self.groups.iter().any(|group| group.serves(phase));

        let produces = [
            Phase::TextEncode,
            Phase::LatentPrepare,
            Phase::VideoDecode,
            Phase::AudioDecode,
            Phase::VideoEncode,
            Phase::AudioEncode,
            Phase::Mux,
        ];
        if !produces.into_iter().all(served) {
            return Err("worker does not provide the video media stages".to_owned());
        }
        let denoisers = || {
            self.groups
                .iter()
                .filter(|group| group.serves(Phase::Denoise) && group.denoise_steps() > 0)
        };
        if denoisers().next().is_none() {
            return Err("worker reports no video denoiser".to_owned());
        }

        if !video.conditions.is_empty() && !served(Phase::MediaRead) {
            return Err("the deployment's denoiser takes no conditions".to_owned());
        }

        let extents = [
            (
                "condition pixels",
                condition_total(video, |condition| condition.pixel_bytes / 3),
            ),
            (
                "condition samples",
                condition_total(video, |condition| condition.audio_samples),
            ),
            (
                "vision patches",
                condition_total(video, |condition| condition.vision_patches),
            ),
        ];
        if let Some((quantity, _)) = extents
            .into_iter()
            .find(|(_, extent)| u32::try_from(*extent).is_err())
        {
            return Err(format!(
                "the request's {quantity} exceed the protocol's extents"
            ));
        }

        if !denoisers().any(|group| group.captured_media(video).is_some()) {
            let sampling = &video.sampling;
            return Err(format!(
                "loaded media stages cannot hold the request: no captured denoising shape holds \
                 {} frames at {}x{} with {} prompt rows and {} condition rows",
                sampling.num_frames,
                sampling.width,
                sampling.height,
                video.prompt_token_ids.len(),
                sampling.condition_rows
            ));
        }
        Ok(())
    }
}

/// Admission settlement, requests asked, event emission, and request termination (SD §3.5–§3.8).
impl Scheduler {
    /// Submits `request`, one of request `id`'s admission, counting its response in `pending`.
    pub(super) fn ask(&mut self, id: RequestId, request: runtime::Request) {
        for (region, units) in self.taken(&request) {
            self.kv.take(region, units);
        }
        if let runtime::Request::Prefetch { .. } = request {
            self.prefetches.push((id, request.clone()));
        }
        if self.submit(request)
            && let Some(row) = self.requests.get_mut(&id)
        {
            row.note_request_asked();
        }
    }

    /// One more response of an admission arrived. At the last, the request is admitted if settled.
    pub(super) fn response_arrived(&mut self, id: RequestId) {
        let done = self
            .requests
            .get_mut(&id)
            .is_some_and(Request::note_response_arrived);
        if !done {
            return;
        }
        let settled = self
            .requests
            .get(&id)
            .is_some_and(|row| kv::settled(row, &self.groups, &self.budget));
        if settled {
            self.admitted(id);
        }
    }

    /// The last response of an admission arrived and its entries hold what its first call needs.
    pub(super) fn admitted(&mut self, id: RequestId) {
        let now = Instant::now();
        let drafted = self
            .requests
            .get(&id)
            .map_or(0, |request| kv::draft_tokens(request, &self.groups));
        let Some(request) = self.requests.get_mut(&id) else {
            return;
        };
        request.admit(drafted, now);
        let trace = request.trace();
        if trace != 0 {
            service::span::end(service::span::Stage::Admit, trace);
        }
        let arrival = request.arrival();
        tracing::debug!(
            target: STEPS,
            step = self.step,
            request = id.0,
            waited_us = now.saturating_duration_since(arrival).as_micros(),
            "an admission ended: the request runs"
        );
        let queued_at = unix_secs(arrival);
        let cached_tokens = request.num_cached_tokens() as usize;
        self.waiting.retain(|waiting| *waiting != id);
        self.running.push(id);

        self.count_admitted(id, now);
        self.send(
            id,
            Event::Scheduled {
                queued_at,
                scheduled_at: unix_secs(now),
                cached_tokens,
            },
        );
    }

    /// Ends a request with `terminal`, once: it leaves the queues, and its terminal and blocks
    /// are given up as soon as each may be (`release`).
    pub(super) fn finish(&mut self, id: RequestId, terminal: Event) {
        let marked = self
            .requests
            .get_mut(&id)
            .is_some_and(|request| request.mark_finished(terminal));
        if !marked {
            return;
        }
        self.waiting.retain(|waiting| *waiting != id);
        self.running.retain(|running| *running != id);
        self.release(id);
    }

    /// Sends a finished request's terminal event and frees what it holds, each as soon as it may.
    pub(super) fn release(&mut self, id: RequestId) {
        let Some(request) = self.requests.get(&id) else {
            return;
        };
        let idle = request.idle();

        if idle
            && request.stores_trajectory()
            && let Some(save) = self.save_of(request)
        {
            if !self.saving(&save) {
                self.submit(save);
            }
            return;
        }

        let eos = self.eos_of(request);
        if request.terminal_held(idle, &eos) {
            return;
        }

        if idle {
            self.free(id);
        }
        if let Some(event) = self.requests.get_mut(&id).and_then(Request::take_terminal) {
            self.send(id, event);
        }
        if idle {
            self.forget(id);
        }
    }

    /// Gives up everything a request holds, once no call of it is in flight (SD §3.7).
    pub(super) fn free(&mut self, id: RequestId) {
        let migrates = self.requests.get(&id).is_some_and(Request::is_migrating);
        if migrates {
            self.commit_tails(id);
        }
        self.detach(id);
    }

    /// Gives up the pins `cache` counts for request `id` and submits each owner's `Detach`.
    fn detach(&mut self, id: RequestId) {
        let Some(request) = self.requests.get(&id) else {
            return;
        };
        let keys = request.held_keys();
        let owners = request.attached_owners();

        self.unpin(id, &keys);
        for owner in owners {
            self.submit(runtime::Request::Detach {
                owner,
                after: Vec::new(),
            });
        }
    }

    /// Ends a preempted video request that saved its trajectory.
    pub(super) fn saved(&mut self, id: RequestId, stored: bool) {
        let Some(request) = self.requests.get_mut(&id) else {
            return;
        };
        request.record_saved_trajectory(stored);

        self.free(id);
        if let Some(event) = self.requests.get_mut(&id).and_then(Request::take_terminal) {
            self.send(id, event);
        }
        self.forget(id);
    }

    /// Ends a request on the daemon's word (SD §3.8).
    pub(super) fn cancel(&mut self, id: RequestId, reason: FinishReason) {
        let Some(status) = self.requests.get(&id).map(Request::status) else {
            return;
        };
        if status != RequestStatus::Finished {
            return self.finish(id, self.finished(id, reason, None));
        }

        if reason == FinishReason::Stop
            && self
                .requests
                .get_mut(&id)
                .is_some_and(Request::upgrade_stop_terminal)
        {
            self.release(id);
        }
    }

    /// Sends a request's event to the daemon, one event of its consumer's credit.
    pub(super) fn send(&mut self, id: RequestId, event: Event) {
        if self.warm_ups.contains_key(&id) {
            return;
        }
        if let Some(request) = self.requests.get_mut(&id) {
            request.consume_event_credit();
        }
        match &mut self.outbox {
            Some(events) => events.push((id, event)),
            None => {
                let _ = self.output.send(Output::Events(vec![(id, event)]));
            }
        }
    }

    /// The `Finished` event of request `id` for `reason` (SD §2.2 usage).
    pub(super) fn finished(
        &self,
        id: RequestId,
        reason: FinishReason,
        stop_reason: Option<StopReason>,
    ) -> Event {
        let (prompt_tokens, completion_tokens) = self
            .requests
            .get(&id)
            .map_or((0, 0), |request| request.usage_tokens());
        Event::Finished {
            reason,
            stop_reason,
            prompt_tokens,
            completion_tokens,
        }
    }

    /// Returns an admission to the waiting queue at its place (SD §3.5 `Full`, §3.6).
    pub(super) fn requeue(&mut self, id: RequestId) {
        self.detach(id);
        self.leave_groups(id);

        if let Some(request) = self.requests.get_mut(&id) {
            request.reset_for_requeue();
        }
    }

    /// Takes a request out of the scheduler: off every group it is placed on, and out of `owners`.
    fn forget(&mut self, id: RequestId) {
        self.leave_groups(id);
        if let Some(request) = self.requests.remove(&id) {
            for owner in request.attached_owners() {
                self.owners.remove(&owner);
            }
        }
        self.waiting.retain(|waiting| *waiting != id);
        self.running.retain(|running| *running != id);
        self.warmed(id);
    }

    /// Takes a request off each group it is placed on, once per group.
    fn leave_groups(&mut self, id: RequestId) {
        let Some(request) = self.requests.get(&id) else {
            return;
        };
        let placed = request.placed_groups();
        for group in placed {
            if let Some(index) = self.groups.iter().position(|entry| entry.id() == group) {
                let held = request.held_stages_on(&self.groups[index]);
                self.groups[index].leave(&held);
            }
        }
    }

    /// The `Save` of a preempted video request's trajectory at its committed step.
    fn save_of(&self, request: &Request) -> Option<runtime::Request> {
        Some(runtime::Request::Save {
            owner: request.owner_on(Phase::Denoise)?,
            key: request.trajectory_key(self.kv.latent_seed())?,
            units: self.kv.trajectory_units(request, &self.groups)?,
        })
    }

    /// The end-of-sequence tokens the workers of `group` state.
    pub(super) fn eos_on(&self, group: GroupId) -> Vec<u32> {
        self.group(group)
            .map(|group| group.eos_token_ids().to_vec())
            .unwrap_or_default()
    }

    /// The end-of-sequence tokens of the group that decodes `request`, or that prefilled it.
    pub(super) fn eos_of(&self, request: &Request) -> Vec<u32> {
        let placed = request
            .placement_of(Phase::Decode)
            .or_else(|| request.placement_of(Phase::Prefill));
        match placed {
            Some(group) => self.eos_on(group),
            None => Vec::new(),
        }
    }

    /// The units of `region` (an index) the entries of `request`'s tables of fixed-size blocks
    /// hold there.
    pub(super) fn units_held(&self, request: &Request, region: usize) -> u32 {
        let mut held = 0u32;
        let owners = request.attached_owners();
        for index in 0..request.block_table_count() {
            let Some(blocks) = request.block_table(index) else {
                continue;
            };
            let Ok(class) = u8::try_from(index) else {
                continue;
            };
            let there = owners
                .iter()
                .filter_map(|&owner| self.class_regions(owner, class))
                .any(|regions| regions.contains(&region));
            if there {
                let each = self.kv.block_units(class, 0).unwrap_or(0);
                let entries = blocks.end.saturating_sub(blocks.first);
                held = held.saturating_add(entries.saturating_mul(each));
                if self.state_class(request) == Some(class) {
                    held = held.saturating_add(request.live().saturating_mul(each));
                }
            }
        }
        held
    }

    /// The class of the state group of `request`'s model, when it keeps a recurrent state.
    fn state_class(&self, request: &Request) -> Option<u8> {
        let (class, _, _) = kv::state_shape(request, &self.groups)?;
        u8::try_from(class).ok()
    }

    /// Whether what was on its way back to `region` at a request's shortage is still on its way.
    pub(super) fn returning(&self, region: usize, awaited: &[runtime::Request]) -> bool {
        if awaited.is_empty() {
            return false;
        }
        let now = self.given_back(region);
        awaited.iter().any(|request| now.contains(request))
    }

    /// What is on its way back to `region` (an index) now: every `Release`, `Detach` and `Evict`
    /// whose units lie there, plus unfinished `Detach`es of finished requests still holding units.
    pub(super) fn given_back(&self, region: usize) -> Vec<runtime::Request> {
        let unstamped = |request: &runtime::Request| match request {
            runtime::Request::Release {
                owner,
                class,
                at,
                count,
                ..
            } => Some(runtime::Request::Release {
                owner: *owner,
                class: *class,
                at: *at,
                count: *count,
                after: Vec::new(),
            }),
            runtime::Request::Detach { owner, .. } => Some(runtime::Request::Detach {
                owner: *owner,
                after: Vec::new(),
            }),
            runtime::Request::Evict { keys } => {
                Some(runtime::Request::Evict { keys: keys.clone() })
            }
            _ => None,
        };
        let following = self
            .stamping
            .values()
            .flat_map(|(request, _, following)| std::iter::once(request).chain(following));
        let pending = self
            .held
            .iter()
            .chain(following)
            .chain(self.outstanding.values().map(|(_, request, _)| request));
        let mut given: Vec<runtime::Request> = pending
            .filter(|request| self.gives_back_to(request, region))
            .filter_map(unstamped)
            .collect();

        let finished = self.requests.values().filter(|request| {
            request.status() == RequestStatus::Finished && self.units_held(request, region) > 0
        });
        for request in finished {
            for owner in request.attached_owners() {
                let detach = runtime::Request::Detach {
                    owner,
                    after: Vec::new(),
                };
                if !given.contains(&detach) {
                    given.push(detach);
                }
            }
        }
        given
    }

    fn gives_back_to(&self, request: &runtime::Request, region: usize) -> bool {
        match request {
            runtime::Request::Release { owner, class, .. } => self
                .class_regions(*owner, *class)
                .is_none_or(|regions| regions.contains(&region)),
            runtime::Request::Detach { owner, .. } => {
                self.owner_group(*owner).is_none_or(|group| {
                    (0..self.kv.class_count())
                        .any(|class| kv::Kv::class_regions(group, class).contains(&region))
                })
            }
            runtime::Request::Evict { keys } => keys.iter().any(|key| {
                self.kv.class_of(key).is_none_or(|class| {
                    self.groups
                        .iter()
                        .any(|group| kv::Kv::class_regions(group, class).contains(&region))
                })
            }),
            _ => false,
        }
    }
}

/// The `Migratable` a request leaves with for `cause`, naming no stored step.
pub(super) fn migratable(cause: MigrationCause) -> Event {
    Event::Migratable {
        cause,
        denoised_steps: 0,
        stored_layout: Vec::new(),
        lend: None,
    }
}
