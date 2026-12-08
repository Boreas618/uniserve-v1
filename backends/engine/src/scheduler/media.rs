//! The driver's media path: a media request (`proto::request::Request::Media`, a video request
//! a model's processor lowered) served through the same serving machine as a token request.
//!
//! A media request's calls are its positions. At its arrival the driver asks the model's `next`
//! for every call of the request's record in turn (its plan), and states the request to the
//! machine as a record whose prompt is its calls, one position each, each position's token the
//! number of its call's function in the driver's function table, generating nothing past it
//! ([`MediaWork`], [`Scheduler::arrive_media`]):
//!
//! | Machine | A media request |
//! | --- | --- |
//! | Prompt positions | its calls |
//! | `Next` | the model's `next` over its record, one call a step |
//! | `Launch` row | one call: a batch of the call's function, a media row stating the record and the call's index ([`Scheduler::media_batch`]) |
//! | Overwritten contexts | its latents' live pages, which every call reads and writes |
//! | Commits, snapshots | none: it reads no cached block and writes none |
//!
//! A media request maps no snapshot and publishes nothing: its content contexts (its prompt's
//! features, its conditioning) live in the buffers of the ranks that compute it
//! (`crate::runner::media`), which a snapshot of its latents alone would not restore. A
//! preempted, drained or migrated media request therefore computes its calls again from its
//! first, each call a deterministic function of the request's record, so it produces the same
//! video as one that ran through. Continuing mid-trajectory needs the content-keyed rows in the
//! buffer pool, which the token path's encoder outputs need too.
//!
//! Its calls run on its home group, a group that serves every function of its plan. A call may
//! run while its predecessor is in flight only when the model's `next` states consecutive calls
//! of one function (a schedule's denoising steps, which one stream orders); any other call waits
//! for its predecessor to land.
//!
//! After each landed call the request's client hears its phase and the denoising steps landed
//! (`Event::MediaProgress`), and after its last call the artifact its rank muxed
//! (`Event::Artifact`) and its end (`Event::Finished` with `Completed`).

use std::num::NonZeroU32;
use std::sync::Arc;

use hlse::request::Media;
use proto::request::{
    ArtifactEvent, CachePolicy, Event, FinishReason, GenerationRequest, MediaKind, MediaRequest,
    MultimodalInputs, RejectionKind, RequestId, SamplingParams,
};
use storage::runtime::GroupId;

use super::Scheduler;
use super::entry::{Entry, MediaWork};
use crate::batch::{BatchExtent, BatchId, CallOutput, Columns, ScheduleOutput, Shape, StepMode};
use crate::package::Waiting;
use hlse_core::serving::{LaunchRow, RequestView};

/// The record of `request` as the machine and the rest of the driver read a request: a
/// generation of nothing whose prompt is the request's calls, `calls`, which reads no cached
/// block and writes none (module documentation), under the request's isolation key and with
/// the continuation the daemon stated.
fn generation_view(request: &MediaRequest, calls: &[u32]) -> GenerationRequest {
    GenerationRequest {
        request_id: request.request_id,
        trace: request.trace,
        prompt_token_ids: calls.to_vec(),
        multimodal_inputs: MultimodalInputs::default(),
        sampling: SamplingParams::default(),
        max_und_tokens: 0,
        priority: request.priority,
        cache: CachePolicy {
            read: false,
            write: false,
            ..request.cache.clone()
        },
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: None,
        extras: Default::default(),
    }
}

impl Scheduler {
    /// Queues `request`, a media request under the event window `window`, or refuses it as
    /// [`Scheduler::arrive`] refuses a token request: one the deployment cannot serve as
    /// invalid ([`Scheduler::media_plan`]), one that arrives while a drain runs as migratable,
    /// one past the waiting queue's bound as overloaded.
    pub(super) fn arrive_media(
        &mut self,
        request: MediaRequest,
        window: NonZeroU32,
        warm_up: bool,
        conditions: Vec<Arc<proto::MappedMedia>>,
    ) {
        let id = request.request_id;
        let refusal = |message: String| Event::Rejected {
            kind: RejectionKind::Invalid,
            message,
        };
        let planned = match conditions.len() == request.media.conditions.len() {
            true => self.media_plan(&request),
            false => Err(format!(
                "a media request of {} conditions came with {} containers",
                request.media.conditions.len(),
                conditions.len()
            )),
        };
        let refusal = if let Some(drain) = &self.draining {
            Some(super::types::migratable(drain.cause))
        } else if let Err(message) = &planned {
            Some(refusal(message.clone()))
        } else if self
            .budget
            .queued
            .is_some_and(|bound| self.waiting.len() >= bound)
        {
            Some(Event::Rejected {
                kind: RejectionKind::Overloaded,
                message: "scheduler waiting queue is full".to_owned(),
            })
        } else if self.cache.contains_key(&id) {
            Some(refusal(format!("request {} is served already", id.0)))
        } else {
            None
        };
        let (Ok((record, calls)), None) = (planned, refusal.clone()) else {
            if let Some(refusal) = refusal
                && !warm_up
            {
                self.send_unheld(id, refusal);
            }
            return;
        };

        let mut entry = Entry::new(
            generation_view(&request, &calls),
            self.epoch,
            self.clock.now(),
            window.get(),
            warm_up,
        );
        entry.media = Some(Box::new(MediaWork::new(record, conditions, calls)));
        self.cache.insert(id, entry);
        self.waiting.push_back(id);
    }

    /// The record of `request` and the number of each of its calls' functions in the function
    /// table: what the model's `next` names for its record at each issued count, until it names
    /// none.
    ///
    /// # Errors
    ///
    /// A record the model plans no call of, a plan longer than the deployment's longest record, a
    /// model that faults, or a plan no group serves every function of.
    fn media_plan(&mut self, request: &MediaRequest) -> Result<(Arc<Media>, Vec<u32>), String> {
        let record = Arc::new(request.media.clone());
        let mut calls = Vec::new();
        loop {
            let computed = u32::try_from(calls.len()).unwrap_or(u32::MAX);
            let waiting = Waiting {
                prompt: computed,
                generated: 0,
                computed,
                in_flight: 0,
                uncomputed: 1,
                media: Some(Arc::clone(&record)),
            };
            match self.schedule.next(waiting, &Default::default()) {
                Some(Ok(Some(forward))) => calls.push(forward.function().to_owned()),
                Some(Ok(None)) => break,
                Some(Err(fault)) => return Err(format!("the model plans no call: {fault:?}")),
                None => return Err("the deployment serves no model of media requests".to_owned()),
            }
            if calls.len() >= self.max_len.max(1) {
                return Err(format!(
                    "a media request of more calls than the deployment's longest record, {}",
                    self.max_len
                ));
            }
        }
        if calls.is_empty() {
            return Err("the model plans no call of the request".to_owned());
        }
        let served = (0..self.groups.len()).any(|index| {
            calls
                .iter()
                .all(|function| self.groups[index].capacity.serves(function))
        });
        if !served {
            return Err(format!(
                "no worker group serves every function of the request's calls ({})",
                calls.join(", ")
            ));
        }
        let numbers = calls
            .iter()
            .map(|function| self.function_number(function))
            .collect();
        Ok((record, numbers))
    }

    /// Whether group `index` may be request `id`'s home: for a media request, a group that
    /// serves every function of its calls; for a token request, a group that ingests prompts.
    pub(super) fn homes_request(&self, index: usize, id: RequestId) -> bool {
        let group = &self.groups[index];
        match self.cache.get(&id).and_then(|entry| entry.media.as_deref()) {
            Some(work) => work.calls().iter().all(|function| {
                self.functions
                    .get(*function as usize)
                    .is_some_and(|name| group.capacity.serves(name))
            }),
            None => group.capacity.ingest_function().is_some(),
        }
    }

    /// The model's answer about media request `id` over `view`: its next call's function and
    /// one position, a call being one batch; `None` once the model names none. `None` outside
    /// (not `Some`) for a token request.
    pub(super) fn media_forward(
        &mut self,
        id: RequestId,
        view: RequestView,
    ) -> Option<Option<(u32, u32)>> {
        let waiting = self.cache.get(&id)?.media.as_ref()?.waiting(view);
        let forward = match self.schedule.next(waiting, &Default::default()) {
            Some(Ok(Some(forward))) => forward,
            Some(Ok(None)) | None => return Some(None),
            Some(Err(fault)) => {
                self.schedule_failed(fault);
                return Some(None);
            }
        };
        let function = self.function_number(forward.function());
        if let Some(work) = self
            .cache
            .get_mut(&id)
            .and_then(|entry| entry.media.as_deref_mut())
        {
            work.set_overlaps(forward.positions() > 1);
        }
        Some(Some((function, 1)))
    }

    /// Whether the answer about media request `id` over `view` waits: while a call of it is in
    /// flight and the model did not state its next call may run beside it, or while its
    /// consumer's window lacks room for the next call's progress beside its terminal events.
    /// `None` for a token request.
    pub(super) fn media_holds(&self, id: RequestId, view: RequestView) -> Option<bool> {
        let entry = self.cache.get(&id)?;
        let work = entry.media.as_deref()?;
        let in_flight = u32::try_from(view.in_flight).unwrap_or(u32::MAX);
        Some(
            (view.in_flight > 0 && !work.overlaps())
                || !entry.has_room(in_flight.saturating_add(1)),
        )
    }

    /// The batch of `rows`, a part of a launched step of one function: a media batch when its
    /// rows are media requests' calls ([`Scheduler::media_batch`]), a token batch otherwise.
    pub(super) fn batch_of(
        &mut self,
        id: BatchId,
        group: GroupId,
        function: &str,
        rows: &[LaunchRow],
    ) -> Result<ScheduleOutput, usize> {
        let media = rows.iter().position(|row| {
            self.cache
                .get(&RequestId(row.request))
                .is_some_and(|entry| entry.media.is_some())
        });
        match media {
            Some(_) => self.media_batch(id, group, function, rows),
            None => self.token_batch(id, group, function, rows),
        }
    }

    /// The media batch of `rows`, calls of `function` of media requests: a host-mode batch of a
    /// row each, stating the request's slot, its record, the call's index (the row's first
    /// position) and the request's calls. `Err` with the position of a row that cannot be
    /// stated (a token request's, or one whose owner holds no slot).
    pub(super) fn media_batch(
        &mut self,
        id: BatchId,
        group: GroupId,
        function: &str,
        rows: &[LaunchRow],
    ) -> Result<ScheduleOutput, usize> {
        let function: std::borrow::Cow<'static, str> = function.to_owned().into();
        let mut media = Vec::with_capacity(rows.len());
        let mut requests = Vec::with_capacity(rows.len());
        for (position, row) in rows.iter().enumerate() {
            let request = RequestId(row.request);
            let stated = self.cache.get(&request).and_then(|entry| {
                let work = entry.media.as_deref()?;
                let (owner, _) = entry.owner?;
                let slot = self.pair.slot_of(owner)?;
                work.row(request, slot, row.base)
            });
            let Some(row) = stated else {
                return Err(position);
            };
            requests.push(request);
            media.push(row);
        }

        let rows = u32::try_from(media.len()).map_err(|_| 0usize)?;
        let batch = ScheduleOutput {
            id,
            group,
            function: function.clone(),
            kernels: self.generations.kernels(),
            schedule: self.generations.schedule(),
            revision: self.budget.revision,
            copy_budget: self.budget.copy_budget,
            shape: Shape {
                function,
                mode: StepMode::HOST,
                rows,
                tokens: 0,
                extent: BatchExtent::None,
            },
            requests,
            columns: Columns::default(),
            media,
            new_slots: Vec::new(),
        };
        batch.check().map_err(|_| 0usize)?;
        Ok(batch)
    }

    /// What a landed call of request `id`, the media row at `row` of `batch`, tells its client:
    /// its phase and the denoising steps landed, and after the request's last call the artifact
    /// the call muxed, which then ends the request as completed. Nothing for a token request.
    pub(super) fn media_landed(
        &mut self,
        batch: &ScheduleOutput,
        row: usize,
        id: RequestId,
        call: &CallOutput,
    ) {
        let Some(media_row) = batch.media.get(row) else {
            return;
        };
        let index = media_row.call as usize;
        // A call of a request whose terminal was sent (a drain ended it while consecutive
        // denoising steps were in flight) tells its client nothing more.
        let Some(work) = self
            .cache
            .get_mut(&id)
            .filter(|entry| !entry.ended)
            .and_then(|entry| entry.media.as_deref_mut())
        else {
            return;
        };
        let (phase, completed_steps) = work.land_call(index);
        let progress = Event::MediaProgress {
            phase: phase.to_owned(),
            completed_steps,
        };
        self.send_event(id, progress);

        let Some(output) = &call.media_output else {
            return;
        };
        let media_kind = match output.content_type.split('/').next() {
            Some("image") => MediaKind::Image,
            Some("audio") => MediaKind::Audio,
            _ => MediaKind::Video,
        };
        self.send_event(
            id,
            Event::Artifact(ArtifactEvent {
                media_kind,
                content_type: output.content_type.clone(),
                media: Arc::<proto::MappedMedia>::clone(&output.media),
            }),
        );
        if let Some(entry) = self.cache.get_mut(&id) {
            entry.terminal = Some(Event::Finished {
                reason: FinishReason::Completed,
                stop_reason: None,
                prompt_tokens: 0,
                completion_tokens: 0,
            });
        }
    }
}
