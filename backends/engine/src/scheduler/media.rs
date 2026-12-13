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
//!
//! The reports also state where the request's time went. The driver cuts a request's time on
//! the engine at each of its landed calls and at each of its admissions: the interval that ends
//! at a landed call belongs to the call's phase, and the interval that ends at an admission is
//! time the request waited ([`MediaWork::land_call`]). The intervals tile the time from the
//! request's arrival to its last landed call, so whoever sums the reports (a job's record,
//! `proto::request::wire::JobRecord::progress`) states every stage's duration without a clock
//! of its own. A cut costs the driver one read of its clock where it forms the landed call's
//! report, and keeps one instant per request. A schedule's denoising steps overlap in flight,
//! so the step after a landed one runs on the device while that report is formed.

use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::Instant;

use hlse::request::Media;
use proto::request::{
    ArtifactEvent, CachePolicy, Elapsed, Event, GenerationRequest, MediaKind, MediaRequest,
    MultimodalInputs, RejectionKind, RequestId, SamplingParams,
};
use storage::runtime::GroupId;

use super::Scheduler;
use super::entry::Entry;
use crate::batch::MediaRow;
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

/// Outcome of landing one media call row in [`Scheduler::media_landed`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MediaCallOutcome {
    /// The row is not a media row (caller handles it as a token row).
    NotMedia,
    /// Intermediate media call succeeded; advance the request's call plan.
    Continue,
    /// Final media call succeeded and emitted its artifact; end the request cleanly without
    /// committing generated tokens (`RowOutcome::Completed`).
    Completed,
    /// Final media call returned `CallStatus::Ok` without a media artifact; fail the request.
    Failed,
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
        let refusal = if self.control.is_draining() {
            let cause = self
                .lifecycle
                .drain
                .as_ref()
                .map_or(proto::request::MigrationCause::Drain, |drain| drain.cause);
            Some(super::types::migratable(cause))
        } else if let Err(message) = &planned {
            Some(refusal(message.clone()))
        } else if self
            .policy
            .budget
            .queued
            .is_some_and(|bound| self.requests.waiting.len() >= bound)
        {
            Some(Event::Rejected {
                kind: RejectionKind::Overloaded,
                message: "scheduler waiting queue is full".to_owned(),
            })
        } else if self.requests.contains_key(&id) {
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
            self.policy.epoch,
            self.clock.now(),
            window.get(),
            warm_up,
        );
        let arrival = entry.timing.arrival;
        entry.media = Some(Box::new(MediaWork::new(record, conditions, calls, arrival)));
        self.requests.insert(id, entry);
        self.requests.waiting.push_back(id);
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
            if calls.len() >= self.policy.max_len.max(1) {
                return Err(format!(
                    "a media request of more calls than the deployment's longest record, {}",
                    self.policy.max_len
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
        match self
            .requests
            .get(&id)
            .and_then(|entry| entry.media.as_deref())
        {
            Some(work) => work.calls().iter().all(|function| {
                self.exec
                    .functions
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
        let waiting = self.requests.get(&id)?.media.as_ref()?.waiting(view);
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
            .requests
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
        let entry = self.requests.get(&id)?;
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
            self.requests
                .get(&row.request)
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
            let request = row.request;
            let stated = self.requests.get(&request).and_then(|entry| {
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
            kernels: self.policy.generations.kernels(),
            schedule: self.policy.generations.schedule(),
            revision: self.policy.budget.revision,
            copy_budget: self.policy.budget.copy_budget,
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
    /// its phase, the denoising steps landed and the time the call accounts for
    /// ([`MediaWork::land_call`]), and after the request's last call the artifact
    /// the call muxed, returning [`MediaCallOutcome::Completed`] so the serving machine ends the
    /// request cleanly without generating tokens. If the last call succeeds without producing a
    /// `media_output`, logs an error, records an `Event::Error` terminal, and returns
    /// [`MediaCallOutcome::Failed`]. Returns [`MediaCallOutcome::NotMedia`] for a token request.
    pub(super) fn media_landed(
        &mut self,
        batch: &ScheduleOutput,
        row: usize,
        id: RequestId,
        call: &CallOutput,
    ) -> MediaCallOutcome {
        let Some(media_row) = batch.media.get(row) else {
            return MediaCallOutcome::NotMedia;
        };
        let index = media_row.call as usize;
        let is_last = media_row.call.saturating_add(1) == media_row.calls;
        let now = self.clock.now();
        // A call of a request whose terminal was sent (a drain or cancellation ended it while
        // consecutive denoising steps were in flight) tells its client nothing more.
        let Some(entry) = self
            .requests
            .get_mut(&id)
            .filter(|entry| !entry.delivery.ended)
        else {
            return MediaCallOutcome::Continue;
        };
        let admitted = entry.timing.admitted;
        let Some(work) = entry.media.as_deref_mut() else {
            return MediaCallOutcome::Continue;
        };
        let progress = work.land_call(index, admitted, now);
        self.send_event(id, progress);

        if let Some(output) = &call.media_output {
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
            return if is_last {
                MediaCallOutcome::Completed
            } else {
                MediaCallOutcome::Continue
            };
        }

        if is_last {
            let message = format!(
                "final media call {}/{} (`{}`) of request {} in batch {} succeeded without \
                 producing a media artifact",
                media_row.call.saturating_add(1),
                media_row.calls,
                batch.function,
                id.0,
                batch.id.0
            );
            tracing::error!(
                request = id.0,
                batch = batch.id.0,
                function = %batch.function,
                call = media_row.call,
                calls = media_row.calls,
                "{message}"
            );
            if let Some(entry) = self.requests.get_mut(&id) {
                entry
                    .delivery
                    .terminal
                    .get_or_insert(Event::Error { message });
            }
            return MediaCallOutcome::Failed;
        }

        MediaCallOutcome::Continue
    }
}

/// The phases a media request's client hears (`Event::MediaProgress`): its calls before its
/// schedule's denoising steps, the steps, and the calls after them.
const PREPARING: &str = "preparing";
const DENOISING: &str = "denoising";
const DECODING: &str = "decoding";

/// What the driver keeps of a media request beside its entry.
pub(super) struct MediaWork {
    /// The request's record, which every call and every `next` reads.
    record: Arc<Media>,
    /// The containers of its conditions, in condition order, which its ranks decode as each
    /// condition states (`hlse::request::Condition::decode`) when its first call runs there.
    conditions: Vec<Arc<proto::MappedMedia>>,
    /// The number of each call's function in the function table, in order: the request's
    /// prompt as the machine records it.
    calls: Vec<u32>,
    /// The function of the schedule's denoising steps: the function the plan calls
    /// `record.steps` times in a row and nowhere else; `None` when no such run is found.
    steps: Option<u32>,
    /// The denoising steps that landed.
    landed: u32,
    /// The instant up to which the request's reports account for its time: its arrival, then
    /// the landing of its last reported call.
    reported: Instant,
    /// Whether the call the model named last may run while its predecessor is in flight: the
    /// model stated more than one consecutive call of its function.
    overlaps: bool,
}

impl MediaWork {
    /// Constructs a media request's execution state from its record, condition containers, and
    /// planned function sequence, for a request that arrived at `arrival`.
    pub(super) fn new(
        record: Arc<Media>,
        conditions: Vec<Arc<proto::MappedMedia>>,
        calls: Vec<u32>,
        arrival: Instant,
    ) -> Self {
        let steps = steps_function(&calls, record.steps);
        Self {
            record,
            conditions,
            calls,
            steps,
            landed: 0,
            reported: arrival,
            overlaps: false,
        }
    }

    /// The planned function numbers in call order.
    pub(super) fn calls(&self) -> &[u32] {
        &self.calls
    }

    /// Builds the package `Waiting` query for this media request over `view`.
    pub(super) fn waiting(&self, view: RequestView) -> Waiting {
        let count = |value: usize| u32::try_from(value).unwrap_or(u32::MAX);
        let issued = view.computed.saturating_add(view.in_flight);
        Waiting {
            prompt: count(view.prompt),
            generated: count(view.generated),
            computed: count(view.computed),
            in_flight: count(view.in_flight),
            uncomputed: count(view.prompt.saturating_sub(issued)),
            media: Some(Arc::clone(&self.record)),
        }
    }

    /// Builds a `MediaRow` for call `base` of `request` on `slot`.
    pub(super) fn row(&self, request: RequestId, slot: u32, base: usize) -> Option<MediaRow> {
        Some(MediaRow {
            request,
            slot,
            conditioning: Vec::new(),
            // The containers ride the request's first call alone: each rank of the group
            // decodes them there and holds what it decoded until the slot is cleared.
            media: match base {
                0 => self.conditions.clone(),
                _ => Vec::new(),
            },
            step: 0,
            steps: 0,
            seed: self.record.seed,
            width: self.record.width,
            height: self.record.height,
            frames: self.record.frames,
            rounds: 0,
            unit: 0,
            rank: None,
            results: Vec::new(),
            reads: 0,
            record: Some(Arc::clone(&self.record)),
            call: u32::try_from(base).ok()?,
            calls: u32::try_from(self.calls.len()).ok()?,
        })
    }

    /// Whether the next call may overlap an in-flight predecessor.
    pub(super) fn overlaps(&self) -> bool {
        self.overlaps
    }

    /// Records whether the next call may overlap an in-flight predecessor.
    pub(super) fn set_overlaps(&mut self, overlaps: bool) {
        self.overlaps = overlaps;
    }

    /// Records that the call at `index` landed at `now` and returns its report
    /// (`Event::MediaProgress`): the call's phase, the denoising steps landed, and the
    /// request's time since its previous report (since its arrival, for its first).
    ///
    /// `admitted` is the request's last admission. When it came after the previous report, the
    /// request waited until it and spent the rest of the interval in the call's phase;
    /// otherwise the whole interval is the phase's. Consecutive calls that overlap in flight
    /// land in order, so each one's interval starts where its predecessor landed.
    pub(super) fn land_call(
        &mut self,
        index: usize,
        admitted: Option<Instant>,
        now: Instant,
    ) -> Event {
        if self.steps.is_some() && self.calls.get(index).copied() == self.steps {
            self.landed = self.landed.saturating_add(1).min(self.record.steps);
        }

        let since = self.reported;
        let computing = admitted.map_or(since, |admitted| admitted.max(since));
        self.reported = now;

        Event::MediaProgress {
            phase: self.phase(index).to_owned(),
            completed_steps: self.landed,
            elapsed: Some(Elapsed {
                queued_s: computing.saturating_duration_since(since).as_secs_f64(),
                phase_s: now.saturating_duration_since(computing).as_secs_f64(),
            }),
        }
    }

    /// The phase of a request whose call at `index` landed.
    fn phase(&self, index: usize) -> &'static str {
        let Some(steps) = self.steps else {
            return PREPARING;
        };
        let first = self.calls.iter().position(|call| *call == steps);
        match first {
            Some(first) if index < first => PREPARING,
            _ if self.calls.get(index) == Some(&steps) => DENOISING,
            _ => DECODING,
        }
    }
}

/// The function of `calls` called `steps` times in a row and nowhere else: the schedule's
/// denoising steps, one call of the network each (`hlse::request::Media::steps`).
fn steps_function(calls: &[u32], steps: u32) -> Option<u32> {
    if steps == 0 {
        return None;
    }
    let mut start = 0;
    while start < calls.len() {
        let function = calls[start];
        let run = calls[start..]
            .iter()
            .take_while(|call| **call == function)
            .count();
        let everywhere = calls.iter().filter(|call| **call == function).count();
        if run == steps as usize && everywhere == run {
            return Some(function);
        }
        start += run;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The schedule's denoising steps are the function called that many times in a row and
    /// nowhere else; a run of another length, or one whose function the plan calls elsewhere
    /// too, is not.
    #[test]
    fn the_denoising_steps_are_the_one_run_of_the_schedule_s_length() {
        // encode, noise, start, condition, 4 × denoise, decode_audio, 2 × (gather, decode, splice).
        let calls = [0, 1, 2, 3, 4, 4, 4, 4, 5, 6, 7, 8, 6, 7, 8];
        assert_eq!(steps_function(&calls, 4), Some(4));
        assert_eq!(steps_function(&calls, 3), None);
        // A function called once in a row but again later is no schedule of one step.
        assert_eq!(steps_function(&calls, 1), Some(0));
        assert_eq!(steps_function(&[0, 1, 0], 1), Some(1));
        assert_eq!(steps_function(&calls, 0), None);
    }

    /// A request's phase is `preparing` before its first denoising step, `denoising` at its
    /// steps and `decoding` after them.
    #[test]
    fn a_request_s_phase_follows_its_denoising_steps() {
        let work = MediaWork {
            record: Arc::new(Media::default()),
            conditions: Vec::new(),
            calls: vec![0, 1, 4, 4, 5, 6],
            steps: Some(4),
            landed: 0,
            reported: Instant::now(),
            overlaps: false,
        };
        let phases: Vec<&str> = (0..6).map(|index| work.phase(index)).collect();
        assert_eq!(
            phases,
            [
                PREPARING, PREPARING, DENOISING, DENOISING, DECODING, DECODING
            ]
        );
    }
}
