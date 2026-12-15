//! Requests and their event streams: the submission of each request to a scheduler, the
//! commands for one request, the events each admitted request produces and their journal, and
//! warm-up requests when a cold start first opens admission.
//!
//! A submitted request is refused at once with a `Rejected` event while the engine serves nothing
//! yet or nothing more. One that finds the engine draining, or parked after its drain, was routed
//! here before the daemon read the drain, and the engine hands it back unadmitted as a drain's
//! migration that stored nothing, which the daemon submits where the deployment serves now. While
//! admissions are paused (`Pause`, the operator's `pause_generation`) it waits,
//! with every request that arrived after it, in arrival order, and is submitted when the gate
//! opens. A request that passes goes to the scheduler it names: the leader's routing program
//! chose it among the deployment's replicas, each scheduler being one, so the engine makes no
//! choice of its own. A request that names none, or names no scheduler of this engine (a
//! request resubmitted to another epoch), goes to the scheduler with the fewest requests in
//! flight ([`candidate`]). The engine responds with `Accepted`, naming the scheduler, and hands the
//! request to it as `Message::AddRequest`.
//!
//! Each front numbers its own requests. The engine gives every request it admits an identity of
//! its own, which its schedulers, its caches and a takeover name, and states it in the request's
//! `Accepted`; the request's events and commands carry the identity its front gave it on that
//! front. Two fronts' requests are therefore kept apart however their daemons number them.
//!
//! Each accepted request has a [`RequestStream`]: the front its events go to, the identity they
//! carry there, and the events its consumer has not reported consumed. The scheduler bounds those
//! by the event window the front stated in its welcome (`wire::Welcome::event_window`), which the
//! consumer's `Consumed` reports return as credit, so the journal holds at most the window and
//! the terminal event. A `Takeover` names a request by the engine's identity, moves its stream to
//! the front it arrives on under the identity that front gives it, and replays the events past
//! the position it names; a position older than the journal is refused by name rather than served
//! as a stream with a hole in it. The position a takeover names is what the previous consumer
//! took, so it counts as that consumer's last `Consumed` report: the credit the scheduler holds
//! back does not depend on whether the previous front's own last report arrives before the
//! takeover or after it.
//!
//! A front's streams end with the front's consumer. A hot restart ends every stream of the
//! closing front by a command of its own: the predecessor cancels each stream it does not hand
//! over on its own connection before it closes, and the successor takes each stream it was handed
//! over (cancelling it after the takeover when it cannot go on with it). What remains to the
//! engine are the connections' closes, the ends of a daemon that failed: a front that closes keeps
//! its streams only while a successor it attached (`Attach`), or one it asked for whose dial has
//! not ended, may still take them over; a front that closes with none, or whose successor closes
//! after it, has its remaining streams cancelled, since no consumer reads them any more.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crossbeam_channel::Sender;
use proto::MappedMedia;
use proto::request::wire::{self, from_engine};
use proto::request::{
    ArtifactMedia, CachePolicy, Event, FinishReason, GenerationRequest, MigrationCause,
    RejectionKind, RequestId, SamplingParams,
};

use crate::process::control::EpochLoop;
use crate::process::control::lifecycle::{Admission, Lifecycle};
use crate::scheduler::Message;

/// Request queued at the admission pause gate with its owning front and attached condition media.
pub(in crate::process) type HeldRequest = (usize, wire::Request, Vec<Arc<MappedMedia>>);

/// Admitted request streams, completed-request takeover journals, front-to-engine request id
/// mapping, and admission pause gate owned by [`EpochLoop`].
pub(in crate::process) struct ServingStreams {
    /// The admitted requests' streams, by the engine's identity of each request.
    pub(in crate::process) streams: HashMap<RequestId, RequestStream>,
    /// Completed requests' event journals retained until their consumer reports `Consumed`
    /// through the terminal event (preserving exact replay across a daemon `execve` handoff).
    pub(in crate::process) finished: HashMap<RequestId, RequestStream>,
    /// The engine's identity of each admitted or unconsumed-finished request, by
    /// `(front, front_local_id)`.
    pub(in crate::process) named: HashMap<(usize, RequestId), RequestId>,
    /// Requests whose terminal event carried a standing lend (`Event::Migratable { lend: Some(_) }`),
    /// retained by `(front, front_local_id)` until the scheduler emits [`Output::LendEnded`] so a
    /// late `Cancel`/`Stop`/`Abort` (after `finish_stream` or `consume_finished`) or an abandoned
    /// front can still instruct the scheduler to detach the orphaned lend.
    pub(in crate::process) lent: HashMap<(usize, RequestId), (RequestId, usize)>,
    /// Reverse index of [`Self::lent`] by engine request id for O(1) cleanup on `Output::LendEnded`.
    pub(in crate::process) lent_by_id: HashMap<RequestId, (usize, RequestId)>,
    /// Daemon fronts whose connection closed while a successor may still take their streams
    /// over ([`Self::awaits_takeover`]).
    pub(in crate::process) closed_fronts: HashSet<usize>,
    /// The front each hot restart's successor front was attached from, by the successor's
    /// front, until the successor closes.
    pub(in crate::process) successors: HashMap<usize, usize>,
    /// The attaches each front asked for (`Attach`) whose dial has not ended, by front.
    pub(in crate::process) attaching: HashMap<usize, usize>,
    /// Monotonic engine request id allocator shared with `HandleBytes` span ids.
    pub(in crate::process) next_request: Arc<AtomicU64>,
    /// Requests queued at the pause gate in arrival order.
    pub(in crate::process) held: VecDeque<HeldRequest>,
    pub(in crate::process) paused: bool,
    /// Whether requests carried from another epoch recompute their state (`Promote.recompute`).
    pub(in crate::process) recompute: bool,
    /// Whether a cold start already requested a warm-up through the serving path.
    pub(in crate::process) warmed: bool,
}

impl ServingStreams {
    pub(in crate::process) fn new() -> Self {
        Self {
            streams: HashMap::new(),
            finished: HashMap::new(),
            named: HashMap::new(),
            lent: HashMap::new(),
            lent_by_id: HashMap::new(),
            closed_fronts: HashSet::new(),
            successors: HashMap::new(),
            attaching: HashMap::new(),
            next_request: Arc::new(AtomicU64::new(1)),
            held: VecDeque::new(),
            paused: false,
            recompute: false,
            warmed: false,
        }
    }

    /// Allocates the next unique engine request identity.
    pub(in crate::process) fn allocate_id(&self) -> RequestId {
        RequestId(self.next_request.fetch_add(1, Ordering::Relaxed))
    }

    /// Number of active streams currently bound to `front`.
    pub(in crate::process) fn front_stream_count(&self, front: usize) -> usize {
        self.streams
            .values()
            .filter(|stream| stream.front() == front)
            .count()
    }

    /// Registers a newly admitted request stream and its `(front, local)` lookup entry.
    ///
    /// If the front reused `(front, local)` while an older completed journal for that local id
    /// still lingered in `finished`, immediately reclaims that superseded journal so it cannot
    /// become unreachable.
    pub(in crate::process) fn insert_admitted(
        &mut self,
        engine_id: RequestId,
        front: usize,
        local: RequestId,
        scheduler: usize,
    ) {
        self.streams
            .insert(engine_id, RequestStream::new(front, local, scheduler));
        if let Some(previous) = self.named.insert((front, local), engine_id)
            && previous != engine_id
        {
            self.finished.remove(&previous);
        }
        if let Some((previous, _)) = self.lent.remove(&(front, local)) {
            self.lent_by_id.remove(&previous);
        }
    }

    /// Whether a hot restart's successor may still take `front`'s streams over: one `front`
    /// attached that serves, or an attach `front` asked for whose dial has not ended.
    pub(in crate::process) fn awaits_takeover(&self, front: usize) -> bool {
        self.attaching.get(&front).is_some_and(|&count| count > 0)
            || self
                .successors
                .values()
                .any(|&predecessor| predecessor == front)
    }

    /// Takes every stream, unconsumed finished journal and held request of `front` away, which
    /// no consumer reads any more, and returns the streams' requests with their schedulers,
    /// which the caller cancels.
    pub(in crate::process) fn abandon_front(&mut self, front: usize) -> Vec<(RequestId, usize)> {
        self.closed_fronts.remove(&front);
        self.finished.retain(|_, stream| stream.front() != front);
        self.held.retain(|(held_front, ..)| *held_front != front);
        let abandoned: Vec<(RequestId, RequestId, usize)> = self
            .streams
            .iter()
            .filter(|(_, stream)| stream.front() == front)
            .map(|(&id, stream)| (id, stream.local(), stream.scheduler()))
            .collect();
        for &(id, _, _) in &abandoned {
            self.streams.remove(&id);
        }
        self.named
            .retain(|(named_front, _), _| *named_front != front);
        let abandoned_lent: Vec<((usize, RequestId), (RequestId, usize))> = self
            .lent
            .iter()
            .filter(|&(&(lent_front, _), _)| lent_front == front)
            .map(|(&key, &val)| (key, val))
            .collect();
        for (key, (id, _)) in &abandoned_lent {
            self.lent.remove(key);
            self.lent_by_id.remove(id);
        }
        abandoned
            .into_iter()
            .map(|(id, _, scheduler)| (id, scheduler))
            .chain(abandoned_lent.into_iter().map(|(_, entry)| entry))
            .collect()
    }

    /// Moves a completed stream out of `streams` into `finished` until the consumer acknowledges
    /// all sent events via `Consumed`, or reclaims it immediately if already fully consumed.
    ///
    /// When `lent` is `true` (the terminal was `Event::Migratable { lend: Some(_) }`), also records
    /// `(front, local) -> (id, scheduler)` in [`Self::lent`] so a cancellation arriving after
    /// consumption can still end the standing lend on the scheduler.
    pub(in crate::process) fn finish_stream(
        &mut self,
        id: RequestId,
        front: usize,
        local: RequestId,
        lent: bool,
    ) {
        if let Some(done) = self.streams.remove(&id) {
            if lent {
                if let Some((previous, _)) =
                    self.lent.insert((front, local), (id, done.scheduler()))
                    && previous != id
                {
                    self.lent_by_id.remove(&previous);
                }
                self.lent_by_id.insert(id, (front, local));
            }
            if done.is_fully_consumed() {
                if self.named.get(&(front, local)) == Some(&id) {
                    self.named.remove(&(front, local));
                }
            } else {
                self.finished.insert(id, done);
            }
        }
    }

    /// Removes and returns the `(engine_id, scheduler)` of a completed lent request bound to
    /// `(front, local)`, if its standing lend has not yet ended.
    pub(in crate::process) fn take_lent(
        &mut self,
        front: usize,
        local: RequestId,
    ) -> Option<(RequestId, usize)> {
        let entry = self.lent.remove(&(front, local))?;
        self.lent_by_id.remove(&entry.0);
        Some(entry)
    }

    /// Clears the standing-lend routing entry for `id` once the scheduler reports that the lend
    /// ended (`Output::LendEnded`).
    pub(in crate::process) fn end_lent(&mut self, id: RequestId) {
        if let Some(key) = self.lent_by_id.remove(&id)
            && self.lent.get(&key).is_some_and(|&(stored, _)| stored == id)
        {
            self.lent.remove(&key);
        }
    }

    /// Rebinds a completed lent request's `(front, local)` key when a hot-restart successor daemon
    /// takes over its stream.
    pub(in crate::process) fn rebind_lent(
        &mut self,
        id: RequestId,
        front: usize,
        local: RequestId,
    ) {
        if let Some(old_key) = self.lent_by_id.get(&id).copied()
            && let Some(entry) = self.lent.remove(&old_key)
        {
            if let Some((displaced, _)) = self.lent.insert((front, local), entry)
                && displaced != id
            {
                self.lent_by_id.remove(&displaced);
            }
            self.lent_by_id.insert(id, (front, local));
        }
    }

    /// Advances the consumer cursor of a completed stream and reclaims its replay journal
    /// immediately once every sent event (including the terminal event) has been consumed.
    pub(in crate::process) fn consume_finished(
        &mut self,
        id: RequestId,
        front: usize,
        local: RequestId,
        events: u64,
    ) {
        let reclaimed = self.finished.get_mut(&id).is_some_and(|stream| {
            stream.consume(events);
            stream.is_fully_consumed()
        });
        if reclaimed {
            self.finished.remove(&id);
            if self.named.get(&(front, local)) == Some(&id) {
                self.named.remove(&(front, local));
            }
        }
    }

    /// Drains all active streams and pause-gated requests as `(local_id, front)` pairs for
    /// `MigrationCause::Loss` reporting on failure.
    pub(in crate::process) fn drain_lost(&mut self) -> Vec<(RequestId, usize)> {
        let held = std::mem::take(&mut self.held)
            .into_iter()
            .map(|(front, request, _)| (RequestId(request.id), front));
        self.named.clear();
        self.finished.clear();
        self.lent.clear();
        self.lent_by_id.clear();
        self.closed_fronts.clear();
        self.successors.clear();
        self.attaching.clear();
        let streams = std::mem::take(&mut self.streams)
            .into_values()
            .map(|stream| (stream.local(), stream.front()));
        streams.chain(held).collect()
    }
}

/// The artifact bytes an event travels with, which a replay writes again with it.
type Media = Option<Arc<dyn ArtifactMedia>>;

/// One accepted request's stream: where its events go and what a takeover replays.
pub(crate) struct RequestStream {
    /// The daemon front its events go to: the one that submitted it, until a `Takeover` moves it.
    front: usize,
    /// The identity that front gives the request, which its events carry there.
    local: RequestId,
    /// The scheduler that serves it, which its commands go to.
    scheduler: usize,
    /// The events written for it so far: the position a takeover names and a consumer reports.
    sent: u64,
    /// The units written for it so far ([`EpochLoop::events`]): the number of the unit the
    /// next recorded event belongs to.
    units: u64,
    /// The events past the last position its consumer reported consumed, each at its position,
    /// with the unit it was written in and the artifact bytes it travels with: positions
    /// `sent - kept.len() + 1 ..= sent`.
    kept: VecDeque<(u64, u64, wire::Event, Media)>,
}

impl RequestStream {
    /// A stream of no event yet, written to `front` under the identity `local` it gives the
    /// request, of a request `scheduler` serves.
    pub(crate) fn new(front: usize, local: RequestId, scheduler: usize) -> Self {
        Self {
            front,
            local,
            scheduler,
            sent: 0,
            units: 0,
            kept: VecDeque::new(),
        }
    }

    /// The daemon front this stream currently sends events to.
    pub(crate) fn front(&self) -> usize {
        self.front
    }

    /// The request identity under which the current front addresses this stream.
    pub(crate) fn local(&self) -> RequestId {
        self.local
    }

    /// The scheduler serving this stream's request.
    pub(crate) fn scheduler(&self) -> usize {
        self.scheduler
    }

    /// Moves this stream to `front` under `local` and consumes events up to `from`, returning
    /// the previous `(front, local)` pair, the scheduler index, and the newly consumed credit.
    pub(crate) fn rebind(
        &mut self,
        front: usize,
        local: RequestId,
        from: u64,
    ) -> ((usize, RequestId), usize, u64) {
        let previous = (self.front, self.local);
        self.front = front;
        self.local = local;
        let taken = self.consume(from);
        (previous, self.scheduler, taken)
    }

    /// The position the request's consumer reported it consumed.
    fn consumed(&self) -> u64 {
        self.sent - self.kept.len() as u64
    }

    /// Whether every event sent on this stream has been reported consumed.
    pub(crate) fn is_fully_consumed(&self) -> bool {
        self.kept.is_empty()
    }

    /// Records the next event written for the request, in the unit being written; returns its
    /// position.
    pub(crate) fn record(&mut self, event: wire::Event, media: Media) -> u64 {
        self.sent += 1;
        self.kept.push_back((self.sent, self.units, event, media));
        self.sent
    }

    /// Ends the unit being written: the events recorded next belong to the next one.
    pub(crate) fn seal(&mut self) {
        self.units += 1;
    }

    /// The consumer took `events` of the request's events in all: the ones it took are dropped
    /// from the journal. Returns how many it took since its last report, the credit the
    /// scheduler gets back; a report of no further event returns none.
    pub(crate) fn consume(&mut self, events: u64) -> u64 {
        let taken = events.min(self.sent).saturating_sub(self.consumed());
        self.kept.drain(..taken as usize);
        taken
    }

    /// The events a takeover from position `from` replays: every event past it, in the units
    /// they were written in; or why it is refused, when the events between it and the journal's
    /// oldest were dropped.
    pub(crate) fn replay(&self, from: u64) -> Result<Vec<Vec<(wire::Event, Media)>>, String> {
        let consumed = self.consumed();
        if from < consumed {
            return Err(format!(
                "the request could not be taken over from position {from}: its consumer \
                 reported position {consumed}, and this engine keeps only the {} event(s) after \
                 it",
                self.kept.len()
            ));
        }

        let mut units: Vec<Vec<(wire::Event, Media)>> = Vec::new();
        let mut last = None;
        for (_, unit, event, media) in self.kept.iter().filter(|(position, ..)| *position > from) {
            if last != Some(*unit) {
                units.push(Vec::new());
                last = Some(*unit);
            }
            if let Some(events) = units.last_mut() {
                events.push((event.clone(), media.clone()));
            }
        }
        Ok(units)
    }
}

/// The scheduler a request that names `named` goes to, of schedulers holding `in_flight`
/// requests each: the named one when it is one of them, and otherwise the one with the fewest
/// requests in flight, the lowest index of those; the first when there is none.
pub(crate) fn candidate(named: Option<u32>, in_flight: &[u32]) -> usize {
    if let Some(index) = named.and_then(|named| usize::try_from(named).ok())
        && index < in_flight.len()
    {
        return index;
    }
    in_flight
        .iter()
        .enumerate()
        .min_by_key(|(index, held)| (**held, *index))
        .map_or(0, |(index, _)| index)
}

impl EpochLoop {
    /// Takes the requests of one submission, in order: each waits at the gate while admissions
    /// are paused, and is otherwise admitted ([`Self::admit`]). `media` are the condition media
    /// that came with the submission, request by request in condition order: each video request
    /// takes as many as it states conditions.
    pub(in crate::process) fn submit(
        &mut self,
        front: usize,
        submit: wire::Submit,
        media: Vec<Arc<MappedMedia>>,
    ) {
        let mut media = media.into_iter();
        for request in submit.requests {
            // Each media request takes as many media as it states conditions, in order; what
            // is left over or missing is the request's to refuse at admission.
            let conditions = match &request.kind {
                Some(wire::request::Kind::Media(media)) => media.conditions.len(),
                _ => 0,
            };
            let taken: Vec<Arc<MappedMedia>> = media.by_ref().take(conditions).collect();
            // A request that arrives while others wait at the gate waits behind them, so the
            // gate releases in arrival order.
            if self.requests.paused && self.control.lifecycle() == Lifecycle::Serving {
                self.requests.held.push_back((front, request, taken));
            } else {
                self.admit(front, request, taken);
            }
        }
    }

    /// Admits every request the gate held, in arrival order.
    pub(in crate::process) fn release(&mut self) {
        while !self.requests.paused
            && let Some((front, request, media)) = self.requests.held.pop_front()
        {
            self.admit(front, request, media);
        }
    }

    /// Hands every request the gate holds back to the daemon unadmitted ([`Self::hand_back`]):
    /// the engine drains before the gate opened.
    pub(in crate::process) fn hand_back_held(&mut self) {
        for (front, request, _) in std::mem::take(&mut self.requests.held) {
            self.hand_back(front, request.id);
        }
    }

    /// Ends every request the gate holds with a refusal: the engine shut down before the gate
    /// opened.
    pub(in crate::process) fn refuse_held(&mut self, reason: &str) {
        for (front, request, _) in std::mem::take(&mut self.requests.held) {
            self.reject(
                front,
                request.id,
                RejectionKind::Overloaded,
                reason.to_owned(),
            );
        }
    }

    /// Admits one request with the media of its conditions: handed back to the daemon while the
    /// engine drains or is drained, refused while it serves nothing yet or nothing more, when it
    /// does not convert or when its media do not match its conditions; routed, accepted, and
    /// passed to its scheduler.
    fn admit(&mut self, front: usize, request: wire::Request, media: Vec<Arc<MappedMedia>>) {
        let id = request.id;
        let named = request.scheduler;
        match self.control.admission() {
            Admission::Admit => {}
            Admission::HandBack => return self.hand_back(front, id),
            Admission::RefuseStarting => {
                return self.reject(
                    front,
                    id,
                    RejectionKind::Overloaded,
                    "the engine is starting and serves nothing yet".to_owned(),
                );
            }
            Admission::RefuseEnded => {
                return self.reject(
                    front,
                    id,
                    RejectionKind::Overloaded,
                    "the engine serves nothing more".to_owned(),
                );
            }
        }
        if self
            .requests
            .named
            .get(&(front, RequestId(id)))
            .is_some_and(|engine_id| self.requests.streams.contains_key(engine_id))
        {
            let message = format!("request {id} is in flight here already");
            return self.reject(front, id, RejectionKind::Invalid, message);
        }
        let mut input = match proto::request::Request::from_wire(request) {
            Ok(input) => input,
            Err(error) => {
                return self.reject(front, id, RejectionKind::Invalid, error.to_string());
            }
        };
        // A media request carries its conditions' containers, one per condition in order; a token
        // request carries none.
        if media.len() != input.conditions() {
            let message = format!(
                "request {id} states {} conditions and came with {} media",
                input.conditions(),
                media.len()
            );
            return self.reject(front, id, RejectionKind::Invalid, message);
        }

        // An adapter's tensors load into their slot, and no kernel package of this epoch
        // computes with an adapter: the base model's text would stand in for another model's.
        if let proto::request::Request::Generation(generation) = &input
            && generation.adapter != 0
        {
            let message = format!(
                "the adapter in slot {} is loaded, and no kernel package of this epoch \
                 computes with an adapter",
                generation.adapter
            );
            return self.reject(front, id, RejectionKind::Invalid, message);
        }
        // From a promotion with `recompute` on, a request carried from another epoch
        // computes its state again from its tokens: it reads no block under its keys and
        // imports nothing a drain lent it, whose lease then returns the lender's pages.
        // Otherwise a carried request with a lend imports the lent positions, as a P/D
        // continuation does.
        let carried = input
            .cache()
            .resume
            .as_ref()
            .is_some_and(|resume| resume.epoch != self.launch.epoch);
        if self.requests.recompute && carried {
            input.cache_mut().read = false;
            if let proto::request::Request::Generation(generation) = &mut input {
                generation.lend = None;
            }
        }

        let window = self.links.windows[front];
        let loads = self.loads();
        if loads.is_empty() {
            let message = "this process holds no scheduler: requests go to the epoch's scheduler \
                           node"
                .to_owned();
            return self.reject(front, id, RejectionKind::Invalid, message);
        }
        let scheduler = candidate(named, &loads);
        let Some(inbox) = self.inbox_of(scheduler) else {
            let message = format!("scheduler {scheduler} is gone");
            return self.reject(front, id, RejectionKind::Overloaded, message);
        };
        // The engine's identity of the request, which its scheduler and caches know it by.
        let engine = self.requests.allocate_id();
        input.set_request_id(engine);
        // The request's hand-over to its scheduler, which ends as the scheduler takes it.
        let trace = input.trace();
        if trace != 0 {
            service::span::begin(service::span::Stage::Enqueue, trace);
        }
        if inbox
            .send(Message::AddRequest(input, window, media))
            .is_err()
        {
            let message = format!("scheduler {scheduler} is gone");
            return self.reject(front, id, RejectionKind::Overloaded, message);
        }

        self.requests
            .insert_admitted(engine, front, RequestId(id), scheduler);
        let accepted = wire::Accepted {
            request: id,
            scheduler: u32::try_from(scheduler).unwrap_or(u32::MAX),
            engine_request: engine.0,
            session: None,
            owner: None,
            endpoint: None,
        };
        self.send(front, from_engine::Kind::Accepted(accepted), None);
    }

    /// Notifies the daemon that prefill request `request` has attached its owner in the Storage
    /// Server's BufferPool (`Completion::Attached`), so streaming KV follow can start without
    /// racing `Attach`.
    pub(in crate::process) fn follow_ready(
        &mut self,
        request: RequestId,
        session: u32,
        owner: storage::runtime::OwnerId,
    ) {
        let Some(stream) = self.requests.streams.get(&request) else {
            return;
        };
        let (front, local) = (stream.front(), stream.local());
        let endpoint = self
            .engine
            .as_ref()
            .and_then(|engine_state| engine_state.schedulers.storage_endpoint.clone());
        self.send(
            front,
            from_engine::Kind::FollowReady(wire::FollowReady {
                request: local.0,
                session,
                owner: owner.0,
                endpoint,
            }),
            None,
        );
    }

    /// Routes a daemon `ToEngine::Follow` streaming KV follow request to the target scheduler.
    pub(in crate::process) fn follow_request(&mut self, follow: wire::Follow) {
        let loads = self.loads();
        if loads.is_empty() {
            return;
        }
        let scheduler = candidate(follow.scheduler, &loads);
        if let Some(inbox) = self.inbox_of(scheduler) {
            let _ = inbox.send(Message::Follow(crate::scheduler::FollowRequest {
                endpoint: follow.endpoint.filter(|ep| !ep.is_empty()),
                session: follow.session,
                owner: storage::runtime::OwnerId(follow.owner),
                prompt_tokens: follow.prompt_tokens,
                trace: follow.trace,
            }));
        }
    }

    /// Routes a daemon `ToEngine::CancelFollow` cancellation to the target scheduler (or all
    /// schedulers when no scheduler index is specified).
    pub(in crate::process) fn cancel_follow_request(&mut self, cancel: wire::CancelFollow) {
        let endpoint = cancel.endpoint.filter(|ep| !ep.is_empty());
        let owner = storage::runtime::OwnerId(cancel.owner);
        if let Some(named) = cancel.scheduler {
            if let Some(inbox) = self.inbox_of(named as usize) {
                let _ = inbox.send(Message::CancelFollow {
                    endpoint,
                    session: cancel.session,
                    owner,
                });
            }
        } else if let Some(engine) = self.engine.as_ref() {
            for thread in &engine.schedulers.threads {
                let _ = thread.inbox.send(Message::CancelFollow {
                    endpoint: endpoint.clone(),
                    session: cancel.session,
                    owner,
                });
            }
        }
    }

    /// The requests in flight on each scheduler of this process, by its index; empty when it
    /// holds none (a peer). A scheduler that stopped fails the process, so every one lives.
    pub(in crate::process) fn loads(&self) -> Vec<u32> {
        let count = self
            .engine
            .as_ref()
            .map_or(0, |engine| engine.schedulers.threads.len());
        let mut in_flight = vec![0_u32; count];
        for stream in self.requests.streams.values() {
            if let Some(held) = in_flight.get_mut(stream.scheduler()) {
                *held = held.saturating_add(1);
            }
        }
        in_flight
    }

    /// The inbox of scheduler `scheduler`.
    fn inbox_of(&self, scheduler: usize) -> Option<Sender<Message>> {
        let engine = self.engine.as_ref()?;
        let thread = engine.schedulers.threads.get(scheduler)?;
        Some(thread.inbox.clone())
    }

    /// One command of the request interface for one request, which names it by the identity
    /// `front` gives it: its consumer's position and a takeover are this process's bookkeeping,
    /// the rest go to its scheduler. A command for a request that ended is a no-op: a client that
    /// went away a moment too late is no fault.
    pub(in crate::process) fn request_command(&mut self, front: usize, command: wire::Command) {
        use wire::command::Kind;

        let local = RequestId(command.request);
        let Some(kind) = command.kind else {
            return;
        };
        if let Kind::Takeover(takeover) = kind {
            let engine = RequestId(takeover.engine_request);
            return self.take_over(front, local, engine, takeover.events);
        }
        let Some(&id) = self.requests.named.get(&(front, local)) else {
            // A request of this front with no stream waits at the gate, already ended with a
            // standing lend whose continuation was abandoned, or already finished completely.
            let reason = match kind {
                Kind::Cancel(_) => FinishReason::Cancelled,
                Kind::Stop(_) => FinishReason::Stop,
                Kind::Abort(_) => FinishReason::Aborted,
                Kind::Consumed(_) | Kind::Takeover(_) => return,
            };
            if let Some((id, scheduler)) = self.requests.take_lent(front, local) {
                if let Some(inbox) = self.inbox_of(scheduler) {
                    let _ = inbox.send(Message::Cancel(id, reason));
                }
                return;
            }
            return self.finish_held(front, local, reason);
        };
        match kind {
            Kind::Consumed(consumed) => {
                if let Some(stream) = self.requests.streams.get_mut(&id) {
                    let (scheduler, taken) = (stream.scheduler(), stream.consume(consumed.events));
                    self.return_credit(id, scheduler, taken);
                } else {
                    self.requests
                        .consume_finished(id, front, local, consumed.events);
                }
            }
            Kind::Takeover(_) => {}
            Kind::Cancel(_) => self.finish(id, FinishReason::Cancelled),
            Kind::Stop(_) => self.finish(id, FinishReason::Stop),
            Kind::Abort(_) => self.finish(id, FinishReason::Aborted),
        }
    }

    /// Returns `taken` events of request `id`'s credit to scheduler `scheduler`, which serves
    /// it: the events its consumer took since the position last counted. None returns nothing.
    fn return_credit(&self, id: RequestId, scheduler: usize, taken: u64) {
        if taken == 0 {
            return;
        }
        let credit = u32::try_from(taken).unwrap_or(u32::MAX);
        if let Some(inbox) = self.inbox_of(scheduler) {
            let _ = inbox.send(Message::Consumed(id, credit));
        }
    }

    /// Ends the admitted request `id` for `reason`: its scheduler ends it, including when the
    /// request already emitted `Event::Migratable { lend: Some(_) }` and moved to `finished`
    /// while its cancellation was in flight.
    fn finish(&mut self, id: RequestId, reason: FinishReason) {
        let scheduler = self
            .requests
            .streams
            .get(&id)
            .or_else(|| self.requests.finished.get(&id))
            .map(RequestStream::scheduler);
        if let Some(scheduler) = scheduler
            && let Some(inbox) = self.inbox_of(scheduler)
        {
            self.requests.end_lent(id);
            let _ = inbox.send(Message::Cancel(id, reason));
        }
    }

    /// Notes that `front` asked for an attach (`Attach`): until its dial ends
    /// ([`Self::attach_ended`]) a successor may take `front`'s streams over.
    pub(in crate::process) fn attach_requested(&mut self, front: usize) {
        *self.requests.attaching.entry(front).or_default() += 1;
    }

    /// Notes that the attach `predecessor` asked for ended: with the front of its successor, or
    /// with none when the dial failed. A failed dial may leave a closed predecessor with nobody
    /// to take its streams over ([`Self::settle_front`]).
    pub(in crate::process) fn attach_ended(
        &mut self,
        predecessor: usize,
        successor: Option<usize>,
    ) {
        if let Some(count) = self.requests.attaching.get_mut(&predecessor) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                self.requests.attaching.remove(&predecessor);
            }
        }
        match successor {
            Some(successor) => {
                self.requests.successors.insert(successor, predecessor);
            }
            None => self.settle_front(predecessor),
        }
    }

    /// Notes that `front`'s connection closed. Its streams wait while a successor may still take
    /// them over; otherwise they end now. A successor front that closes leaves what its
    /// predecessor still streams to the same rule.
    pub(in crate::process) fn front_closed(&mut self, front: usize) {
        self.requests.closed_fronts.insert(front);
        if let Some(predecessor) = self.requests.successors.remove(&front) {
            self.settle_front(predecessor);
        }
        self.settle_front(front);
    }

    /// Ends the streams of `front` when its connection closed and no successor may take them
    /// over any more.
    fn settle_front(&mut self, front: usize) {
        if self.requests.closed_fronts.contains(&front) && !self.requests.awaits_takeover(front) {
            self.abandon_front(front);
        }
    }

    /// Cancels every request whose stream `front` still holds, which no consumer reads, so that
    /// its scheduler releases its slot and cache.
    fn abandon_front(&mut self, front: usize) {
        let abandoned = self.requests.abandon_front(front);
        if !abandoned.is_empty() {
            tracing::warn!(
                front,
                requests = abandoned.len(),
                "the requests of a daemon front that nobody took over are cancelled"
            );
        }
        for (id, scheduler) in abandoned {
            if let Some(inbox) = self.inbox_of(scheduler) {
                let _ = inbox.send(Message::Cancel(id, FinishReason::Cancelled));
            }
        }
    }

    /// Ends the request `front` names `id` for `reason` while it waits at the gate: it ends here,
    /// having computed nothing.
    fn finish_held(&mut self, front: usize, id: RequestId, reason: FinishReason) {
        let Some(at) = self
            .requests
            .held
            .iter()
            .position(|(held, request, _)| *held == front && request.id == id.0)
        else {
            tracing::debug!(
                request = id.0,
                front,
                "a command names a request this engine does not hold"
            );
            return;
        };
        self.requests.held.remove(at);
        let finished = Event::Finished {
            reason,
            stop_reason: None,
            prompt_tokens: 0,
            completion_tokens: 0,
        };
        let (event, _) = finished.to_wire(id);
        self.send(front, from_engine::Kind::Event(event), None);
    }

    /// A takeover of the stream of the request the engine knows as `id` by `front`, which gives
    /// it the identity `local`, from position `from`: the stream moves to `front` under `local`
    /// and the events past `from` are written there again; a position older than what is kept is
    /// refused by name.
    ///
    /// `from` is the position the previous consumer took the stream to, so the takeover counts
    /// it as consumed and returns the credit of the events taken past the last `Consumed` report
    /// to the scheduler. The previous consumer's own report of that position travels on its own
    /// front, which no order binds to this one: arriving first, it leaves the takeover nothing
    /// to return; arriving after, it names an identity the stream no longer carries and is
    /// dropped. Either way the scheduler gets the credit once, and the new consumer, which counts
    /// its reports from `from`, never waits on credit that only the dropped report would return.
    fn take_over(&mut self, front: usize, local: RequestId, id: RequestId, from: u64) {
        if let Some(stream) = self.requests.streams.get_mut(&id) {
            match stream.replay(from) {
                Ok(replay) => {
                    let (previous, scheduler, taken) = stream.rebind(front, local, from);
                    self.requests.named.remove(&previous);
                    if let Some(displaced) = self.requests.named.insert((front, local), id)
                        && displaced != id
                    {
                        self.requests.finished.remove(&displaced);
                    }
                    for unit in replay {
                        self.write_unit(front, local, unit);
                    }
                    self.flush_front(front);
                    self.return_credit(id, scheduler, taken);
                    tracing::info!(request = id.0, front, from, "a request was taken over");
                }
                Err(refusal) => {
                    tracing::error!(request = id.0, front, from, %refusal, "a takeover was refused");
                    self.reject(front, local.0, RejectionKind::Overloaded, refusal);
                }
            }
            return;
        }

        // The request may have emitted its terminal event while the previous daemon front was
        // mid-execve; replay any unconsumed tail (including `Finished`) from the retained journal,
        // rebinding `(front, local)` so the successor's `Consumed` reclaims the journal (while
        // retaining events past `from` until consumed so a rollback execve can also replay them).
        if let Some(stream) = self.requests.finished.get_mut(&id) {
            match stream.replay(from) {
                Ok(replay) => {
                    let (previous, _, _) = stream.rebind(front, local, from);
                    let fully_consumed = stream.is_fully_consumed();
                    if self.requests.named.get(&previous) == Some(&id) {
                        self.requests.named.remove(&previous);
                    }
                    if fully_consumed {
                        self.requests.finished.remove(&id);
                    } else if let Some(displaced) = self.requests.named.insert((front, local), id)
                        && displaced != id
                    {
                        self.requests.finished.remove(&displaced);
                    }
                    self.requests.rebind_lent(id, front, local);
                    let replayed: usize = replay.iter().map(Vec::len).sum();
                    for unit in replay {
                        self.write_unit(front, local, unit);
                    }
                    self.flush_front(front);
                    tracing::info!(
                        request = id.0,
                        front,
                        from,
                        replayed,
                        "a completed request was taken over"
                    );
                }
                Err(refusal) => {
                    tracing::error!(request = id.0, front, from, %refusal, "a takeover was refused");
                    self.reject(front, local.0, RejectionKind::Overloaded, refusal);
                }
            }
            return;
        }

        // A request that aged out before its takeover, or a front that named another identity:
        // only the log can say which.
        tracing::warn!(
            request = id.0,
            front,
            from,
            "a takeover names no request in flight"
        );
    }

    /// The events of one output of a scheduler (`Output::Events`): each request's events of the
    /// output, in the order the scheduler produced them, are one unit, written to its stream's
    /// front as one frame ([`Self::write_unit`]) and kept for a takeover; a terminal event ends
    /// its stream, and its unit with it. The units are written together, each front flushed once
    /// after the last, so the daemon reads the events of one step at once, and hands each
    /// request's consumer its step's events together.
    pub(in crate::process) fn events(&mut self, events: Vec<(RequestId, Event)>) {
        // Each request's events of the output, the requests in the order their first event came.
        // Avoid allocating a `HashMap` on the common small-batch path.
        let mut units: Vec<(RequestId, Vec<Event>)> = Vec::new();
        if events.len() <= 8 {
            for (id, event) in events {
                if let Some((_, list)) = units.iter_mut().find(|(existing, _)| *existing == id) {
                    list.push(event);
                } else {
                    units.push((id, vec![event]));
                }
            }
        } else {
            let mut index: std::collections::HashMap<RequestId, usize> =
                std::collections::HashMap::with_capacity(events.len());
            for (id, event) in events {
                match index.get(&id) {
                    Some(&at) => units[at].1.push(event),
                    None => {
                        index.insert(id, units.len());
                        units.push((id, vec![event]));
                    }
                }
            }
        }

        let mut written: Vec<usize> = Vec::new();
        for (id, events) in units {
            let Some(stream) = self.requests.streams.get_mut(&id) else {
                tracing::debug!(request = id.0, "an event of a request with no stream");
                continue;
            };
            let (front, local) = (stream.front(), stream.local());
            let mut unit = Vec::with_capacity(events.len());
            let mut ended = false;
            let mut lent_terminal = false;
            for event in events {
                if ended {
                    // A request's stream ends with its terminal event: nothing follows it.
                    tracing::debug!(request = id.0, "an event after its request's terminal");
                    continue;
                }
                ended = event.is_terminal();
                if ended {
                    lent_terminal = matches!(event, Event::Migratable { lend: Some(_), .. });
                }
                // A timeline shows when each event leaves for its daemon, with its request as the
                // payload.
                let name = if ended {
                    c"hlse.process.terminal"
                } else {
                    c"hlse.process.event"
                };
                let _range = crate::profiling::ranges::range_if(
                    self.launch.engine_config.profiling.nvtx_ranges,
                    name,
                    Some(id.0),
                );
                let (event, media) = event.to_wire(local);
                stream.record(event.clone(), media.clone());
                unit.push((event, media));
            }
            stream.seal();
            if ended {
                self.requests.finish_stream(id, front, local, lent_terminal);
            }
            self.write_unit(front, local, unit);
            if !written.contains(&front) {
                written.push(front);
            }
        }
        for front in written {
            self.flush_front(front);
        }
    }

    /// Queues one unit of a request's events for front `front`, each naming the request by
    /// `local`, the identity that front gives it. Each unit is written as one `Events` frame,
    /// which the daemon hands the request's consumer whole; a frame carries one artifact at most,
    /// so a unit of two is written as one frame per artifact.
    fn write_unit(&mut self, front: usize, local: RequestId, unit: Vec<(wire::Event, Media)>) {
        let mut frame: Vec<wire::Event> = Vec::with_capacity(unit.len());
        let mut carried: Media = None;
        for (mut event, media) in unit {
            // A journal's event names the request as the front that first read it did.
            event.request = local.0;
            if media.is_some() && carried.is_some() {
                let events = std::mem::take(&mut frame);
                let kind = from_engine::Kind::Events(wire::Events { events });
                self.queue(front, kind, carried.take().as_ref());
            }
            if media.is_some() {
                carried = media;
            }
            frame.push(event);
        }
        if !frame.is_empty() {
            let kind = from_engine::Kind::Events(wire::Events { events: frame });
            self.queue(front, kind, carried.as_ref());
        }
    }

    /// Ends every request this engine holds as migratable for the loss of what served it: each
    /// stream, and each request waiting at the gate. The daemon submits each again elsewhere.
    pub(in crate::process) fn lose(&mut self) {
        let lost = Event::Migratable {
            cause: MigrationCause::Loss,
            denoised_steps: 0,
            stored_layout: Vec::new(),
            lend: None,
        };
        for (id, front) in self.requests.drain_lost() {
            let (event, _) = lost.to_wire(id);
            self.send(front, from_engine::Kind::Event(event), None);
        }
    }

    /// Ends one request this engine did not admit, of front `front` that names it `id`, as a
    /// drain's migration that stored nothing (`Migratable { Drain }`): the daemon routed it here
    /// before it read that the engine drains, and submits it again, as it was, to the engine that
    /// serves now. The event carries no lend and no stored step, so nothing of this engine stays
    /// of use to the request.
    fn hand_back(&mut self, front: usize, id: u64) {
        let returned = Event::Migratable {
            cause: MigrationCause::Drain,
            denoised_steps: 0,
            stored_layout: Vec::new(),
            lend: None,
        };
        let (event, _) = returned.to_wire(RequestId(id));
        self.send(front, from_engine::Kind::Event(event), None);
    }

    /// Ends one request before any scheduler took it, with the refusal that says why: the
    /// daemon learns of it no other way.
    pub(in crate::process) fn reject(
        &mut self,
        front: usize,
        id: u64,
        kind: RejectionKind,
        message: String,
    ) {
        let (event, _) = Event::Rejected { kind, message }.to_wire(RequestId(id));
        self.send(front, from_engine::Kind::Event(event), None);
    }

    /// A cold start's first opening sends one request per scheduler with one
    /// prompt token and two generated tokens, greedy, ignoring the end of sequence, reading and
    /// writing no cache, so every scheduler's prefill and decode path runs before a client's
    /// request does. Each is the scheduler's warm-up request (`Message::WarmUp`), which it numbers
    /// itself and whose events it drops. A deployment that launches nothing on a device (the meta
    /// device) or does not serve such a request warms nothing.
    pub(in crate::process) fn warm_up(&mut self) {
        if self.launch.engine_config.device.device != proto::config::DeviceKind::Cuda {
            return;
        }
        let Some(engine) = self.engine.as_ref() else {
            return;
        };

        let bos = self.launch.engine_config.model.bos;
        for (index, scheduler) in engine.schedulers.threads.iter().enumerate() {
            let request = GenerationRequest {
                trace: 0,
                // The scheduler gives its warm-up request an id of its own (`Scheduler::warm_up`).
                request_id: RequestId::default(),
                prompt_token_ids: vec![bos],
                multimodal_inputs: Default::default(),
                sampling: SamplingParams {
                    temperature: 0.0,
                    ignore_eos: true,
                    seed: Some(0),
                    ..SamplingParams::default()
                },
                max_und_tokens: 2,
                priority: 0,
                cache: CachePolicy {
                    read: false,
                    write: false,
                    ..CachePolicy::default()
                },
                generated_token_ids: Vec::new(),
                adapter: 0,
                transfer: false,
                lend: None,
                extras: Default::default(),
            };
            // A deployment whose limits refuse the request a client could not submit either.
            let servable = engine
                .schedulers
                .bounds
                .limits
                .features
                .contains(request.required_features())
                && request
                    .validate_resources(&engine.schedulers.bounds.limits)
                    .is_ok();
            if !servable {
                tracing::info!("the deployment's limits refuse the token warm-up request");
                return;
            }
            // A warm-up request's events are dropped: it runs under the launching front's
            // window, which only its scheduling reads.
            if scheduler
                .inbox
                .send(Message::WarmUp(Box::new(request), self.links.windows[0]))
                .is_err()
            {
                tracing::warn!(scheduler = index, "a scheduler took no warm-up request");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::os::unix::net::UnixStream;

    use arc_swap::ArcSwap;
    use crossbeam_channel::Receiver;
    use proto::request::wire::{command, to_engine};
    use service::Connection;

    use super::*;
    use crate::process::control::Input;
    use crate::process::topology::shapes::{self, step_budget};
    use crate::process::topology::start::{Engine, SchedulerThread};

    /// An event of request 9, distinct by its message.
    fn event(message: &str) -> wire::Event {
        let (event, _) = Event::Error {
            message: message.to_owned(),
        }
        .to_wire(RequestId(9));
        event
    }

    /// A stream that wrote `count` events, the `n`-th stating `n`.
    fn written(count: u64) -> RequestStream {
        let mut stream = RequestStream::new(0, RequestId(9), 0);
        for position in 1..=count {
            assert_eq!(stream.record(event(&position.to_string()), None), position);
        }
        stream
    }

    fn messages(replay: Vec<Vec<(wire::Event, Media)>>) -> Vec<String> {
        replay
            .into_iter()
            .flatten()
            .map(|(event, _)| match event.kind {
                Some(wire::event::Kind::Error(failed)) => failed.message,
                other => panic!("an event that was not written: {other:?}"),
            })
            .collect()
    }

    #[test]
    fn a_takeover_replays_exactly_the_events_past_its_position() {
        let stream = written(5);

        assert_eq!(messages(stream.replay(2).unwrap()), ["3", "4", "5"]);
        assert_eq!(
            messages(stream.replay(0).unwrap()),
            ["1", "2", "3", "4", "5"]
        );
        assert!(stream.replay(5).unwrap().is_empty());
    }

    #[test]
    fn a_takeover_replays_the_events_in_the_units_they_were_written_in() {
        let mut stream = RequestStream::new(0, RequestId(9), 0);
        for message in ["1", "2", "3"] {
            stream.record(event(message), None);
        }
        stream.seal();
        stream.record(event("4"), None);
        stream.seal();

        let units = |replay: Vec<Vec<(wire::Event, Media)>>| -> Vec<Vec<String>> {
            replay
                .into_iter()
                .map(|unit| messages(vec![unit]))
                .collect()
        };
        assert_eq!(
            units(stream.replay(0).unwrap()),
            [vec!["1", "2", "3"], vec!["4"]]
        );
        // A position inside a unit replays the rest of that unit as one.
        assert_eq!(
            units(stream.replay(1).unwrap()),
            [vec!["2", "3"], vec!["4"]]
        );
    }

    #[test]
    fn a_takeover_from_before_the_consumed_position_is_refused() {
        let mut stream = written(5);
        assert_eq!(stream.consume(3), 3);

        // The events up to the consumed position are kept no more: a replay from before it
        // would skip them.
        assert!(stream.replay(2).is_err());
        assert_eq!(messages(stream.replay(3).unwrap()), ["4", "5"]);
        assert_eq!(messages(stream.replay(4).unwrap()), ["5"]);
    }

    #[test]
    fn a_consumed_report_returns_the_credit_of_the_events_taken_since_the_last() {
        let mut stream = written(5);
        assert_eq!(stream.consume(2), 2);
        // A report of a position already reported takes nothing more.
        assert_eq!(stream.consume(2), 0);
        assert_eq!(stream.consume(1), 0);
        // A report past what was written takes only what was written.
        assert_eq!(stream.consume(9), 3);
        assert!(stream.kept.is_empty());

        // Events written after the report are kept again.
        stream.record(event("6"), None);
        assert_eq!(messages(stream.replay(5).unwrap()), ["6"]);
        assert!(stream.replay(4).is_err());
    }

    /// The engine's identity of the request a hot restart hands over, and the identities its
    /// launching daemon's front and its successor's give it.
    const ENGINE: RequestId = RequestId(1);
    const PREDECESSOR: RequestId = RequestId(4);
    const SUCCESSOR: RequestId = RequestId(1);

    /// The event window both daemons state in their welcome.
    const WINDOW: u32 = 64;

    /// A control thread of the fixture's launch serving over `front` and `process`, whose engine
    /// runs one scheduler; the returned receiver reads what the control thread sends that
    /// scheduler, and the returned sender writes what the scheduler outputs.
    fn serving(
        front: UnixStream,
        process: UnixStream,
    ) -> (
        EpochLoop,
        Receiver<Message>,
        Sender<crate::scheduler::Output>,
    ) {
        let launch = testkit::serving::launch();
        let config = &launch.engine_config;
        let mut main = EpochLoop::new(
            Connection::new(front).unwrap(),
            std::num::NonZeroU32::new(WINDOW).unwrap(),
            proto::Version(proto::ENGINE_INTERFACE.newest()),
            Connection::new(process).unwrap(),
            launch.clone(),
        )
        .unwrap();

        // An engine of no rank: one scheduler, whose inbox the test reads.
        let (inbox, mailbox) = crossbeam_channel::unbounded();
        let (output, outputs) = crossbeam_channel::unbounded();
        let limits = proto::request::GenerationLimits::default();
        let ceilings = crate::scheduler::ceilings([]);
        let scheduling = proto::config::SchedulerConfig::of(
            config,
            config.scheduler.max_batch.get(),
            step_budget(config, &ceilings),
        );
        main.engine = Some(Engine {
            schedulers: crate::process::topology::start::SchedulerPlane {
                threads: vec![SchedulerThread {
                    inbox,
                    outputs,
                    thread: std::thread::spawn(|| {}),
                }],
                bounds: shapes::Bounds::of(Vec::new(), ceilings, limits, (scheduling, None)),
                tuning: Arc::new(ArcSwap::from_pointee(proto::config::Tuning::of(
                    config,
                    launch.revision,
                ))),
                max_running_requests: config.max_running_requests.get(),
                served: Arc::new(crate::batch::Generations::new(1, 1)),
                numerics: crate::scheduler::tests::numerics(),
                storage_endpoint: None,
            },
            execution: crate::process::topology::start::ExecutionPlane {
                workers: Vec::new(),
                groups: None,
                binding: Arc::new(crate::process::topology::binding::WeightBinding::new(
                    Vec::new(),
                    crate::process::topology::binding::Target::of(
                        config,
                        std::collections::BTreeMap::new(),
                    ),
                    Vec::new(),
                )),
                head: None,
                session: Box::new(|| Ok(())),
            },
            peers: crate::process::topology::start::PeerLinks::standalone(),
            transition: crate::process::topology::start::EpochTransition::none(),
            observability: crate::process::topology::start::Observability::for_config(config, None),
        });
        (main, mailbox, output)
    }

    /// The frame of front `front` that reports `events` of the request it names `local`
    /// consumed.
    fn consumed(front: usize, local: RequestId, events: u64) -> Input {
        let kind = command::Kind::Consumed(wire::Consumed { events });
        frame(front, local, kind)
    }

    /// The frame of front `front` for the request it names `local`, of kind `kind`.
    fn frame(front: usize, local: RequestId, kind: command::Kind) -> Input {
        let command = wire::Command {
            request: local.0,
            kind: Some(kind),
        };
        let frame = wire::ToEngine {
            kind: Some(to_engine::Kind::Command(command)),
        };
        Input::Frame(front, Box::new(frame), Vec::new())
    }

    /// Attaches a successor front for an attach front 0 asked for, as a hot restart's exec does:
    /// the attach is asked for (`Attach`) and its dial ends with the successor's connection.
    /// Returns the daemon's end of that connection, which the caller keeps open.
    fn attach_successor(main: &mut EpochLoop) -> UnixStream {
        let (engine_successor, successor) = UnixStream::pair().unwrap();
        let connection = Connection::new(engine_successor).unwrap();
        let window = std::num::NonZeroU32::new(WINDOW).unwrap();
        main.attach_requested(0);
        main.attached(0, "successor", Ok((connection, window)), None);
        successor
    }

    /// The scheduler writes `count` token events of the request.
    fn generate(main: &mut EpochLoop, count: usize) {
        let token = Event::TextToken {
            id: 7,
            logprob: None,
        };
        main.events(vec![(ENGINE, token); count]);
    }

    /// The credit the control thread returned the scheduler for the request so far.
    fn credit(mailbox: &Receiver<Message>) -> u64 {
        mailbox
            .try_iter()
            .map(|message| match message {
                Message::Consumed(ENGINE, events) => u64::from(events),
                _ => 0,
            })
            .sum()
    }

    /// A hot restart hands a request's stream over at the position the predecessor's consumer
    /// took it to, 40, while the engine last counted the report of 32: the predecessor reports
    /// every 32 events. The successor counts its reports from 40, and the predecessor's report of
    /// 40 travels on its own front, which no order binds to the successor's. Whichever arrives
    /// first, and whenever the predecessor's front closes, the scheduler gets the credit of the
    /// 40 events back once, and the successor's reports return the credit of each event past
    /// them: a window of 64 events never holds the 40 the predecessor took.
    #[test]
    fn a_takeover_counts_its_position_as_consumed_whichever_front_reports_first() {
        platform::background::run(platform::Admission::Immediate, |_| {
            for report_first in [false, true] {
                let (engine_front, _predecessor) = UnixStream::pair().unwrap();
                let (engine_process, _daemon_process) = UnixStream::pair().unwrap();
                let (mut main, mailbox, _outputs) = serving(engine_front, engine_process);
                main.requests
                    .streams
                    .insert(ENGINE, RequestStream::new(0, PREDECESSOR, 0));
                main.requests.named.insert((0, PREDECESSOR), ENGINE);

                // The predecessor's consumer takes 40 events and reports 32 of them.
                generate(&mut main, 40);
                main.input(consumed(0, PREDECESSOR, 32));
                assert_eq!(credit(&mailbox), 32);

                // The successor attaches and takes the stream over at 40; the predecessor's report
                // of 40 arrives before or after its takeover; then the predecessor's front closes.
                let _successor = attach_successor(&mut main);
                let takeover = command::Kind::Takeover(wire::Takeover {
                    events: 40,
                    engine_request: ENGINE.0,
                });
                if report_first {
                    main.input(consumed(0, PREDECESSOR, 40));
                }
                main.input(frame(1, SUCCESSOR, takeover));
                if !report_first {
                    main.input(consumed(0, PREDECESSOR, 40));
                }
                main.input(Input::FrontClosed(0));
                assert_eq!(
                    credit(&mailbox),
                    8,
                    "the predecessor reported first: {report_first}"
                );

                // The request goes on streaming to the successor, whose reports count from 40.
                generate(&mut main, 32);
                main.input(consumed(1, SUCCESSOR, 72));
                assert_eq!(
                    credit(&mailbox),
                    32,
                    "the predecessor reported first: {report_first}"
                );
                assert_eq!(main.requests.streams[&ENGINE].front(), 1);
            }
        })
    }

    /// An engine its daemon ends with `SIGTERM` tells its front that it drains before its
    /// requests leave it as lost: a daemon reads a front's frames in order, so the loss finds the
    /// engine no longer serving and its continuation waits for another engine, instead of being
    /// submitted to this one again and lost a second time. The engine states that it stopped
    /// once it closed, after the requests left.
    #[test]
    fn a_terminated_engine_drains_before_its_requests_leave_as_lost() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let (engine_front, daemon_front) = UnixStream::pair().unwrap();
            let (engine_process, _daemon_process) = UnixStream::pair().unwrap();
            let (mut main, mailbox, outputs) = serving(engine_front, engine_process);
            main.requests
                .streams
                .insert(ENGINE, RequestStream::new(0, ENGINE, 0));

            // The scheduler ends its request as the drain states, and stops at the shutdown.
            let scheduler = std::thread::spawn(move || {
                for message in mailbox {
                    match message {
                        Message::Drain(cause, _, _, _, reply) => {
                            let lost = Event::Migratable {
                                cause,
                                denoised_steps: 0,
                                stored_layout: Vec::new(),
                                lend: None,
                            };
                            outputs
                                .send(crate::scheduler::Output::Events(vec![(ENGINE, lost)]))
                                .unwrap();
                            reply.send(()).unwrap();
                        }
                        Message::Shutdown => return,
                        _ => {}
                    }
                }
            });

            main.input(Input::Terminate);
            let ending = main.take_ending().expect("SIGTERM ends the control thread");
            assert!(main.end(background, ending).is_ok());
            scheduler.join().unwrap();

            // The engine closed its front once it stopped: every frame it wrote is read before the
            // close.
            let mut daemon = Connection::new(daemon_front).unwrap();
            let mut frames = Vec::new();
            while let Ok(Some(frame)) =
                daemon.recv::<wire::FromEngine>(std::time::Duration::from_secs(1))
            {
                frames.push(match frame.kind {
                    Some(from_engine::Kind::State(state))
                        if state.state == wire::EngineState::Draining as i32 =>
                    {
                        "draining"
                    }
                    Some(from_engine::Kind::State(state))
                        if state.state == wire::EngineState::Stopped as i32 =>
                    {
                        "stopped"
                    }
                    // The request's unit: its loss alone.
                    Some(from_engine::Kind::Events(wire::Events { events }))
                        if matches!(
                            events.as_slice(),
                            [wire::Event {
                                kind: Some(wire::event::Kind::Migratable(lost)),
                                ..
                            }] if lost.cause == proto::request::wire::MigrationCause::Loss as i32
                        ) =>
                    {
                        "lost"
                    }
                    // What else the engine states as it ends (its metrics) orders nothing here.
                    _ => continue,
                });
            }
            assert_eq!(frames, ["draining", "lost", "stopped"]);
        })
    }

    /// A request the daemon routed here before it read that the engine drains reaches the engine
    /// after the drain began: the drain comes on the process link and the request on its front,
    /// which the engine reads in no order. The engine states `Draining` on the front first, and
    /// then hands back, unadmitted, both the request its paused gate held when the drain began
    /// and the request that arrived after it, each as a drain's migration that stored nothing,
    /// which the daemon submits where the deployment serves. It refuses neither, accepts
    /// neither, and gives neither to a scheduler.
    #[test]
    fn requests_that_reach_a_draining_engine_go_back_to_the_daemon_unadmitted() {
        platform::background::run(platform::Admission::Immediate, |_| {
            let (engine_front, daemon_front) = UnixStream::pair().unwrap();
            let (engine_process, _daemon_process) = UnixStream::pair().unwrap();
            let (mut main, mailbox, _outputs) = serving(engine_front, engine_process);
            main.enter_serving_for_test();
            // The operator paused admissions: the first request waits at the gate.
            main.requests.paused = true;

            let submit = |id: u64| {
                let submit = wire::Submit {
                    requests: vec![wire::Request {
                        id,
                        ..Default::default()
                    }],
                };
                let frame = wire::ToEngine {
                    kind: Some(to_engine::Kind::Submit(submit)),
                };
                Input::Frame(0, Box::new(frame), Vec::new())
            };
            let drain = proto::process::Command {
                kind: Some(proto::process::command::Kind::Drain(
                    proto::process::Drain {
                        epoch: 1,
                        shrink: false,
                        complete: false,
                        lend: false,
                    },
                )),
            };
            main.input(submit(7));
            let link = main.links.process_link;
            main.input(Input::Command(link, Some(Box::new(drain))));
            main.input(submit(8));

            let mut daemon = Connection::new(daemon_front).unwrap();
            let mut seen = Vec::new();
            while seen.len() < 3 {
                let frame = daemon
                    .recv::<wire::FromEngine>(std::time::Duration::from_secs(5))
                    .unwrap()
                    .expect("the engine answers both requests");
                let events = match frame.kind {
                    Some(from_engine::Kind::State(state)) => {
                        if state.state == wire::EngineState::Draining as i32 {
                            seen.push("draining".to_owned());
                        }
                        continue;
                    }
                    Some(from_engine::Kind::Accepted(accepted)) => {
                        seen.push(format!("accepted {}", accepted.request));
                        continue;
                    }
                    Some(from_engine::Kind::Event(event)) => vec![event],
                    Some(from_engine::Kind::Events(wire::Events { events })) => events,
                    // What else the engine states (its metrics) orders nothing here.
                    _ => continue,
                };
                for event in events {
                    seen.push(match event.kind {
                        Some(wire::event::Kind::Migratable(returned))
                            if returned.cause == wire::MigrationCause::Drain as i32
                                && returned.lend.is_none() =>
                        {
                            format!("handed back {}", event.request)
                        }
                        other => format!("request {} ended with {other:?}", event.request),
                    });
                }
            }
            assert_eq!(seen, ["draining", "handed back 7", "handed back 8"]);
            assert!(
                !mailbox
                    .try_iter()
                    .any(|message| matches!(message, Message::AddRequest(..))),
                "a scheduler was given a request the engine handed back"
            );
        })
    }

    /// A request that names a scheduler of the engine goes to it, whatever the load.
    #[test]
    fn a_request_goes_to_the_scheduler_it_names() {
        assert_eq!(candidate(Some(2), &[0, 1, 5]), 2);
        assert_eq!(candidate(Some(0), &[7]), 0);
    }

    /// A request that names no scheduler, or one the engine does not have, goes to the
    /// scheduler with the fewest requests in flight, the lowest index of equals.
    #[test]
    fn a_request_naming_no_scheduler_of_the_engine_goes_to_the_least_loaded() {
        let in_flight = [4, 1, 3, 1];
        assert_eq!(candidate(None, &in_flight), 1);
        assert_eq!(candidate(Some(4), &in_flight), 1);
        assert_eq!(candidate(Some(u32::MAX), &in_flight), 1);
        assert_eq!(candidate(None, &[]), 0);
    }

    #[test]
    fn finished_stream_reclaims_immediately_when_consumed_reaches_terminal() {
        platform::background::run(platform::Admission::Immediate, |_| {
            let (engine_front, _daemon_front) = UnixStream::pair().unwrap();
            let (engine_process, _daemon_process) = UnixStream::pair().unwrap();
            let (mut main, _mailbox, _outputs) = serving(engine_front, engine_process);
            main.requests.insert_admitted(ENGINE, 0, PREDECESSOR, 0);

            // Emit two tokens then a terminal Finished event (3 events total).
            generate(&mut main, 2);
            main.events(vec![(
                ENGINE,
                Event::Finished {
                    reason: FinishReason::Stop,
                    stop_reason: None,
                    prompt_tokens: 4,
                    completion_tokens: 2,
                },
            )]);
            assert!(!main.requests.streams.contains_key(&ENGINE));
            assert!(main.requests.finished.contains_key(&ENGINE));

            // Partial Consumed keeps the unconsumed terminal event journaled.
            main.input(consumed(0, PREDECESSOR, 2));
            assert!(main.requests.finished.contains_key(&ENGINE));

            // Consumed reaching the terminal event immediately reclaims the finished journal and name.
            main.input(consumed(0, PREDECESSOR, 3));
            assert!(!main.requests.finished.contains_key(&ENGINE));
            assert!(!main.requests.named.contains_key(&(0, PREDECESSOR)));
        })
    }

    /// A finished request whose terminal event its consumer had not reported survives the
    /// close of its front while the successor the front attached may take it over, and is
    /// reclaimed once the successor's consumer reports the terminal event.
    #[test]
    fn finished_stream_survives_front_close_and_reclaims_after_takeover_consumed() {
        platform::background::run(platform::Admission::Immediate, |_| {
            let (engine_front, _predecessor) = UnixStream::pair().unwrap();
            let (engine_process, _daemon_process) = UnixStream::pair().unwrap();
            let (mut main, _mailbox, _outputs) = serving(engine_front, engine_process);
            main.requests.insert_admitted(ENGINE, 0, PREDECESSOR, 0);

            generate(&mut main, 2);
            main.events(vec![(
                ENGINE,
                Event::Finished {
                    reason: FinishReason::Stop,
                    stop_reason: None,
                    prompt_tokens: 4,
                    completion_tokens: 2,
                },
            )]);
            let _successor = attach_successor(&mut main);
            main.input(Input::FrontClosed(0));
            assert!(
                main.requests.finished.contains_key(&ENGINE),
                "finished journal must survive predecessor front close during execve"
            );

            // Takeover from position 1 replays events 2..=3 and rebinds to the successor front.
            let takeover = command::Kind::Takeover(wire::Takeover {
                events: 1,
                engine_request: ENGINE.0,
            });
            main.input(frame(1, SUCCESSOR, takeover));
            assert!(main.requests.finished.contains_key(&ENGINE));
            assert_eq!(main.requests.named.get(&(1, SUCCESSOR)), Some(&ENGINE));
            assert!(!main.requests.named.contains_key(&(0, PREDECESSOR)));

            // Successor Consumed(3) immediately reclaims the finished journal.
            main.input(consumed(1, SUCCESSOR, 3));
            assert!(!main.requests.finished.contains_key(&ENGINE));
            assert!(!main.requests.named.contains_key(&(1, SUCCESSOR)));
        })
    }

    /// A front reusing a local request identity reclaims the unconsumed journal it superseded,
    /// and a front that closes without having asked for a successor has nobody to take its
    /// journals over: they are reclaimed at its close.
    #[test]
    fn local_id_reuse_and_unattached_closed_front_reclaim_finished_journals() {
        platform::background::run(platform::Admission::Immediate, |_| {
            let (engine_front, _daemon_front) = UnixStream::pair().unwrap();
            let (engine_process, _daemon_process) = UnixStream::pair().unwrap();
            let (mut main, _mailbox, _outputs) = serving(engine_front, engine_process);

            let first = RequestId(10);
            let second = RequestId(11);
            main.requests.insert_admitted(first, 0, PREDECESSOR, 0);
            main.events(vec![(
                first,
                Event::Finished {
                    reason: FinishReason::Stop,
                    stop_reason: None,
                    prompt_tokens: 2,
                    completion_tokens: 1,
                },
            )]);
            assert!(main.requests.finished.contains_key(&first));
            main.requests.insert_admitted(second, 0, PREDECESSOR, 0);
            assert!(
                !main.requests.finished.contains_key(&first),
                "reusing (front, local) must reclaim the superseded unconsumed finished journal"
            );
            assert_eq!(main.requests.named.get(&(0, PREDECESSOR)), Some(&second));

            main.events(vec![(
                second,
                Event::Finished {
                    reason: FinishReason::Stop,
                    stop_reason: None,
                    prompt_tokens: 2,
                    completion_tokens: 1,
                },
            )]);
            assert!(main.requests.finished.contains_key(&second));
            main.input(Input::FrontClosed(0));
            assert!(!main.requests.finished.contains_key(&second));
            assert!(!main.requests.named.contains_key(&(0, PREDECESSOR)));
        })
    }

    /// A daemon that fails without having asked for a successor leaves its requests without a
    /// consumer: at its connection's close each request it streams is cancelled on its scheduler
    /// and its request at the pause gate is dropped. Its successor, had it attached one, takes
    /// the requests it was handed over and they go on.
    #[test]
    fn a_front_closing_without_a_successor_cancels_its_requests() {
        platform::background::run(platform::Admission::Immediate, |_| {
            for attached in [false, true] {
                let (engine_front, _daemon_front) = UnixStream::pair().unwrap();
                let (engine_process, _daemon_process) = UnixStream::pair().unwrap();
                let (mut main, mailbox, _outputs) = serving(engine_front, engine_process);

                let streamed = RequestId(20);
                let streamed_local = RequestId(100);
                main.requests
                    .insert_admitted(streamed, 0, streamed_local, 0);
                main.requests.held.push_back((
                    0,
                    wire::Request {
                        id: 102,
                        ..Default::default()
                    },
                    Vec::new(),
                ));

                let _successor = attached.then(|| attach_successor(&mut main));
                if attached {
                    main.input(
                        frame(
                            1,
                            SUCCESSOR,
                            command::Kind::Takeover(wire::Takeover {
                                events: 0,
                                engine_request: streamed.0,
                            }),
                        ),
                    );
                }
                main.input(Input::FrontClosed(0));

                if attached {
                    assert!(mailbox.try_recv().is_err());
                    assert_eq!(main.requests.named.get(&(1, SUCCESSOR)), Some(&streamed));
                } else {
                    assert!(matches!(
                        mailbox.try_recv(),
                        Ok(Message::Cancel(id, FinishReason::Cancelled)) if id == streamed
                    ));
                    assert!(mailbox.try_recv().is_err());
                    assert!(!main.requests.streams.contains_key(&streamed));
                    assert!(!main.requests.named.contains_key(&(0, streamed_local)));
                    assert!(main.requests.held.is_empty());
                }
            }
        })
    }

    /// A successor whose connection closes before it took the predecessor's requests over (a
    /// hot restart that failed after the predecessor closed) leaves nobody to take them over:
    /// they are cancelled at the successor's close. While the predecessor's connection is open,
    /// it may take its requests back itself, and nothing is cancelled.
    #[test]
    fn a_successor_closing_before_its_takeovers_leaves_no_request_running() {
        platform::background::run(platform::Admission::Immediate, |_| {
            for predecessor_closes in [true, false] {
                let (engine_front, _daemon_front) = UnixStream::pair().unwrap();
                let (engine_process, _daemon_process) = UnixStream::pair().unwrap();
                let (mut main, mailbox, _outputs) = serving(engine_front, engine_process);
                main.requests.insert_admitted(ENGINE, 0, PREDECESSOR, 0);

                let _successor = attach_successor(&mut main);
                if predecessor_closes {
                    main.input(Input::FrontClosed(0));
                }
                assert!(mailbox.try_recv().is_err());

                main.input(Input::FrontClosed(1));
                if predecessor_closes {
                    assert!(matches!(
                        mailbox.try_recv(),
                        Ok(Message::Cancel(id, FinishReason::Cancelled)) if id == ENGINE
                    ));
                } else {
                    assert!(mailbox.try_recv().is_err());
                    assert!(main.requests.streams.contains_key(&ENGINE));
                }
            }
        })
    }

    /// Regression for `#1663`: after a request terminates with `Event::Migratable { lend: Some(_) }`
    /// (moving out of `streams` into `finished`, and even after `Consumed` reclaims `finished` and
    /// `named`), a late `Cancel` from the daemon (abandoned handoff before continuation submission)
    /// MUST still reach the scheduler as `Message::Cancel(engine_id, Cancelled)` so the scheduler
    /// detaches the standing lend; and `Output::LendEnded(engine_id)` reclaims the routing entry.
    #[test]
    fn cancel_after_lent_migratable_reaches_scheduler_even_after_consumed() {
        platform::background::run(platform::Admission::Immediate, |_| {
            let (engine_front, _daemon_front) = UnixStream::pair().unwrap();
            let (engine_process, _daemon_process) = UnixStream::pair().unwrap();
            let (mut main, mailbox, _outputs) = serving(engine_front, engine_process);

            let lend = || proto::request::Lend {
                endpoint: None,
                session: 2,
                owner: 330,
                tokens: 2048,
                root: None,
            };
            let migratable = || Event::Migratable {
                cause: proto::request::MigrationCause::Handoff,
                denoised_steps: 0,
                stored_layout: Vec::new(),
                lend: Some(lend()),
            };

            // Case 1: Cancel arrives while the lent stream is in `finished` (before `Consumed`).
            let req1 = RequestId(660);
            let local1 = RequestId(1001);
            main.requests.insert_admitted(req1, 0, local1, 0);
            main.events(vec![(req1, migratable())]);
            assert!(!main.requests.streams.contains_key(&req1));
            assert!(main.requests.finished.contains_key(&req1));
            assert!(main.requests.lent.contains_key(&(0, local1)));

            main.input(frame(0, local1, command::Kind::Cancel(wire::Cancel {})));
            assert!(matches!(
                mailbox.try_recv(),
                Ok(Message::Cancel(id, FinishReason::Cancelled)) if id == req1
            ));
            assert!(!main.requests.lent.contains_key(&(0, local1)));

            // Case 2: Daemon sends `Consumed(1)` FIRST (reclaiming `finished` and `named`), then
            // sends `Cancel` after abandoning the migration before submitting a continuation.
            let req2 = RequestId(661);
            let local2 = RequestId(1002);
            main.requests.insert_admitted(req2, 0, local2, 0);
            main.events(vec![(req2, migratable())]);
            main.input(consumed(0, local2, 1));
            assert!(!main.requests.finished.contains_key(&req2));
            assert!(!main.requests.named.contains_key(&(0, local2)));
            assert!(main.requests.lent.contains_key(&(0, local2)));

            main.input(frame(0, local2, command::Kind::Cancel(wire::Cancel {})));
            assert!(matches!(
                mailbox.try_recv(),
                Ok(Message::Cancel(id, FinishReason::Cancelled)) if id == req2
            ));
            assert!(!main.requests.lent.contains_key(&(0, local2)));
            assert!(!main.requests.lent_by_id.contains_key(&req2));

            // Case 3: Normal lend completion (`Output::LendEnded`) reclaims `lent` with zero leak.
            let req3 = RequestId(662);
            let local3 = RequestId(1003);
            main.requests.insert_admitted(req3, 0, local3, 0);
            main.events(vec![(req3, migratable())]);
            assert!(main.requests.lent.contains_key(&(0, local3)));
            main.output(0, crate::scheduler::Output::LendEnded(req3));
            assert!(!main.requests.lent.contains_key(&(0, local3)));
            assert!(!main.requests.lent_by_id.contains_key(&req3));
        })
    }
}
