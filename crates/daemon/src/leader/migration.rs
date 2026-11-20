//! Request migration: how a token or video request moves between engines.
//!
//! An engine that parks for an epoch change or a rollback, sleeps, rewrites
//! its weights in place, shrinks its KV cache, or loses the workers that
//! hold a request, ends the request as migratable (`Event::Migratable`): a
//! token request after every token it generated there, a video request at a
//! denoising step boundary, with the steps of the trajectory the engine
//! stored. The leader submits every request through its [`Migrator`], which
//! keeps the facts a continuation needs and, on that event, submits the
//! request again with them through the hold to the engine that serves next:
//!
//! - a token request's generated tokens, every one its engine counted, in
//!   order (`GenerationRequest::generated_token_ids`);
//! - the stored steps of a video request's trajectory and the engine's
//!   record of where they lie (`Trajectory::denoised_steps`,
//!   `Trajectory::stored_layout`).
//!
//! These facts, with the request's seed and the position its contexts reached, are the
//! request's record (`specs/design.md` §2.2), which the daemon, the node's state-holding
//! process, holds for every request it serves: the request as its processing parsed it, its
//! committed tokens, its seed and its position (`CacheResume::num_computed_tokens`). The
//! engine states each step's committed tokens and positions in the request's events, which
//! the record follows: a published token (`Event::TextToken`) commits every position before
//! it, a step that commits prompt positions and publishes no token states them
//! (`Event::Commit`), and an admission states what its hit found (`Event::Scheduled`). The
//! engine that continues the request is passed the record and maps the blocks the buffer pool
//! keeps under its keys (the request's prefix and its previous life's private pages, which
//! `CacheResume` names): it computes again only the positions below the record's that it
//! finds no block for, and counts them (`uniserve_request_recomputed_tokens_total`). A record
//! crosses the daemon's exec with its response (`uniserve.handoff.ChatStream.request`), and
//! the next image's stream migrates from it as this one would have. The request's consumer reads one stream throughout
//! ([`RequestEvents`]): the new engine continues after the last token it
//! received and charges the request's whole usage, or continues the
//! trajectory from the stored step, and the daemon's detokenizer,
//! stop-string matcher and response assembly keep their state.
//!
//! A token request that scores its prompt (`prompt_logprobs`) and leaves
//! before its first token, in the middle of its prefill, received the scores
//! of the chunks its engine computed and no others. Its continuation asks
//! for the scores again: the next engine computes such a prompt from its
//! start, since a request that scores its prompt reads no cached prefix, and
//! scores every position again, in order; the stream passes on only the
//! positions after those the consumer received, so the consumer receives
//! each position once. A request that generated a token received every
//! position before it (an engine sends a chunk's scores before the token it
//! samples), and its continuation scores none.
//!
//! A request a prefill replica computed the prompt of migrates by a handoff
//! (`MigrationCause::Handoff`): the migratable event carries the KV the
//! replica lent (`Lend`), and the continuation, which names the lend, goes
//! to the decode replica the request's route named ([`Next`]), whose engine
//! imports the lent pages and generates from them.
//!
//! A migration caused by a drain or a handoff is not counted. A request survives
//! `max_migrations` migrations caused by losses of its workers or by failed
//! transfers between its worker groups, together, and fails on the next one:
//! a failed transfer leaves the engine serving, and the request's next attempt
//! may take the same path, so without the bound a copy that always fails
//! would resubmit it forever.
//!
//! The random stream of a migrated request continues as it began: every
//! request carries a seed from entry, its own or one drawn for it
//! (`api::input::request_seed`), and every draw of a token request follows
//! its seed and its token position alone; a latent encoding's posterior draw follows
//! the encoding's place among the request's encodings, which the request's
//! facts fix. A video request's draws follow its seed. The migrator gives a
//! video request the identity that keys its stored trajectories
//! (`Trajectory::id`) when it is first submitted.

use std::num::NonZeroU64;
use std::sync::Arc;
use std::task::{Context, Poll, ready};
use std::time::Instant;

use proto::request::{
    CacheResume, Event, GenerationRequest, Lend, MigrationCause, Request, RequestId,
};
use uniserve_core::Machine as _;
use uniserve_core::requests::{Input as RequestInput, Requests as CoreRequests};

use crate::engine::client::{EventStream, StateSeeds, StreamCancelCause, SubmitError};
use crate::engine::hold::RequestHold;

/// Where a request goes next: the hold of a replica's engine and the scheduler
/// of it the route names (`None` lets the engine choose).
#[derive(Clone)]
pub struct Next {
    pub hold: Arc<RequestHold>,
    pub scheduler: Option<u32>,
}

/// Where a request goes: the replica that computes its prompt, and the replica
/// that generates its tokens when that is another one, to which it is passed
/// off once its first token is sampled.
#[derive(Clone)]
pub struct Target {
    pub first: Next,
    pub decode: Option<Next>,
}

/// Submits the leader's requests and moves its token requests between
/// engines.
pub struct Migrator {
    hold: Arc<RequestHold>,
    /// Migrations caused by losses or failed transfers a request survives.
    max_migrations: u32,
}

impl Migrator {
    /// A migrator that submits through `hold`, under which a request survives
    /// `max_migrations` migrations caused by losses or failed transfers.
    pub fn new(hold: Arc<RequestHold>, max_migrations: u32) -> Self {
        Self {
            hold,
            max_migrations,
        }
    }

    /// Submits `request` through the hold to the engine's scheduler
    /// `scheduler`, the one the leader's routing program chose, and returns
    /// its events and the scheduler serving it, as `RequestHold::submit`
    /// does. A token request that resumes from its tokens, and a video
    /// request, are kept for a later migration, a token request with the seed it carries from entry
    /// (`api::input::request_seed`), so that its draws repeat on the engine
    /// that serves it next, and a video request with its trajectories'
    /// identity. A token request with a `decode` replica hands its KV off
    /// once its first token is sampled, and continues there.
    ///
    /// # Errors
    ///
    /// Fails as `RequestHold::submit` fails.
    pub async fn submit(
        &self,
        mut request: Request,
        scheduler: Option<u32>,
        decode: Option<Next>,
    ) -> Result<(RequestEvents, Option<u32>), SubmitError> {
        if let Request::Generation(generation) = &mut request {
            generation.transfer = decode.is_some();
        }
        if let Request::Diffusion(diffusion) = &mut request
            && diffusion.trajectory.id.is_none()
        {
            diffusion.trajectory.id = Some(trajectory_identity());
        }
        let record = request.clone();
        let (core, core_req_id) = init_core_requests(&record, 0);
        let (stream, scheduler) = self.hold.submit(request, scheduler).await?;
        let events = RequestEvents {
            stream,
            request: Some(record),
            core,
            core_req_id,
            num_computed_tokens: 0,
            hold: Some(Arc::clone(&self.hold)),
            decode,
            max_migrations: self.max_migrations,
            counted: 0,
            pending: None,
            resumed: false,
            scheduled: false,
            prompt_positions: 0,
            repeated_positions: 0,
            migrated_at: None,
            open: true,
        };
        Ok((events, scheduler))
    }
}

/// Initializes a verified [`CoreRequests`] state machine (`Requests.tla`, Q1–Q4) for `record`
/// starting at committed position `initial_pos` and mounts it onto the serving engine.
fn init_core_requests(record: &Request, initial_pos: u32) -> (CoreRequests, u64) {
    let mut core = CoreRequests::new([0]);
    let (id, prompt, seed, generated) = match record {
        Request::Generation(generation) => (
            generation.request_id.0.max(1),
            if generation.prompt_token_ids.is_empty() {
                vec![0]
            } else {
                generation.prompt_token_ids.clone()
            },
            generation.sampling.seed.unwrap_or(0),
            generation.generated_token_ids.clone(),
        ),
        Request::Diffusion(diff) => (
            diff.request_id.0.max(1),
            if diff.prompt_token_ids.is_empty() {
                vec![0]
            } else {
                diff.prompt_token_ids.clone()
            },
            diff.sampling.seed,
            Vec::new(),
        ),
    };
    let prompt_len = prompt.len();
    core.take(RequestInput::Admit {
        request: id,
        prompt,
        seed,
    });
    core.take(RequestInput::Mount { request: id });
    let prefix = (initial_pos as usize).min(prompt_len.saturating_sub(1));
    if prefix > 0 {
        core.take(RequestInput::Launch {
            request: id,
            count: prefix,
        });
        core.take(RequestInput::RankFinish {
            request: id,
            rank: 0,
        });
        core.take(RequestInput::ContextCommit { request: id });
        core.take(RequestInput::RecordCommitPosOnly { request: id });
    }
    for tok in generated {
        let count = core
            .records()
            .get(&id)
            .map_or(1, |r| r.pending().max(1));
        core.take(RequestInput::Launch { request: id, count });
        core.take(RequestInput::RankFinish {
            request: id,
            rank: 0,
        });
        core.take(RequestInput::ContextCommit { request: id });
        core.take(RequestInput::RecordCommitToken {
            request: id,
            token: tok,
            named_outputs: std::collections::BTreeMap::new(),
        });
    }
    while core.next().is_some() {}
    (core, id)
}

/// A new identity of a video request's stored trajectories: a random one, so
/// that no two requests of any daemon key their trajectories alike.
fn trajectory_identity() -> NonZeroU64 {
    loop {
        if let Some(identity) = NonZeroU64::new(uuid::Uuid::new_v4().as_u64_pair().0) {
            return identity;
        }
    }
}

/// What one step of a request's events resolved to; an event's tokens are
/// already kept as the request's facts.
#[derive(Debug)]
pub enum Step {
    /// One event ready for the consumer.
    Event(Event),
    /// The stream paused on a migratable boundary; call [`RequestEvents::migrate_pending`].
    Migrate,
    /// The stream ended.
    Ended,
}

/// Makes `record`, a request's record, the continuation `migration` submits, and returns it: a
/// token request with the tokens it committed and the position its contexts reached
/// (`num_computed_tokens`), its previous life's private pages named by `provenance` (none for a
/// request its engine did not admit) unless an earlier migration named them already; a video
/// request naming the trajectory steps its engine stored and its record of where they lie.
/// `kept` is the state an epoch change keeps of the requests in flight (`in_flight = keep`),
/// which the request continues with when the epoch that serves next computes other numerics.
/// The next migration continues from what this one submits.
fn continuation(
    record: &mut Request,
    migration: &Migration,
    kept: Option<StateSeeds>,
    provenance: Option<CacheResume>,
    num_computed_tokens: u32,
) -> Request {
    let cause = migration.cause;
    match record {
        Request::Generation(request) => {
            // A request that generated a token received its prompt's every score before it.
            // One that generated none keeps asking for them: it may have left in the
            // middle of its prefill, and `RequestEvents` passes on only the positions its
            // consumer did not receive.
            if !request.generated_token_ids.is_empty() {
                request.sampling.return_prompt_logprobs = false;
                request.sampling.n_prompt_logprobs = 0;
            }
            // A handoff's continuation imports what the prefill replica lent and hands
            // nothing off again; a later migration finds no lend, which its import ended.
            if cause == MigrationCause::Handoff {
                request.transfer = false;
            }
            request.lend = migration.lend.clone();
            reach(request, provenance, num_computed_tokens);
            // It reads the state it reached and publishes later pages
            // only to its private continuation: they are neither epoch's.
            if let Some(seeds) = kept.and_then(|kept| kept.prefix_seeds) {
                request.cache.state_seeds = seeds;
                request.cache.write = false;
            }
            tracing::info!(
                ?cause,
                generated = request.generated_token_ids.len(),
                num_computed_tokens,
                "a request migrated to the engine that serves next"
            );
        }
        Request::Diffusion(request) => {
            // The stored steps are named in the trajectory, keyed by what the engine that stored
            // them computes: the next engine reads them when it computes the same, or when an
            // epoch change keeps the state the request reached (`kept`), whatever its parallel
            // configuration, from where the layout says the pages lie. A migration that stored
            // none leaves the trajectory the request named before, which is the same at that
            // step whenever it is read.
            if migration.denoised_steps > 0 {
                let trajectory = &mut request.trajectory;
                trajectory.denoised_steps = migration.denoised_steps;
                trajectory.state_seed = kept.and_then(|kept| kept.latent_seed);
                trajectory
                    .stored_layout
                    .clone_from(&migration.stored_layout);
            }
            tracing::info!(
                ?cause,
                denoised_steps = request.trajectory.denoised_steps,
                stored = migration.denoised_steps > 0,
                "a video request migrated to the engine that serves next"
            );
        }
    }
    record.clone()
}

/// States in a token request's record the private pages its previous life computed, by
/// `provenance` unless an earlier life named them already, and the position its contexts
/// reached, `num_computed_tokens`, which never goes back.
fn reach(
    request: &mut GenerationRequest,
    provenance: Option<CacheResume>,
    num_computed_tokens: u32,
) {
    if request.cache.resume.is_none() {
        request.cache.resume = provenance;
    }
    if let Some(resume) = &mut request.cache.resume {
        resume.num_computed_tokens = resume.num_computed_tokens.max(num_computed_tokens);
    }
}

/// Why a request left its engine, and what the engine stored of it
/// (`Event::Migratable`).
struct Migration {
    cause: MigrationCause,
    /// How many steps of a video request's trajectory its engine stored when
    /// it ended the request at a step boundary; zero when it stored none, as
    /// the request interface states none.
    denoised_steps: u32,
    /// Where the engine put the stored trajectory's pages and how each stored
    /// rank laid its part out (`Trajectory::stored_layout`); opaque to the
    /// daemon.
    stored_layout: Vec<u8>,
    /// The KV a prefill replica lent at a handoff, which the continuation
    /// imports.
    lend: Option<Lend>,
}

/// What the next `recv` or `migrate_pending` carries out.
enum Pending {
    /// The request left its engine.
    Migration(Migration),
}

/// One request's events across the engines that serve it.
///
/// It offers what an `EventStream` offers, as the API server's [`Events`]. An
/// `Event::Migratable` never reaches its consumer: the stream submits the
/// request again and goes on with the next engine's events, or ends with an
/// `Event::Error` when the request does not migrate. Dropping it before its
/// terminal event cancels the request on the engine that serves it.
pub struct RequestEvents {
    /// The events of the engine that serves the request now.
    stream: EventStream,
    /// The request's record: the request as last submitted, with the tokens it committed or the
    /// trajectory steps an engine stored; `None` for a request that does not resume, and once
    /// the request ended or was cancelled.
    request: Option<Request>,
    /// Verified core `Requests` machine (`uniserve-core`, `Requests.tla`, Q1–Q4) tracking the
    /// daemon's durable request record across steps, engine losses, and daemon `exec`.
    core: CoreRequests,
    /// Request identifier inside [`Self::core`].
    core_req_id: u64,
    /// The positions the request's contexts reached, as its engines stated them: every position
    /// before its last committed token, the prompt positions a step committed, what an
    /// admission's hit found. The record states it (`CacheResume::num_computed_tokens`) once
    /// the request migrates or crosses an exec.
    num_computed_tokens: u32,
    /// The hold the request migrates through; `None` for a request this
    /// process took over, which the engine that serves it admitted.
    hold: Option<Arc<RequestHold>>,
    /// The decode replica a handoff continues the request on.
    decode: Option<Next>,
    max_migrations: u32,
    /// Migrations counted against `max_migrations` so far: those caused by
    /// losses and by failed transfers.
    counted: u32,
    /// A migration or a refusal `poll_step` met, which the next `recv` or
    /// `migrate_pending` carries out.
    pending: Option<Pending>,
    /// Whether the stream resumed on another engine, whose scheduling event
    /// repeats one the consumer received. A migration that happened *before*
    /// the consumer received any scheduling event leaves this false: the
    /// engine that serves next states the request's scheduling for the first
    /// time, and skipping it would leave the consumer with a token and no
    /// output to put it in.
    resumed: bool,
    /// Whether the consumer received the request's scheduling event. What a
    /// migration skips is decided from this, because it is a fact about what
    /// the consumer read, not about which engine sent it.
    scheduled: bool,
    /// The prompt positions whose scores the consumer received, from every
    /// engine that served the request.
    prompt_positions: usize,
    /// The positions the engine serving now scores that the consumer received
    /// from one before it: an engine scores a continuation's prompt from its
    /// first scored position again, and the stream drops these first ones.
    repeated_positions: usize,
    /// When the request's last migration began, until the engine that serves
    /// it next delivers its first token.
    migrated_at: Option<Instant>,
    /// Whether the request may still be cancelled.
    open: bool,
}

impl Migrator {
    /// The events of a request this process takes over from the image before its exec: the
    /// engine's stream `stream`, which goes on after the `consumed` events the previous
    /// consumer reached, with the request's `record` that image held. A request with its
    /// record migrates through this migrator's hold as one submitted here does; one without it
    /// (an image that passed none over) ends with its engine.
    #[cfg(test)]
    pub(crate) fn take_over(
        &self,
        stream: EventStream,
        consumed: u64,
        record: Option<Request>,
    ) -> RequestEvents {
        let num_computed_tokens = match &record {
            Some(Request::Generation(request)) => request
                .cache
                .resume
                .map_or(0, |resume| resume.num_computed_tokens),
            Some(Request::Diffusion(_)) | None => 0,
        };
        let (core, core_req_id) = match &record {
            Some(rec) => init_core_requests(rec, num_computed_tokens),
            None => (CoreRequests::new([0]), 0),
        };
        RequestEvents {
            stream,
            hold: record.as_ref().map(|_| Arc::clone(&self.hold)),
            request: record,
            core,
            core_req_id,
            num_computed_tokens,
            decode: None,
            max_migrations: self.max_migrations,
            counted: 0,
            pending: None,
            resumed: consumed > 0,
            scheduled: consumed > 0,
            prompt_positions: 0,
            repeated_positions: 0,
            migrated_at: None,
            open: true,
        }
    }
}

impl RequestEvents {
    /// Receives the next event, carrying out any migration on the way;
    /// `None` once the request ended.
    async fn next_event(&mut self) -> Option<Event> {
        loop {
            if let Some(pending) = self.pending.take() {
                match self.carry_out(pending).await {
                    Ok(()) => continue,
                    Err(event) => return self.deliver(Some(event)),
                }
            }
            match self.stream.recv().await {
                Some(event) => {
                    if let Some(event) = self.pends(event) {
                        return self.deliver(Some(event));
                    }
                }
                None => return self.deliver(None),
            }
        }
    }

    /// Takes `event` as a migration or a refusal to route again when it is one, and returns
    /// what the consumer receives of it otherwise ([`Self::unrepeated`]).
    fn pends(&mut self, event: Event) -> Option<Event> {
        match event {
            Event::Migratable {
                cause,
                denoised_steps,
                stored_layout,
                lend,
            } => {
                self.pending = Some(Pending::Migration(Migration {
                    cause,
                    denoised_steps,
                    stored_layout,
                    lend,
                }));
                None
            }
            // The record's alone: its consumer reads tokens and scores.
            Event::Commit {
                num_computed_tokens,
            } => {
                self.reach(num_computed_tokens);
                None
            }
            event => self.unrepeated(event),
        }
    }

    /// Carries out `pending`.
    async fn carry_out(&mut self, pending: Pending) -> Result<(), Event> {
        match pending {
            Pending::Migration(migration) => self.migrate(migration).await,
        }
    }

    /// What the consumer receives of `event`, less what it received from an
    /// engine before: nothing of a resumed request's scheduling it read, and of
    /// a continuation's prompt scores the positions after those it received,
    /// nothing when it received all of the event's.
    fn unrepeated(&mut self, event: Event) -> Option<Event> {
        match event {
            Event::Scheduled { .. } if self.resumed && self.scheduled => {
                self.resumed = false;
                None
            }
            Event::PromptLogprobs { mut positions } if self.repeated_positions > 0 => {
                let repeated = self.repeated_positions.min(positions.len());
                self.repeated_positions -= repeated;
                positions.drain(..repeated);
                (!positions.is_empty()).then_some(Event::PromptLogprobs { positions })
            }
            event => Some(event),
        }
    }

    /// Goes on with `stream`, the events of the engine that serves the
    /// request from here on, which scores again every prompt position the
    /// consumer received (`repeated_positions`).
    fn continue_on(&mut self, stream: EventStream) {
        self.stream = stream;
        self.repeated_positions = self.prompt_positions;
    }

    /// Hands `event` to the consumer, keeping the tokens it carries.
    fn deliver(&mut self, event: Option<Event>) -> Option<Event> {
        match &event {
            Some(event) => self.observe(event),
            None => self.finish(),
        }
        event
    }

    /// Keeps the tokens of `event` and counts the prompt positions it scores,
    /// and finishes on a terminal event.
    fn observe(&mut self, event: &Event) {
        match event {
            Event::Scheduled { cached_tokens, .. } => {
                self.scheduled = true;
                self.reach(u32::try_from(*cached_tokens).unwrap_or(u32::MAX));
            }
            Event::PromptLogprobs { positions } => self.prompt_positions += positions.len(),
            Event::TextToken { id, .. } => self.keep(&[*id]),
            event if event.is_terminal() => self.finish(),
            _ => {}
        }
    }

    /// Appends generated tokens to the request a migration submits; the
    /// first after a migration ends its wait, which is logged.
    fn keep(&mut self, ids: &[u32]) {
        if let Some(migrated_at) = self.migrated_at.take() {
            tracing::info!(
                wait_ms = migrated_at.elapsed().as_millis() as u64,
                "a migrated request generates on the engine that serves it"
            );
        }
        if let Some(Request::Generation(request)) = &mut self.request {
            request.generated_token_ids.extend_from_slice(ids);
            // A committed token's every position before it is computed.
            let context = request.prompt_token_ids.len() + request.generated_token_ids.len();
            let position = u32::try_from(context.saturating_sub(1)).unwrap_or(u32::MAX);
            self.num_computed_tokens = self.num_computed_tokens.max(position);
        }
        if self.core_req_id != 0 {
            for &tok in ids {
                let count = self
                    .core
                    .records()
                    .get(&self.core_req_id)
                    .map_or(1, |r| r.pending().max(1));
                self.core.take(RequestInput::Launch {
                    request: self.core_req_id,
                    count,
                });
                self.core.take(RequestInput::RankFinish {
                    request: self.core_req_id,
                    rank: 0,
                });
                self.core.take(RequestInput::ContextCommit {
                    request: self.core_req_id,
                });
                self.core.take(RequestInput::RecordCommitToken {
                    request: self.core_req_id,
                    token: tok,
                    named_outputs: std::collections::BTreeMap::new(),
                });
            }
            while self.core.next().is_some() {}
            debug_assert!(self.core.check().is_ok());
        }
    }

    /// Keeps that the request's contexts reached `position`: positions never go back, since
    /// the record states only what an engine committed.
    fn reach(&mut self, position: u32) {
        self.num_computed_tokens = self.num_computed_tokens.max(position);
        if self.core_req_id != 0 {
            let (cur, total) = self
                .core
                .records()
                .get(&self.core_req_id)
                .map_or((0, 0), |r| (r.rec_pos, r.total_len()));
            let target = (self.num_computed_tokens as usize).min(total.saturating_sub(1));
            if target > cur {
                self.core.take(RequestInput::Launch {
                    request: self.core_req_id,
                    count: target - cur,
                });
                self.core.take(RequestInput::RankFinish {
                    request: self.core_req_id,
                    rank: 0,
                });
                self.core.take(RequestInput::ContextCommit {
                    request: self.core_req_id,
                });
                self.core.take(RequestInput::RecordCommitPosOnly {
                    request: self.core_req_id,
                });
                while self.core.next().is_some() {}
                debug_assert!(self.core.check().is_ok());
            }
        }
    }

    /// Read-only view of the daemon's verified [`CoreRequests`] machine (`Requests.tla`, Q1–Q4).
    pub fn core_requests(&self) -> &CoreRequests {
        &self.core
    }

    /// Closes generation after the tokens received, as
    /// `EventStream::cancel_at_consumed_prefix` does; a request whose
    /// migration is pending is not submitted again.
    fn close(&mut self, cause: StreamCancelCause) {
        self.open = false;
        self.request = None;
        self.stream.cancel_at_consumed_prefix(cause);
    }

    /// Submits the request again, with its generated tokens or the
    /// trajectory steps the engine stored, to the engine that serves next,
    /// and goes on with that engine's events.
    ///
    /// # Errors
    ///
    /// Returns the terminal event the consumer receives instead: the
    /// request does not resume, was cancelled, lost its engine more often
    /// than it may, or could not be submitted again.
    async fn migrate(&mut self, migration: Migration) -> Result<(), Event> {
        let cause = migration.cause;
        let started = Instant::now();
        tracing::info!(
            ?cause,
            request = self.stream.id().0,
            "a response migrates to the engine that serves it now"
        );
        let failed = |message: String| Event::Error { message };
        if !self.open {
            return Err(failed(
                "the request was cancelled while it migrated".to_owned(),
            ));
        }
        let (Some(request), Some(hold)) = (&mut self.request, &mut self.hold) else {
            return Err(failed(
                "the request's engine stopped serving it, and it does not migrate".to_owned(),
            ));
        };
        // A loss and a failed transfer are failures the next attempt may meet
        // again; a drain and a handoff are the deployment's own decisions.
        if matches!(cause, MigrationCause::Loss | MigrationCause::Transfer) {
            if self.counted >= self.max_migrations {
                return Err(failed(format!(
                    "the request's workers were lost or its transfers failed {} times",
                    self.counted + 1
                )));
            }
            self.counted += 1;
        }
        // A handoff continues on the decode replica its route named, which serves the request
        // from then on; any other migration on the replica that served it.
        let (hold, scheduler) = match (cause, self.decode.take()) {
            (MigrationCause::Handoff, Some(next)) => {
                *hold = Arc::clone(&next.hold);
                (next.hold, next.scheduler)
            }
            (_, decode) => {
                self.decode = decode;
                (Arc::clone(hold), None)
            }
        };
        // A request an epoch change moves to an epoch computing other
        // numerics continues with the state it reached (`in_flight = keep`).
        let previous_epoch = (cause == MigrationCause::Drain).then(|| self.stream.epoch());
        // Admission resolves the current owner first. After a daemon handoff
        // that owner supplies both the engine and the continuation's state.
        // The request waits as every held submission does (`RequestHold`): until
        // an engine serves, however long the deployment takes to start one (a
        // relaunch captures every graph again), or until the hold closes because
        // no engine will serve, which fails it with the reason. Its client bounds
        // the wait too: a disconnect drops these events and cancels it.
        let (client, kept) = hold
            .ready(previous_epoch)
            .await
            .map_err(|error| failed(format!("the request could not migrate: {error}")))?;
        let continuation = continuation(
            request,
            &migration,
            kept,
            self.stream.cache_resume(),
            self.num_computed_tokens,
        );
        // The continuation of a drain or a loss names no scheduler: the next engine's are of
        // another epoch, not the ones the routing program chose among, and its least loaded
        // takes it. A handoff's continuation goes to the decode scheduler its route named.
        let (stream, _scheduler) = client
            .submit(continuation, scheduler)
            .await
            .map_err(|error| failed(format!("the request could not migrate: {error}")))?;
        // The previous engine's stream ended with its migratable event.
        self.continue_on(stream);
        if self.core_req_id != 0 {
            self.core.take(RequestInput::LoseEngine);
            self.core.take(RequestInput::RestartEngine);
            self.core.take(RequestInput::Mount {
                request: self.core_req_id,
            });
            while self.core.next().is_some() {}
            debug_assert!(self.core.check().is_ok());
        }
        // Whether the next engine's scheduling repeats one the consumer read
        // is not knowable here — an engine lost before it scheduled anything
        // leaves the next engine's first scheduling the only one the consumer
        // will ever see — so `unrepeated` responds to it from what the consumer read.
        self.resumed = true;
        self.migrated_at = Some(started);
        Ok(())
    }

    /// Ends the stream on its side.
    fn finish(&mut self) {
        if self.core_req_id != 0 && self.open {
            if let Some(rec) = self.core.records().get(&self.core_req_id)
                && rec.step.is_none()
                && rec.pending() > 0
            {
                let count = rec.pending();
                self.core.take(RequestInput::Launch {
                    request: self.core_req_id,
                    count,
                });
                self.core.take(RequestInput::RankFinish {
                    request: self.core_req_id,
                    rank: 0,
                });
                self.core.take(RequestInput::ContextCommit {
                    request: self.core_req_id,
                });
            }
            self.core.take(RequestInput::RecordFinish {
                request: self.core_req_id,
                named_outputs: std::collections::BTreeMap::new(),
            });
            while self.core.next().is_some() {}
            debug_assert!(self.core.check().is_ok());
        }
        self.open = false;
        self.request = None;
    }
}

impl RequestEvents {
    /// Polls for the next event, migration boundary, or stream end.
    pub fn poll_step(&mut self, cx: &mut Context<'_>) -> Poll<Step> {
        loop {
            if self.pending.is_some() {
                return Poll::Ready(Step::Migrate);
            }
            match ready!(self.stream.poll_recv(cx)) {
                Some(event) => {
                    if let Some(event) = self.pends(event) {
                        self.observe(&event);
                        return Poll::Ready(Step::Event(event));
                    }
                }
                None => {
                    self.finish();
                    return Poll::Ready(Step::Ended);
                }
            }
        }
    }

    /// Receives the next event, transparently migrating across engine boundaries.
    pub async fn recv(&mut self) -> Option<Event> {
        self.next_event().await
    }

    /// Executes a pending migration discovered by [`Self::poll_step`].
    pub async fn migrate_pending(&mut self) -> Result<(), Event> {
        match self.pending.take() {
            Some(pending) => self.carry_out(pending).await,
            None => Ok(()),
        }
    }

    /// Acknowledges all prefix events consumed so far.
    pub fn acknowledge_consumed_prefix(&mut self) {
        self.stream.acknowledge_consumed_prefix();
    }

    /// Stops generation at the consumed prefix because a stop string matched.
    pub fn stop_at_consumed_prefix(&mut self) {
        self.close(StreamCancelCause::StopStringMatched);
    }

    /// Cancels the stream on consumer disconnect.
    pub fn cancel(&mut self) {
        self.close(StreamCancelCause::DroppedStream);
    }

    /// Detaches the stream for daemon hot-restart handoff.
    pub fn hand_over(&mut self) {
        self.open = false;
        self.request = None;
        self.stream.hand_over();
    }

    /// Returns the active engine request identifier if still open.
    pub fn engine_request_id(&self) -> Option<RequestId> {
        self.open.then(|| self.stream.engine_id()).flatten()
    }

    /// Returns `(consumed_events, generated_tokens)`.
    pub fn progress(&self) -> (u64, u64) {
        let tokens = match &self.request {
            Some(Request::Generation(generation)) => generation.generated_token_ids.len() as u64,
            Some(Request::Diffusion(_)) | None => 0,
        };
        (self.stream.consumed(), tokens)
    }

    /// Returns the acknowledgement state for handoff.
    pub fn acknowledgement(&self) -> Option<proto::handoff::Acknowledgement> {
        self.stream.acknowledgement()
    }

    /// Encodes the resumable request record for handoff.
    pub fn record(&self) -> Option<Vec<u8>> {
        // The record is the request interface's own message, the one the handoff schema names
        // (`uniserve.request.Request`), stating the private pages and the position reached.
        let mut record = self.request.clone()?;
        if let Request::Generation(request) = &mut record {
            reach(
                request,
                self.stream.cache_resume(),
                self.num_computed_tokens,
            );
        }
        Some(prost::Message::encode_to_vec(&record.to_wire()))
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use proto::request::{
        DiffusionRequest, DiffusionSamplingParams, PositionLogprobs, SamplingParams, TokenLogprob,
        Trajectory,
    };

    use super::*;
    use crate::engine::client::EngineClient;
    use crate::engine::hold::HoldTarget;
    use crate::test_support::{Arrival, scripted_client};

    /// A text request of a four-token prompt that generates `max_tokens`
    /// tokens.
    fn request(max_tokens: usize) -> GenerationRequest {
        GenerationRequest {
            trace: 0,
            request_id: Default::default(),
            prompt_token_ids: vec![1, 2, 3, 4],
            multimodal_inputs: Default::default(),
            sampling: SamplingParams::default(),
            max_und_tokens: max_tokens,
            include_stop_token: false,
            stop_strings: Vec::new(),
            stop_token_ids: Vec::new(),
            priority: 0,
            cache: Default::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: None,
        }
    }

    /// A video request of a two-token prompt, whose trajectory is `trajectory`.
    fn video(trajectory: Trajectory) -> DiffusionRequest {
        DiffusionRequest {
            trace: 0,
            request_id: Default::default(),
            prompt_token_ids: vec![1, 2],
            conditioning: Vec::new(),
            conditions: Vec::new(),
            media: Vec::new(),
            priority: 0,
            sampling: DiffusionSamplingParams {
                num_frames: 25,
                video_units: 1,
                seed: 3,
                width: 64,
                height: 32,
                condition_rows: 0,
            },
            trajectory,
            encoder_inputs: None,
        }
    }

    /// The migratable end an engine states for `cause`, storing `steps`
    /// trajectory steps laid out as `layout`.
    fn migratable(cause: MigrationCause, steps: u32, layout: &[u8]) -> Event {
        Event::Migratable {
            cause,
            denoised_steps: steps,
            stored_layout: layout.to_vec(),
            lend: None,
        }
    }

    /// A finish of `completion_tokens` tokens.
    fn finished(completion_tokens: usize) -> Event {
        Event::Finished {
            reason: proto::request::FinishReason::MaxTokens,
            stop_reason: None,
            prompt_tokens: 4,
            completion_tokens,
        }
    }

    /// An engine of epoch `epoch` that ends every request it is given as
    /// migratable for `cause`, storing nothing.
    fn migrating(epoch: u64, cause: MigrationCause) -> Arc<EngineClient> {
        Arc::new(scripted_client(epoch, move |_| vec![migratable(cause, 0, &[])]).0)
    }

    /// A scripted client that generates remaining tokens up to `max_und_tokens` and finishes.
    fn client() -> Arc<EngineClient> {
        Arc::new(
            scripted_client(2, |arrival| match arrival {
                Arrival::Submitted(Request::Generation(req)) => {
                    let already = req.generated_token_ids.len();
                    let remaining = req.max_und_tokens.saturating_sub(already);
                    let mut out = Vec::with_capacity(remaining + 2);
                    out.push(scheduling());
                    for i in 0..remaining {
                        out.push(Event::TextToken {
                            id: u32::from(b'a') + ((already + i) as u32 % 26),
                            logprob: None,
                        });
                    }
                    out.push(finished(req.max_und_tokens));
                    out
                }
                _ => Vec::new(),
            })
            .0,
        )
    }

    /// A request whose engine drains goes on on the engine that serves next:
    /// its consumer reads every token it generates, one scheduling event,
    /// and a finish that charges its whole usage.
    #[tokio::test]
    async fn a_drained_engines_request_continues_on_the_next_engine() {
        let hold = Arc::new(RequestHold::new());
        let (first, _) = scripted_client(1, |_| {
            let mut out = vec![scheduling()];
            for i in 0..5u32 {
                out.push(Event::TextToken {
                    id: u32::from(b'a') + i,
                    logprob: None,
                });
            }
            out.push(migratable(MigrationCause::Drain, 0, &[]));
            out
        });
        hold.set_target(HoldTarget::Engine(Arc::new(first)));
        let migrator = Migrator::new(Arc::clone(&hold), 0);
        let (mut events, _) = migrator
            .submit(Request::Generation(Box::new(request(200))), None, None)
            .await
            .unwrap();

        let (mut tokens, mut scheduled) = (0, 0);
        while tokens < 5 {
            match events.recv().await {
                Some(Event::TextToken { .. }) => tokens += 1,
                Some(Event::Scheduled { .. }) => scheduled += 1,
                Some(_) => {}
                None => panic!("the request ended before its engine drained"),
            }
        }
        hold.set_target(HoldTarget::Engine(client()));

        let finished = loop {
            match events.recv().await {
                Some(Event::TextToken { .. }) => tokens += 1,
                Some(Event::Scheduled { .. }) => scheduled += 1,
                Some(event @ Event::Finished { .. }) => break event,
                Some(event) if event.is_terminal() => panic!("{event:?}"),
                Some(_) => {}
                None => panic!("the request ended without a finish"),
            }
        };
        assert_eq!(tokens, 200);
        assert_eq!(scheduled, 1, "the resumed scheduling is not repeated");
        assert!(
            matches!(
                finished,
                Event::Finished {
                    prompt_tokens: 4,
                    completion_tokens: 200,
                    ..
                }
            ),
            "{finished:?}"
        );
    }

    /// The scores an engine sends for the prompt positions `positions` (indices into `prompt`),
    /// each led by the token it scores.
    fn scores(prompt: &[u32], positions: std::ops::Range<usize>) -> Event {
        let scored = prompt[positions].iter().map(|&token_id| PositionLogprobs {
            entries: vec![TokenLogprob {
                token_id,
                logprob: -1.0,
                rank: 1,
            }],
        });
        Event::PromptLogprobs {
            positions: scored.collect(),
        }
    }

    /// The scheduling of a request that found nothing cached.
    fn scheduling() -> Event {
        Event::Scheduled {
            queued_at: 1.0,
            scheduled_at: 2.0,
            cached_tokens: 0,
        }
    }

    /// The token request the scripted engine `engine` was submitted.
    fn submitted(engine: &crate::test_support::ScriptedEngine) -> Box<GenerationRequest> {
        match engine.submitted.try_recv() {
            Ok(Request::Generation(request)) => request,
            other => panic!("the engine took no token request: {other:?}"),
        }
    }

    /// A request that scores its prompt and leaves its engine in the middle of its prefill, as
    /// a drain's deadline or a preemption ends it, keeps asking for the scores: the next engine
    /// scores the prompt from its start again, in chunks of its own, and the consumer receives
    /// each position once and in order, so its decoder starts the response and finishes it.
    #[tokio::test]
    async fn a_request_that_leaves_in_its_prefill_receives_every_prompt_score_once() {
        let prompt: Vec<u32> = b"abcdefgh".iter().copied().map(u32::from).collect();

        // The first engine sends the scores of its first chunk, positions 1 to 4, and drains.
        let hold = Arc::new(RequestHold::new());
        let sent = prompt.clone();
        let (first, _) = scripted_client(1, move |_| {
            vec![
                scheduling(),
                scores(&sent, 1..3),
                scores(&sent, 3..5),
                migratable(MigrationCause::Drain, 0, &[]),
            ]
        });
        hold.set_target(HoldTarget::Engine(Arc::new(first)));
        let mut asking = request(1);
        asking.prompt_token_ids = prompt.clone();
        asking.sampling.return_prompt_logprobs = true;
        asking.sampling.n_prompt_logprobs = 2;
        let migrator = Migrator::new(Arc::clone(&hold), 0);
        let (mut events, _) = migrator
            .submit(Request::Generation(Box::new(asking)), None, None)
            .await
            .unwrap();

        // The next engine scores every position again, three at a time, when the continuation
        // asks for the scores, as an engine does.
        let sent = prompt.clone();
        let (next, next_engine) = scripted_client(2, move |arrival| {
            let asks = matches!(
                arrival,
                Arrival::Submitted(Request::Generation(request))
                    if request.sampling.prompt_logprobs_requested()
            );
            let mut events = vec![scheduling()];
            if asks {
                events.extend([
                    scores(&sent, 1..4),
                    scores(&sent, 4..7),
                    scores(&sent, 7..8),
                ]);
            }
            events.push(Event::TextToken {
                id: u32::from(b'z'),
                logprob: None,
            });
            events.push(finished(1));
            events
        });
        hold.set_target(HoldTarget::Engine(Arc::new(next)));

        let mut received = Vec::new();
        let mut generated = Vec::new();
        let mut finish_reason = None;
        while let Some(event) = events.recv().await {
            match &event {
                Event::PromptLogprobs { positions } => {
                    let leading = positions
                        .iter()
                        .map(|position| position.entries[0].token_id);
                    received.extend(leading);
                }
                Event::TextToken { id, .. } => generated.push(*id),
                Event::Finished { reason, .. } => finish_reason = Some(reason.clone()),
                _ => {}
            }
            if event.is_terminal() {
                break;
            }
        }

        assert_eq!(received, prompt[1..], "every position once, in order");
        assert_eq!(generated, vec![u32::from(b'z')]);
        assert_eq!(finish_reason, Some(proto::request::FinishReason::MaxTokens));
        let continued = submitted(&next_engine);
        assert!(continued.generated_token_ids.is_empty());
        assert_eq!(continued.sampling.n_prompt_logprobs, 2);
        assert!(continued.sampling.return_prompt_logprobs);
    }

    /// A request that generated a token before it left received its prompt's every score
    /// before that token, and its continuation, which resumes from the token, asks for none.
    #[tokio::test]
    async fn a_request_that_generated_a_token_asks_no_prompt_scores_again() {
        let prompt: Vec<u32> = b"abcd".iter().copied().map(u32::from).collect();
        let hold = Arc::new(RequestHold::new());
        let sent = prompt.clone();
        let (first, _) = scripted_client(1, move |_| {
            vec![
                scheduling(),
                scores(&sent, 1..4),
                Event::TextToken {
                    id: u32::from(b'y'),
                    logprob: None,
                },
                migratable(MigrationCause::Drain, 0, &[]),
            ]
        });
        hold.set_target(HoldTarget::Engine(Arc::new(first)));
        let mut asking = request(2);
        asking.prompt_token_ids = prompt;
        asking.sampling.return_prompt_logprobs = true;
        let migrator = Migrator::new(Arc::clone(&hold), 0);
        let (mut events, _) = migrator
            .submit(Request::Generation(Box::new(asking)), None, None)
            .await
            .unwrap();
        let (next, next_engine) = scripted_client(2, |_| {
            vec![
                Event::TextToken {
                    id: u32::from(b'z'),
                    logprob: None,
                },
                finished(2),
            ]
        });
        hold.set_target(HoldTarget::Engine(Arc::new(next)));

        let mut scored = 0;
        loop {
            match events.recv().await {
                Some(Event::PromptLogprobs { positions }) => scored += positions.len(),
                Some(event) if event.is_terminal() => break,
                Some(_) => {}
                None => panic!("the request ended without a finish"),
            }
        }
        assert_eq!(scored, 3);
        let continued = submitted(&next_engine);
        assert_eq!(continued.generated_token_ids, [u32::from(b'y')]);
        assert!(!continued.sampling.prompt_logprobs_requested());
    }

    /// A request whose engine was lost before it sent any scheduling reads
    /// the next engine's scheduling: the repeat a migration removes is one
    /// the consumer already read, and a consumer that read none has no output
    /// to put a generated token in.
    #[tokio::test]
    async fn a_resumed_stream_keeps_the_scheduling_its_consumer_never_read() {
        let hold = Arc::new(RequestHold::new());
        hold.set_target(HoldTarget::Engine(migrating(1, MigrationCause::Loss)));
        let migrator = Migrator::new(Arc::clone(&hold), 1);
        let (mut events, _) = migrator
            .submit(Request::Generation(Box::new(request(1))), None, None)
            .await
            .unwrap();

        let scheduling = || Event::Scheduled {
            queued_at: 1.0,
            scheduled_at: 2.0,
            cached_tokens: 0,
        };
        let (next, _) = scripted_client(1, move |_| {
            vec![
                scheduling(),
                Event::TextToken {
                    id: u32::from(b'a'),
                    logprob: None,
                },
                finished(1),
            ]
        });
        hold.set_target(HoldTarget::Engine(Arc::new(next)));
        assert!(
            matches!(events.recv().await, Some(Event::Scheduled { .. })),
            "the next engine's scheduling is the first the consumer reads, not a repeat"
        );
        assert!(matches!(events.recv().await, Some(Event::TextToken { .. })));
        assert!(matches!(events.recv().await, Some(Event::Finished { .. })));
    }

    /// A request whose engine was lost waits in the hold for as long as the
    /// deployment takes to put another engine in front of it — a relaunch
    /// captures every graph again, which takes minutes — and then continues on
    /// that engine to its last token: a held request is bounded by its client
    /// and by the hold closing, never by a clock of its own.
    #[tokio::test]
    async fn a_lost_engines_request_waits_through_a_slow_relaunch() {
        let hold = Arc::new(RequestHold::new());
        hold.set_target(HoldTarget::Engine(migrating(1, MigrationCause::Loss)));
        let migrator = Migrator::new(Arc::clone(&hold), 3);
        let (mut events, _) = migrator
            .submit(Request::Generation(Box::new(request(8))), None, None)
            .await
            .unwrap();
        hold.set_target(HoldTarget::Holding);

        // Ten minutes pass on the paused clock with no engine serving: longer
        // than any engine's start.
        tokio::time::pause();
        let waiting = tokio::spawn(async move {
            let first = events.recv().await;
            (first, events)
        });
        tokio::time::sleep(Duration::from_secs(600)).await;
        assert!(
            !waiting.is_finished(),
            "the request stopped waiting while the deployment had no engine"
        );

        tokio::time::resume();
        hold.set_target(HoldTarget::Engine(client()));
        let (first, mut events) = waiting.await.unwrap();
        let mut tokens = usize::from(matches!(first, Some(Event::TextToken { .. })));
        let finished = loop {
            match events.recv().await {
                Some(Event::TextToken { .. }) => tokens += 1,
                Some(event @ Event::Finished { .. }) => break event,
                Some(event) if event.is_terminal() => panic!("{event:?}"),
                Some(_) => {}
                None => panic!("the request ended without a finish"),
            }
        };
        assert_eq!(tokens, 8);
        assert!(
            matches!(
                finished,
                Event::Finished {
                    completion_tokens: 8,
                    ..
                }
            ),
            "{finished:?}"
        );
    }

    /// A request survives `max_migrations` migrations caused by losses or
    /// failed transfers, together, and fails on the next.
    #[tokio::test]
    async fn losses_and_failed_transfers_beyond_the_limit_fail_the_request() {
        for cause in [MigrationCause::Loss, MigrationCause::Transfer] {
            let hold = Arc::new(RequestHold::new());
            hold.set_target(HoldTarget::Engine(migrating(1, cause)));
            let migrator = Migrator::new(Arc::clone(&hold), 0);
            let (mut events, _) = migrator
                .submit(Request::Generation(Box::new(request(8))), None, None)
                .await
                .unwrap();
            match events.recv().await {
                Some(Event::Error { message }) => {
                    assert!(message.contains("failed 1 times"), "{cause:?}: {message}")
                }
                other => panic!("expected the {cause:?} to fail the request, got {other:?}"),
            }
        }
    }

    /// The continuation of a video request the engine of epoch 1 ends with
    /// `migration`, migrating to an engine that records it, under a hold that
    /// keeps `kept`.
    async fn continuation(
        trajectory: Trajectory,
        migration: Event,
        kept: Option<StateSeeds>,
    ) -> (Trajectory, Trajectory) {
        let hold = Arc::new(RequestHold::new());
        let (first, first_engine) = scripted_client(1, move |_| vec![migration.clone()]);
        hold.set_target(HoldTarget::Engine(Arc::new(first)));
        if let Some(kept) = kept {
            hold.keep(kept);
        }
        let migrator = Migrator::new(Arc::clone(&hold), 1);
        let (mut events, _) = migrator
            .submit(Request::Diffusion(Box::new(video(trajectory))), None, None)
            .await
            .unwrap();

        let (next, next_engine) = scripted_client(2, |_| vec![finished(0)]);
        hold.set_target(HoldTarget::Engine(Arc::new(next)));
        assert!(matches!(events.recv().await, Some(Event::Finished { .. })));
        let submitted =
            |engine: &crate::test_support::ScriptedEngine| match engine.submitted.recv().unwrap() {
                Request::Diffusion(request) => request.trajectory,
                Request::Generation(_) => panic!("a video request migrates as one"),
            };
        (submitted(&first_engine), submitted(&next_engine))
    }

    /// A video request leaves its engine naming the trajectory steps the
    /// engine stored and where they lie: it is submitted again with them and
    /// its trajectory's identity, reading the stored trajectory under the next
    /// epoch's own latent seed, or under the drained epoch's when an epoch
    /// change keeps the state of the requests in flight. A migration that
    /// stored nothing submits the request naming what it named before.
    #[tokio::test]
    async fn a_video_request_migrates_with_the_steps_its_engine_stored() {
        let drained = migratable(MigrationCause::Drain, 3, b"pages");
        let (first, next) = continuation(Trajectory::default(), drained.clone(), None).await;
        assert!(first.id.is_some(), "the migrator names the trajectory");
        assert_eq!(
            next,
            Trajectory {
                id: first.id,
                denoised_steps: 3,
                state_seed: None,
                stored_layout: b"pages".to_vec(),
            }
        );

        let kept = StateSeeds {
            epoch: 1,
            prefix_seeds: None,
            latent_seed: Some(11),
        };
        let (_, next) = continuation(Trajectory::default(), drained, Some(kept)).await;
        assert_eq!(next.state_seed, Some(11));

        let named = Trajectory {
            id: NonZeroU64::new(7),
            denoised_steps: 3,
            state_seed: Some(11),
            stored_layout: b"pages".to_vec(),
        };
        let lost = migratable(MigrationCause::Loss, 0, &[]);
        let (first, next) = continuation(named.clone(), lost, None).await;
        assert_eq!(first, named);
        assert_eq!(next, named);
    }

    /// A request this process took over without its record, which the engine that serves it
    /// admitted, fails when its engine ends it as migratable: nothing here continues it.
    #[tokio::test]
    async fn a_request_taken_over_without_its_record_fails_on_a_migratable_end() {
        let (client, _engine) = scripted_client(1, |arrival| match arrival {
            Arrival::TakenOver(RequestId(5)) => vec![migratable(MigrationCause::Drain, 0, &[])],
            Arrival::TakenOver(_) | Arrival::Submitted(_) => Vec::new(),
        });
        let stream = client.take_over(RequestId(5), 0, None).unwrap();
        let migrator = Migrator::new(Arc::new(RequestHold::new()), 0);
        let mut events = migrator.take_over(stream, 0, None);
        assert!(matches!(events.recv().await, Some(Event::Error { .. })));
    }

    /// The record of a request names its tokens, its seed and the position its contexts
    /// reached as its engine stated them: prompt positions a step committed without a token,
    /// then every position before each committed token. An engine lost after two tokens leaves
    /// the record whole, and the engine that serves next is passed it: the prompt and both
    /// tokens, the seed the request entered with, the previous life's pages and the position
    /// before its last token. A step's commit is the record's alone: the consumer reads the
    /// scheduling and the tokens.
    #[tokio::test]
    async fn a_lost_engines_request_continues_from_its_record() {
        let token = |letter: u8| Event::TextToken {
            id: u32::from(letter),
            logprob: None,
        };
        let hold = Arc::new(RequestHold::new());
        let (first, _) = scripted_client(1, move |_| {
            vec![
                scheduling(),
                Event::Commit {
                    num_computed_tokens: 2,
                },
                token(b'a'),
                token(b'b'),
                migratable(MigrationCause::Loss, 0, &[]),
            ]
        });
        hold.set_target(HoldTarget::Engine(Arc::new(first)));
        let mut seeded = request(4);
        seeded.sampling.seed = Some(17);
        let migrator = Migrator::new(Arc::clone(&hold), 1);
        let (mut events, _) = migrator
            .submit(Request::Generation(Box::new(seeded)), None, None)
            .await
            .unwrap();
        let (next, next_engine) =
            scripted_client(2, move |_| vec![token(b'c'), token(b'd'), finished(4)]);
        hold.set_target(HoldTarget::Engine(Arc::new(next)));

        let mut read = Vec::new();
        while let Some(event) = events.recv().await {
            let terminal = event.is_terminal();
            read.push(event);
            if terminal {
                break;
            }
        }
        assert!(
            !read
                .iter()
                .any(|event| matches!(event, Event::Commit { .. })),
            "{read:?}"
        );
        let tokens: Vec<u32> = read
            .iter()
            .filter_map(|event| match event {
                Event::TextToken { id, .. } => Some(*id),
                _ => None,
            })
            .collect();
        assert_eq!(tokens, b"abcd".map(u32::from));

        let continued = submitted(&next_engine);
        assert_eq!(continued.prompt_token_ids, [1, 2, 3, 4]);
        assert_eq!(continued.generated_token_ids, b"ab".map(u32::from));
        assert_eq!(continued.sampling.seed, Some(17));
        let resume = continued.cache.resume.expect("the record names its pages");
        assert_eq!(resume.epoch, 1);
        // Four prompt tokens and two committed tokens: every position but the last token's.
        assert_eq!(resume.num_computed_tokens, 5);
    }

    /// A request taken over with the record the image before an exec held migrates from it
    /// when its engine ends it, as a request submitted here does: the engine that serves next
    /// is passed the record's tokens and those committed since, the pages its first life named
    /// and the position reached.
    #[tokio::test]
    async fn a_request_taken_over_with_its_record_migrates_from_it() {
        let (client, _engine) = scripted_client(1, |arrival| match arrival {
            Arrival::TakenOver(RequestId(5)) => vec![
                Event::TextToken {
                    id: u32::from(b'y'),
                    logprob: None,
                },
                migratable(MigrationCause::Drain, 0, &[]),
            ],
            Arrival::TakenOver(_) | Arrival::Submitted(_) => Vec::new(),
        });
        let stream = client.take_over(RequestId(5), 1, None).unwrap();
        let mut record = request(8);
        record.generated_token_ids = vec![u32::from(b'x')];
        record.cache.resume = Some(CacheResume {
            epoch: 1,
            request_id: 5,
            num_computed_tokens: 4,
        });
        let hold = Arc::new(RequestHold::new());
        let migrator = Migrator::new(Arc::clone(&hold), 0);
        let mut events = migrator.take_over(stream, 1, Some(Request::Generation(Box::new(record))));
        let (next, next_engine) = scripted_client(2, |_| vec![finished(2)]);
        hold.set_target(HoldTarget::Engine(Arc::new(next)));

        loop {
            match events.recv().await {
                Some(Event::Finished { .. }) => break,
                Some(event) if event.is_terminal() => panic!("{event:?}"),
                Some(_) => {}
                None => panic!("the request ended without a finish"),
            }
        }
        let continued = submitted(&next_engine);
        assert_eq!(continued.generated_token_ids, b"xy".map(u32::from));
        assert_eq!(
            continued.cache.resume,
            Some(CacheResume {
                epoch: 1,
                request_id: 5,
                num_computed_tokens: 5,
            })
        );
    }

    /// The lend a prefill replica's engine states at a handoff.
    fn lend() -> Lend {
        Lend {
            endpoint: Some("10.0.0.2:7000".to_owned()),
            session: 3,
            owner: 9,
            tokens: 4,
            stored: 0,
        }
    }

    /// A request routed to a prefill replica and a decode replica is submitted to the first to
    /// transfer; at its handoff it continues on the decode replica's scheduler with the lend and
    /// the token the prefill replica generated, transferring no more, and its consumer reads one
    /// stream to the finish. A handoff is the deployment's own move and counts against no limit.
    #[tokio::test]
    async fn a_handoff_continues_on_the_decode_replica_with_the_lend() {
        let token = |letter: u8| Event::TextToken {
            id: u32::from(letter),
            logprob: None,
        };
        let prefill = Arc::new(RequestHold::new());
        let (first, first_engine) = scripted_client(1, move |_| {
            vec![
                token(b'a'),
                Event::Migratable {
                    cause: MigrationCause::Handoff,
                    denoised_steps: 0,
                    stored_layout: Vec::new(),
                    lend: Some(lend()),
                },
            ]
        });
        prefill.set_target(HoldTarget::Engine(Arc::new(first)));
        let decode = Arc::new(RequestHold::new());
        let (second, second_engine) =
            scripted_client(1, move |_| vec![token(b'b'), token(b'c'), finished(3)]);
        decode.set_target(HoldTarget::Engine(Arc::new(second)));

        let migrator = Migrator::new(Arc::clone(&prefill), 0);
        let next = Next {
            hold: Arc::clone(&decode),
            scheduler: Some(0),
        };
        let (mut events, _) = migrator
            .submit(Request::Generation(Box::new(request(3))), None, Some(next))
            .await
            .unwrap();
        let mut tokens = Vec::new();
        let finished = loop {
            match events.recv().await {
                Some(Event::TextToken { id, .. }) => tokens.push(id),
                Some(event) if event.is_terminal() => break event,
                Some(_) => {}
                None => panic!("the request ended without a finish"),
            }
        };
        assert!(matches!(finished, Event::Finished { .. }), "{finished:?}");
        assert_eq!(tokens, b"abc".map(u32::from));

        let Ok(Request::Generation(submitted)) = first_engine.submitted.try_recv() else {
            panic!("the prefill replica took no token request");
        };
        assert!(submitted.transfer && submitted.lend.is_none());
        let Ok(Request::Generation(continued)) = second_engine.submitted.try_recv() else {
            panic!("the decode replica took no token request");
        };
        assert!(!continued.transfer);
        assert_eq!(continued.lend, Some(lend()));
        assert_eq!(continued.generated_token_ids, [u32::from(b'a')]);
    }
}
