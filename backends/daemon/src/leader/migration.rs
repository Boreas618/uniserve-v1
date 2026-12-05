//! Request migration: how a token or video request moves between engines.
//!
//! An engine that parks for an epoch change or a rollback, sleeps, rewrites
//! its weights in place, shrinks its KV cache, or loses the workers that
//! hold a request, ends the request as migratable (`Event::Migratable`): a
//! token request after every token it generated there, a video request at a
//! denoising step boundary, with the steps of the trajectory the engine
//! stored. The leader submits every request through its [`Migrator`], which
//! keeps the facts a continuation needs and, on that event, submits the
//! request again with them to the engine that serves next: a drain's or a failed
//! transfer's continuation through the hold of the replica that served it, a loss's
//! and a handoff's where the deployment's schedule routes it over the replicas
//! serving then ([`super::replicas::Replicas::route`]), so that a replica's lost engine leaves its
//! requests to the replicas that serve rather than to a relaunch that may never serve:
//!
//! - a token request's generated tokens, every one its engine counted, in
//!   order (`GenerationRequest::generated_token_ids`);
//! - a media request's computed calls, whose trajectory the engine that serves
//!   next finds by key.
//!
//! These facts, with the request's seed and the position its contexts reached, are the
//! request's record, which the daemon, the node's state-holding
//! process, holds for every request it serves: the request as its processing parsed it, its
//! committed tokens, its seed and its position (`CacheResume::num_computed_tokens`). The
//! engine states each step's committed tokens and positions in the request's events, which
//! the record follows: a published token (`Event::TextToken`) commits every position before
//! it, a step that commits prompt positions and publishes no token states them
//! (`Event::Commit`), and an admission states what its hit found (`Event::Scheduled`). The
//! engine that continues the request is passed the record and maps the blocks the buffer pool
//! keeps under its keys (the request's prefix and its previous life's private pages, which
//! `CacheResume` names): it computes again only the positions below the record's that it
//! finds no block for, and counts them (`hlse_request_recomputed_tokens_total`). A record
//! crosses the daemon's exec with its response (`node::handoff::StreamHandoff::record`), and
//! the next image's stream migrates from it as this one would have, with what the stream carries
//! beside it ([`Continuity`]): a migration whose continuation was not submitted yet, which the
//! next image submits, and what the consumer read, the prompt positions whose scores it received
//! among it, and the migrations it survived against `max_migrations`. The request's consumer
//! reads one stream throughout ([`RequestEvents`]): the new engine continues after the last token
//! it received and charges the request's whole usage, or continues the trajectory from the
//! stored step, and the daemon's detokenizer, stop-string matcher and response assembly keep
//! their state.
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
//! to the decode replica the request's route named ([`Next`]) while that replica
//! serves, and otherwise where the schedule routes it then; the engine it goes to
//! imports the lent pages and generates from them.
//!
//! A migration caused by a drain or a handoff is not counted. A request survives
//! `max_migrations` migrations caused by losses of its workers or by failed
//! transfers between its worker groups, together, over its whole life and across the daemon's
//! execs, and fails on the next one:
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

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Weak};
use std::task::{Context, Poll, ready};
use std::time::Instant;

use proto::replay::{ReplayKind, ReplayRow};
use proto::request::{
    CachePolicy, CacheResume, Event, GenerationRequest, Lend, MigrationCause, Request, RequestId,
    wire,
};
use serde::{Deserialize, Serialize};

use super::replay_buffer::ReplayBuffer;
use super::wal::WriteAheadLog;
use crate::engine::client::{EventStream, StateSeeds, StreamCancelCause, SubmitError};
use crate::engine::hold::RequestHold;

/// Routes a migrated request's continuation to the next serving replica target.
pub(crate) trait Router: Send + Sync {
    fn route<'a>(
        &'a self,
        request: &'a Request,
        named: Option<(u32, u32)>,
    ) -> Pin<Box<dyn Future<Output = Result<Target, SubmitError>> + Send + 'a>>;
}

/// Where a request goes next: the hold of a replica's engine, and the route's coordinates of the
/// scheduler it names, the replica and the scheduler's index in its engine.
#[derive(Clone)]
pub struct Next {
    pub hold: Arc<RequestHold>,
    pub replica: u32,
    pub scheduler: u32,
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
    /// The deployment's replicas, through whose routing a request a loss or a handoff moves
    /// continues ([`Router::route`]); a migrator outlives no deployment it serves.
    routes: Option<Weak<dyn Router>>,
    /// Migrations caused by losses or failed transfers a request survives, updated in place when
    /// `migration_config.max_migrations` changes (`Effect::Step`).
    max_migrations: AtomicU32,
    /// Optional host-RAM write-ahead log shared across the deployment's leader.
    wal: Option<Arc<WriteAheadLog>>,
    /// Optional pure host-RAM replay ring buffer recording real traffic for `Sanitizer`.
    replay_buffer: Option<Arc<ReplayBuffer>>,
    /// KV block size in tokens for WAL block-boundary tracking.
    block_size: AtomicU32,
    /// Periodic recurrent-state checkpoint interval in tokens for WAL checkpoint tracking.
    checkpoint_interval: AtomicU32,
}

impl Migrator {
    /// A migrator that submits through `hold`, under which a request survives
    /// `max_migrations` migrations caused by losses or failed transfers, and that routes the
    /// continuations of losses and handoffs over the deployment's replicas `routes`.
    pub(crate) fn new(
        hold: Arc<RequestHold>,
        max_migrations: u32,
        routes: Option<Weak<dyn Router>>,
    ) -> Self {
        Self {
            hold,
            routes,
            max_migrations: AtomicU32::new(max_migrations),
            wal: None,
            replay_buffer: None,
            block_size: AtomicU32::new(proto::config::DEFAULT_BLOCK_SIZE),
            checkpoint_interval: AtomicU32::new(proto::config::DEFAULT_CHECKPOINT_INTERVAL.get()),
        }
    }

    /// Attaches the leader's host-RAM [`WriteAheadLog`], [`ReplayBuffer`], and KV boundary
    /// sizing to this migrator.
    pub(crate) fn with_wal_and_replay(
        mut self,
        wal: Arc<WriteAheadLog>,
        replay_buffer: Arc<ReplayBuffer>,
        block_size: u32,
        checkpoint_interval: u32,
    ) -> Self {
        self.wal = Some(wal);
        self.replay_buffer = Some(replay_buffer);
        self.block_size.store(block_size.max(1), Ordering::Relaxed);
        self.checkpoint_interval
            .store(checkpoint_interval.max(1), Ordering::Relaxed);
        self
    }

    /// Updates the step-reloaded checkpoint interval tracked in newly opened WAL entries.
    pub(crate) fn set_checkpoint_interval(&self, checkpoint_interval: u32) {
        self.checkpoint_interval
            .store(checkpoint_interval.max(1), Ordering::Relaxed);
    }

    /// Updates the migration limit applied to newly submitted requests from the next request on.
    pub fn set_max_migrations(&self, max_migrations: u32) {
        self.max_migrations.store(max_migrations, Ordering::Relaxed);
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
        // A token request transfers to its decode replica; a media request has no handoff.
        if let Request::Generation(generation) = &mut request {
            generation.transfer = decode.is_some();
        }
        let record = request.clone();
        let (stream, scheduler) = self.hold.submit(request, scheduler).await?;
        let wal_id = stream.id();
        if let (Some(wal), Request::Generation(generation)) = (&self.wal, &record) {
            wal.open_request(
                wal_id,
                generation.prompt_token_ids.clone(),
                generation.generated_token_ids.clone(),
                self.block_size.load(Ordering::Relaxed),
                self.checkpoint_interval.load(Ordering::Relaxed),
            );
        }
        let events = RequestEvents {
            stream: Some(stream),
            request: Some(record),
            num_computed_tokens: 0,
            hold: Some(Arc::clone(&self.hold)),
            routes: self.routes.clone(),
            decode: decode.map(|next| (next.replica, next.scheduler)),
            max_migrations: self.max_migrations.load(Ordering::Relaxed),
            counted: 0,
            pending: None,
            resumed: false,
            scheduled: false,
            prompt_positions: 0,
            repeated_positions: 0,
            migrated_at: None,
            open: true,
            wal_id,
            wal: self.wal.clone(),
            replay_buffer: self.replay_buffer.clone(),
            prefill_recorded: false,
        };
        Ok((events, scheduler))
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
/// request its engine did not admit) unless an earlier migration named them already; a media
/// request with the calls it computed (`num_computed_tokens`, its positions) and its previous
/// life's pages named the same way, whose trajectory the engine that serves next finds by key.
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
        // A media request continues from the calls its previous life computed: the engine that
        // serves next finds their trajectory by key and computes the rest.
        Request::Media(request) => {
            reach_cache(&mut request.cache, provenance, num_computed_tokens);
            tracing::info!(
                ?cause,
                num_computed_calls = num_computed_tokens,
                "a media request migrated to the engine that serves next"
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
    reach_cache(&mut request.cache, provenance, num_computed_tokens);
}

/// States in a request's cache policy the private pages its previous life computed, by
/// `provenance` unless an earlier life named them already, and the positions it reached (a
/// media request's: its calls), which never go back.
fn reach_cache(cache: &mut CachePolicy, provenance: Option<CacheResume>, num_computed: u32) {
    if cache.resume.is_none() {
        cache.resume = provenance;
    }
    if let Some(resume) = &mut cache.resume {
        resume.num_computed_tokens = resume.num_computed_tokens.max(num_computed);
    }
}

/// Why a request left its engine, what the engine stored of it (`Event::Migratable`), and the
/// engine it left.
#[derive(Clone)]
struct Migration {
    /// The migratable event as the engine stated it, which a handoff carries
    /// ([`Continuity::migratable`]).
    event: Event,
    cause: MigrationCause,
    /// The KV a prefill replica lent at a handoff, which the continuation
    /// imports.
    lend: Option<Lend>,
    /// The epoch of the engine the request left, from which a drain's continuation moves.
    epoch: u64,
    /// The private pages the request's life on that engine computed (`EventStream::cache_resume`);
    /// `None` for an engine that did not admit it, or once the record names them (a migration an
    /// exec handed over: the handed record states them).
    provenance: Option<CacheResume>,
}

impl Migration {
    /// The migration `event` states, for a request that left the engine of epoch `epoch`, whose
    /// life there computed the private pages `provenance` names; `None` for any other event.
    fn of(event: &Event, epoch: u64, provenance: Option<CacheResume>) -> Option<Self> {
        match event {
            Event::Migratable { cause, lend, .. } => Some(Self {
                event: event.clone(),
                cause: *cause,
                lend: lend.clone(),
                epoch,
                provenance,
            }),
            _ => None,
        }
    }
}

/// What a request's events carry across a daemon exec beside the engine stream they read and the
/// request's record ([`RequestEvents::hand_over`], [`Migrator::take_over`]): the migration the
/// request left its engine for and whose continuation is not submitted yet, and what its consumer
/// read. Every field defaults to what an image that wrote none of them meant.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Continuity {
    /// The migratable event the request left its engine with, prost-encoded (`wire::Event`),
    /// while its continuation is not submitted: the next image submits it, and takes no engine
    /// stream over, the engine having ended the request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) migratable: Option<Vec<u8>>,
    /// The epoch of the engine that event came from, from which a drain's continuation moves.
    #[serde(default)]
    pub(crate) epoch: u64,
    /// Whether the consumer received the request's scheduling event; `None` from an image that
    /// stated none, which meant that it did once it consumed an event.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) scheduled: Option<bool>,
    /// The route's coordinates of the decode replica a handoff continues the request on: the
    /// replica and its scheduler's index in its engine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) decode: Option<(u32, u32)>,
    /// The prompt positions whose scores the consumer received, from every engine that served
    /// the request.
    #[serde(default)]
    pub(crate) prompt_positions: u64,
    /// The positions the engine serving now scores again that the consumer received from one
    /// before it, which the stream still drops.
    #[serde(default)]
    pub(crate) repeated_positions: u64,
    /// The migrations counted against `max_migrations` the request survived, caused by losses
    /// and failed transfers on every engine that served it; a migration still pending is not
    /// among them until its continuation is submitted.
    #[serde(default)]
    pub(crate) counted: u32,
}

impl Continuity {
    /// The migration the handoff carries.
    ///
    /// # Errors
    ///
    /// Fails when the carried event is no migratable event this build reads.
    fn migration(&self) -> Result<Option<Migration>, SubmitError> {
        let Some(encoded) = &self.migratable else {
            return Ok(None);
        };
        let refused =
            |error: String| SubmitError::Unavailable(format!("the handed migration: {error}"));
        let wire: wire::Event = prost::Message::decode(encoded.as_slice())
            .map_err(|error| refused(error.to_string()))?;
        let (_, event) =
            Event::from_wire(wire, None).map_err(|error| refused(error.to_string()))?;
        Migration::of(&event, self.epoch, None)
            .map(Some)
            .ok_or_else(|| refused("not a migratable event".to_owned()))
    }
}

/// A request's events as an exec hands them to the next image ([`RequestEvents::hand_over`]).
pub(crate) struct Handed {
    /// The engine's identity of the request whose stream the next image takes over; `None` while
    /// a migration is pending, whose continuation the next image submits instead.
    pub(crate) engine_request: Option<RequestId>,
    /// The events the consumer took from that stream.
    pub(crate) consumed: u64,
    /// The request's record, the request interface's message (`hlse.request.Request`).
    pub(crate) record: Option<Vec<u8>>,
    pub(crate) continuity: Continuity,
}

/// One request's events across the engines that serve it.
///
/// It offers what an `EventStream` offers. An
/// `Event::Migratable` never reaches its consumer: the stream submits the
/// request again and goes on with the next engine's events, or ends with an
/// `Event::Error` when the request does not migrate. Dropping it before its
/// terminal event cancels the request on the engine that serves it.
pub struct RequestEvents {
    /// The events of the engine that serves the request now; `None` for a request an exec handed
    /// over while its migration was pending, until that migration submits it.
    stream: Option<EventStream>,
    /// The request's record: the request as last submitted, with the tokens it committed or the
    /// trajectory steps an engine stored; `None` for a request that does not resume, and once
    /// the request ended or was cancelled.
    request: Option<Request>,
    /// The positions the request's contexts reached, as its engines stated them: every position
    /// before its last committed token, the prompt positions a step committed, what an
    /// admission's hit found. The record states it (`CacheResume::num_computed_tokens`) once
    /// the request migrates or crosses an exec.
    num_computed_tokens: u32,
    /// The hold of the replica that serves the request now, through which a drain or a failed
    /// transfer continues it; `None` for a request this process took over without its record,
    /// which the engine that serves it admitted.
    hold: Option<Arc<RequestHold>>,
    /// The deployment's replicas, whose routing places a continuation a loss or a handoff moves.
    routes: Option<Weak<dyn Router>>,
    /// The route's coordinates of the decode replica a handoff continues the request on: the
    /// replica and its scheduler's index in its engine (`Next`).
    decode: Option<(u32, u32)>,
    max_migrations: u32,
    /// Migrations counted against `max_migrations` so far: those caused by
    /// losses and by failed transfers.
    counted: u32,
    /// The migration the request left its engine for, which the next `recv` or
    /// `migrate_pending` carries out. It stays here until its continuation is submitted or
    /// refused: a caller may drop the future carrying it out (a keep-alive's timeout, an exec's
    /// pause), and the next `recv`, or the next image, carries it out again from the start.
    pending: Option<Migration>,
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
    /// Stable request key used in [`WriteAheadLog`] and [`ReplayBuffer`].
    wal_id: RequestId,
    /// Host-RAM write-ahead log shared with the leader daemon, if attached.
    wal: Option<Arc<WriteAheadLog>>,
    /// Host-RAM replay ring buffer shared with the leader daemon, if attached.
    replay_buffer: Option<Arc<ReplayBuffer>>,
    /// Whether this request's initial real prefill step has been recorded into [`Self::replay_buffer`].
    prefill_recorded: bool,
}

impl Migrator {
    /// The events of a request this process takes over from the image before its exec: the
    /// engine's stream `stream`, which goes on after the `consumed` events the previous
    /// consumer reached, with the request's `record` that image held and what its events carried
    /// (`continuity`). A request with its record migrates through this migrator's hold as one
    /// submitted here does; one without it (an image that passed none over) ends with its engine.
    /// A request handed over with its migration pending has no stream (`None`): its next `recv`
    /// carries the migration out.
    ///
    /// # Errors
    ///
    /// Fails when the handed migration is no migratable event this build reads.
    pub(crate) fn take_over(
        &self,
        stream: Option<EventStream>,
        consumed: u64,
        record: Option<Request>,
        continuity: &Continuity,
    ) -> Result<RequestEvents, SubmitError> {
        let num_computed_tokens = record
            .as_ref()
            .and_then(|record| record.cache().resume)
            .map_or(0, |resume| resume.num_computed_tokens);
        let pending = continuity.migration()?;
        if let Some(migration) = &pending {
            tracing::info!(
                cause = ?migration.cause,
                "a request handed over with its migration pending continues from its record"
            );
        }
        let scheduled = continuity.scheduled.unwrap_or(consumed > 0);
        let wal_id = stream
            .as_ref()
            .map(EventStream::id)
            .or_else(|| record.as_ref().map(Request::request_id))
            .unwrap_or(RequestId(0));
        if let (Some(wal), Some(Request::Generation(generation))) = (&self.wal, &record) {
            wal.open_request(
                wal_id,
                generation.prompt_token_ids.clone(),
                generation.generated_token_ids.clone(),
                self.block_size.load(Ordering::Relaxed),
                self.checkpoint_interval.load(Ordering::Relaxed),
            );
            if num_computed_tokens > 0 {
                wal.record_commit(wal_id, num_computed_tokens);
            }
        }
        Ok(RequestEvents {
            stream,
            hold: record.as_ref().map(|_| Arc::clone(&self.hold)),
            routes: self.routes.clone(),
            request: record,
            num_computed_tokens,
            decode: continuity.decode,
            max_migrations: self.max_migrations.load(Ordering::Relaxed),
            counted: continuity.counted,
            pending,
            resumed: scheduled,
            scheduled,
            prompt_positions: usize::try_from(continuity.prompt_positions).unwrap_or(usize::MAX),
            repeated_positions: usize::try_from(continuity.repeated_positions)
                .unwrap_or(usize::MAX),
            migrated_at: None,
            open: true,
            wal_id,
            wal: self.wal.clone(),
            replay_buffer: self.replay_buffer.clone(),
            prefill_recorded: consumed > 0,
        })
    }
}

impl RequestEvents {
    /// Checks whether soft-fault rollback (`emitted_cursor` crossed) or a hard GPU fault
    /// terminated this stream in [`WriteAheadLog`]; when so, closes the stream and returns the
    /// terminal `Event::Error` cleanly without stitching contradictory text.
    fn take_wal_termination(&mut self) -> Option<Event> {
        let message = self
            .wal
            .as_ref()
            .and_then(|wal| wal.termination_reason(self.wal_id))?;
        self.close(StreamCancelCause::DroppedStream);
        Some(Event::Error { message })
    }

    /// Receives the next event, carrying out any migration on the way;
    /// `None` once the request ended.
    async fn next_event(&mut self) -> Option<Event> {
        loop {
            if let Some(error) = self.take_wal_termination() {
                return Some(error);
            }
            if self.pending.is_some() {
                match self.carry_out().await {
                    Ok(()) => continue,
                    Err(event) => return self.deliver(Some(event)),
                }
            }
            let Some(stream) = self.stream.as_mut() else {
                return self.deliver(None);
            };
            match stream.recv().await {
                Some(event) => {
                    if let Some(error) = self.take_wal_termination() {
                        return Some(error);
                    }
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
            // A media request's continuation finds its trajectory by key: the stored steps
            // the event states are not part of its record.
            Event::Migratable { .. } => {
                let (epoch, provenance) = self
                    .stream
                    .as_ref()
                    .map_or((0, None), |stream| (stream.epoch(), stream.cache_resume()));
                self.pending = Migration::of(&event, epoch, provenance);
                None
            }
            // The record's alone: its consumer reads tokens and scores.
            Event::Commit {
                num_computed_tokens,
            } => {
                self.reach(num_computed_tokens);
                if let Some(wal) = &self.wal {
                    wal.record_commit(self.wal_id, num_computed_tokens);
                }
                None
            }
            event => self.unrepeated(event),
        }
    }

    /// Carries out the pending migration, which stays pending until its continuation is
    /// submitted or refused: dropping this future leaves it for the next call.
    async fn carry_out(&mut self) -> Result<(), Event> {
        let Some(migration) = self.pending.clone() else {
            return Ok(());
        };
        let carried = self.migrate(migration).await;
        self.pending = None;
        carried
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
        self.stream = Some(stream);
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
                let cached = u32::try_from(*cached_tokens).unwrap_or(u32::MAX);
                self.reach(cached);
                if let Some(wal) = &self.wal {
                    wal.record_scheduled(self.wal_id, cached);
                }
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
            if let Some(replay) = &self.replay_buffer {
                let has_multimodal = !request.multimodal_inputs.images.is_empty();
                let seed = request.sampling.seed;
                if !self.prefill_recorded && !request.prompt_token_ids.is_empty() {
                    self.prefill_recorded = true;
                    replay.record_request_step(ReplayRow {
                        request_id: self.wal_id.0,
                        prefix_tokens: Vec::new(),
                        step_tokens: request.prompt_token_ids.clone(),
                        followup_tokens: Vec::new(),
                        seed,
                        kind: ReplayKind::Prefill,
                        has_multimodal,
                    });
                }
                if let Some(&prev) = request.generated_token_ids.last() {
                    let prior_gen = &request.generated_token_ids
                        [..request.generated_token_ids.len().saturating_sub(1)];
                    let mut prefix = Vec::with_capacity(
                        request
                            .prompt_token_ids
                            .len()
                            .saturating_add(prior_gen.len()),
                    );
                    prefix.extend_from_slice(&request.prompt_token_ids);
                    prefix.extend_from_slice(prior_gen);
                    replay.record_request_step(ReplayRow {
                        request_id: self.wal_id.0,
                        prefix_tokens: prefix,
                        step_tokens: vec![prev],
                        followup_tokens: Vec::new(),
                        seed,
                        kind: ReplayKind::Decode,
                        has_multimodal,
                    });
                }
            }
            request.generated_token_ids.extend_from_slice(ids);
            if let Some(wal) = &self.wal {
                for &id in ids {
                    wal.record_token(self.wal_id, id, true);
                }
            }
            // A committed token's every position before it is computed.
            let context = request.prompt_token_ids.len() + request.generated_token_ids.len();
            let position = u32::try_from(context.saturating_sub(1)).unwrap_or(u32::MAX);
            self.num_computed_tokens = self.num_computed_tokens.max(position);
        }
    }

    /// Keeps that the request's contexts reached `position`: positions never go back, since
    /// the record states only what an engine committed.
    fn reach(&mut self, position: u32) {
        self.num_computed_tokens = self.num_computed_tokens.max(position);
    }

    /// Closes generation after the tokens received, as
    /// `EventStream::cancel_at_consumed_prefix` does; a request whose
    /// migration is pending is not submitted again.
    fn close(&mut self, cause: StreamCancelCause) {
        self.open = false;
        self.request = None;
        self.pending = None;
        if let Some(wal) = &self.wal {
            wal.finish_request(self.wal_id);
        }
        if let Some(stream) = &mut self.stream {
            stream.cancel_at_consumed_prefix(cause);
        }
    }

    /// Submits the request again, with its generated tokens or the
    /// trajectory steps the engine stored, to the engine that serves next,
    /// and goes on with that engine's events.
    ///
    /// Nothing of the request's events changes before the continuation is submitted: the record
    /// the continuation is made from, the hold and decode replica a route names, and the count of
    /// migrations against `max_migrations` follow the submission. A caller that drops this future
    /// at any of its awaits (the hold's readiness, the route, the submission, which cancels a
    /// continuation its engine has not accepted) therefore leaves the request as the migratable
    /// event left it, and the migration is carried out again from the start.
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
            request = self.stream.as_ref().map(|stream| stream.id().0),
            "a response migrates to the engine that serves it now"
        );
        let failed = |message: String| Event::Error { message };
        if !self.open {
            return Err(failed(
                "the request was cancelled while it migrated".to_owned(),
            ));
        }
        let (Some(record), Some(hold)) = (&self.request, &self.hold) else {
            return Err(failed(
                "the request's engine stopped serving it, and it does not migrate".to_owned(),
            ));
        };
        let mut record = record.clone();
        let hold = Arc::clone(hold);
        // A loss and a failed transfer are failures the next attempt may meet
        // again; a drain and a handoff are the deployment's own decisions.
        let counted = matches!(cause, MigrationCause::Loss | MigrationCause::Transfer);
        if counted && self.counted >= self.max_migrations {
            return Err(failed(format!(
                "the request's workers were lost or its transfers failed {} times",
                self.counted + 1
            )));
        }
        // Admission resolves the current owner first. After a daemon handoff that owner supplies
        // both the engine and the continuation's state. The request waits as every held
        // submission does (`RequestHold`): until an engine serves, however long the deployment
        // takes to start one (a relaunch captures every graph again), or until no engine will
        // serve, which fails it with the reason. Its client bounds the wait too: a disconnect
        // drops these events and cancels it.
        let (client, continuation, scheduler, routed) =
            match cause {
                // A drain and a failed transfer are the serving replica's own: its engine, or the
                // one of the epoch it moves to, serves the request next. The continuation names no
                // scheduler: the next engine's are of another epoch, not the ones the routing program
                // chose among, and its least loaded takes it.
                MigrationCause::Drain | MigrationCause::Transfer => {
                    // A request an epoch change moves to an epoch computing other numerics
                    // continues with the state it reached (`in_flight = keep`).
                    let previous_epoch =
                        (cause == MigrationCause::Drain).then_some(migration.epoch);
                    let (client, kept) = hold.ready(previous_epoch).await.map_err(|error| {
                        failed(format!("the request could not migrate: {error}"))
                    })?;
                    let continuation = continuation(
                        &mut record,
                        &migration,
                        kept,
                        migration.provenance,
                        self.num_computed_tokens,
                    );
                    (client, continuation, None, None)
                }
                // A loss and a handoff are routed by the deployment's schedule over the replicas
                // serving then: a handoff to the decode replica its route named while that one
                // serves, a loss wherever the schedule places it. A replica that lost its engine
                // serves nothing until its replacement does, so its requests continue on the replicas
                // that serve rather than wait for a relaunch that may never serve; with no replica
                // serving, the route waits until one does.
                MigrationCause::Loss | MigrationCause::Handoff => {
                    let named = match cause {
                        MigrationCause::Handoff => self.decode,
                        _ => None,
                    };
                    let mut continuation = continuation(
                        &mut record,
                        &migration,
                        None,
                        migration.provenance,
                        self.num_computed_tokens,
                    );
                    let routes = self
                        .routes
                        .as_ref()
                        .and_then(Weak::upgrade)
                        .ok_or_else(|| {
                            failed(
                                "the request could not migrate: the deployment serves no more"
                                    .to_owned(),
                            )
                        })?;
                    let target = routes.route(&continuation, named).await.map_err(|error| {
                        failed(format!("the request could not migrate: {error}"))
                    })?;
                    drop(routes);
                    // A continuation the schedule routes as a new request (one lost before its first
                    // token) hands its KV off as a new request does when its route names a decode
                    // replica; a continuation carrying tokens or a lend is generated where admitted.
                    let transfer = target.decode.is_some();
                    // A media request is never a handoff's: it carries no KV to hand off.
                    if let Request::Generation(record) = &mut record {
                        record.transfer = transfer;
                    }
                    if let Request::Generation(submitted) = &mut continuation {
                        submitted.transfer = transfer;
                    }
                    let (client, _) = target.first.hold.ready(None).await.map_err(|error| {
                        failed(format!("the request could not migrate: {error}"))
                    })?;
                    let scheduler = Some(target.first.scheduler);
                    (client, continuation, scheduler, Some(target))
                }
            };
        let (stream, _scheduler) = client
            .submit(continuation, scheduler)
            .await
            .map_err(|error| failed(format!("the request could not migrate: {error}")))?;
        // The continuation is submitted: the record, the replica a route chose and the count
        // follow it.
        self.request = Some(record);
        if counted {
            self.counted += 1;
        }
        if let Some(target) = routed {
            self.hold = Some(target.first.hold);
            self.decode = target.decode.map(|next| (next.replica, next.scheduler));
        }
        // The previous engine's stream ended with its migratable event.
        self.continue_on(stream);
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
        self.open = false;
        self.request = None;
        if let Some(wal) = &self.wal {
            wal.finish_request(self.wal_id);
        }
    }
}

impl Drop for RequestEvents {
    fn drop(&mut self) {
        if let Some(wal) = &self.wal {
            wal.finish_request(self.wal_id);
        }
    }
}

impl RequestEvents {
    /// Polls for the next event, migration boundary, or stream end.
    pub fn poll_step(&mut self, cx: &mut Context<'_>) -> Poll<Step> {
        loop {
            if let Some(error) = self.take_wal_termination() {
                return Poll::Ready(Step::Event(error));
            }
            if self.pending.is_some() {
                return Poll::Ready(Step::Migrate);
            }
            let Some(stream) = self.stream.as_mut() else {
                self.finish();
                return Poll::Ready(Step::Ended);
            };
            match ready!(stream.poll_recv(cx)) {
                Some(event) => {
                    if let Some(error) = self.take_wal_termination() {
                        return Poll::Ready(Step::Event(error));
                    }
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
    ///
    /// Waiting is cancel-safe: a migration in progress stays pending when the future is
    /// dropped, and the next call carries it out.
    pub async fn recv(&mut self) -> Option<Event> {
        self.next_event().await
    }

    /// The next event of the unit the last received event came with (`EventStream::same_step`),
    /// without waiting.
    ///
    /// Stops and returns `None` if a migration boundary is pending or encountered so the next
    /// [`Self::recv`] drives the migration cleanly.
    pub fn same_step(&mut self) -> Option<Event> {
        loop {
            if let Some(error) = self.take_wal_termination() {
                return Some(error);
            }
            if self.pending.is_some() {
                return None;
            }
            let event = self.stream.as_mut()?.same_step()?;
            if let Some(event) = self.pends(event) {
                self.observe(&event);
                return Some(event);
            }
        }
    }

    /// Executes a pending migration discovered by [`Self::poll_step`].
    pub async fn migrate_pending(&mut self) -> Result<(), Event> {
        self.carry_out().await
    }

    /// Cancels the stream on consumer disconnect or early handler completion.
    pub fn cancel(&mut self) {
        self.close(StreamCancelCause::DroppedStream);
    }

    /// Detaches the request for a daemon exec and states what the next image goes on from
    /// ([`Migrator::take_over`]): the engine stream it takes over, at the events the consumer
    /// took, the request's record, and what its events carry; `None` for a request that ended,
    /// or that an engine dropped before admitting it.
    ///
    /// A request whose migration is pending names no stream: the engine ended it with the
    /// migratable event the handoff carries, and the next image submits its continuation.
    pub(crate) fn hand_over(&mut self) -> Option<Handed> {
        if !self.open {
            return None;
        }
        let engine_request = match &self.pending {
            Some(_) => None,
            None => Some(self.stream.as_ref()?.engine_id()?),
        };
        let migratable = self.pending.as_ref().map(|migration| {
            let (event, _) = migration.event.to_wire(RequestId(0));
            prost::Message::encode_to_vec(&event)
        });
        let handed = Handed {
            engine_request,
            consumed: self.stream.as_ref().map_or(0, EventStream::consumed),
            record: self.record(),
            continuity: Continuity {
                migratable,
                epoch: self.pending.as_ref().map_or(0, |migration| migration.epoch),
                scheduled: Some(self.scheduled),
                decode: self.decode,
                prompt_positions: self.prompt_positions as u64,
                repeated_positions: self.repeated_positions as u64,
                counted: self.counted,
            },
        };
        self.open = false;
        self.request = None;
        self.pending = None;
        if let Some(stream) = &mut self.stream {
            stream.hand_over();
        }
        Some(handed)
    }

    /// The resumable request record a handoff carries: the request interface's own message, the
    /// one the handoff schema names (`hlse.request.Request`), stating the private pages the
    /// request's life computed (those of the engine a pending migration left) and the position
    /// reached.
    fn record(&self) -> Option<Vec<u8>> {
        let mut record = self.request.clone()?;
        let provenance = match &self.pending {
            Some(migration) => migration.provenance,
            None => self.stream.as_ref().and_then(EventStream::cache_resume),
        };
        reach_cache(record.cache_mut(), provenance, self.num_computed_tokens);
        Some(prost::Message::encode_to_vec(&record.to_wire()))
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use proto::request::{PositionLogprobs, SamplingParams, TokenLogprob};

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
            priority: 0,
            cache: Default::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: None,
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

    /// A deployment of one replica whose engine `client` is, and that replica's hold, whose
    /// target a test changes as the replica's engine is lost and replaced.
    ///
    /// A test keeps each client it puts in a hold until it ends, as an epoch update keeps the
    /// client of each engine it moves a hold off (`Replicas::follow_epoch`) to the update's
    /// end: the hold's reference is then never the last, and replacing the target never lets
    /// go of a link (`EngineClient::detach`) whose answers to the request, such as its migratable
    /// end, are still on their way.
    fn deployment(client: Arc<EngineClient>) -> (crate::leader::Leader, Arc<RequestHold>) {
        let leader = crate::test_support::leader_over("sim-model".into(), vec![client]);
        let hold = Arc::clone(&leader.replicas()[0].hold);
        (leader, hold)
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
        // Held to the test's end, as [`deployment`] states.
        let first = Arc::new(first);
        hold.set_target(HoldTarget::Engine(Arc::clone(&first)));
        let migrator = Migrator::new(Arc::clone(&hold), 0, None);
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
        // Held to the test's end, as [`deployment`] states.
        let first = Arc::new(first);
        hold.set_target(HoldTarget::Engine(Arc::clone(&first)));
        let mut asking = request(1);
        asking.prompt_token_ids = prompt.clone();
        asking.sampling.return_prompt_logprobs = true;
        asking.sampling.n_prompt_logprobs = 2;
        let migrator = Migrator::new(Arc::clone(&hold), 0, None);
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
        // Held to the test's end, as [`deployment`] states.
        let first = Arc::new(first);
        hold.set_target(HoldTarget::Engine(Arc::clone(&first)));
        let mut asking = request(2);
        asking.prompt_token_ids = prompt;
        asking.sampling.return_prompt_logprobs = true;
        let migrator = Migrator::new(Arc::clone(&hold), 0, None);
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
        // Held to the test's end, as [`deployment`] states.
        let lost = migrating(1, MigrationCause::Loss);
        let (leader, hold) = deployment(Arc::clone(&lost));
        let (mut events, _) = leader
            .submit(Request::Generation(Box::new(request(1))))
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
        // Held to the test's end, as [`deployment`] states.
        let lost = migrating(1, MigrationCause::Loss);
        let (leader, hold) = deployment(Arc::clone(&lost));
        let (mut events, _) = leader
            .submit(Request::Generation(Box::new(request(8))))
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
            let migrator = Migrator::new(Arc::clone(&hold), 0, None);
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

    /// A request this process took over without its record, which the engine that serves it
    /// admitted, fails when its engine ends it as migratable: nothing here continues it.
    #[tokio::test]
    async fn a_request_taken_over_without_its_record_fails_on_a_migratable_end() {
        let (client, _engine) = scripted_client(1, |arrival| match arrival {
            Arrival::TakenOver(RequestId(5)) => vec![migratable(MigrationCause::Drain, 0, &[])],
            Arrival::TakenOver(_) | Arrival::Submitted(_) => Vec::new(),
        });
        let stream = client.take_over(RequestId(5), 0).unwrap();
        let migrator = Migrator::new(Arc::new(RequestHold::new()), 0, None);
        let mut events = migrator
            .take_over(Some(stream), 0, None, &Continuity::default())
            .unwrap();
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
        // Held to the test's end, as [`deployment`] states.
        let first = Arc::new(first);
        let (leader, hold) = deployment(Arc::clone(&first));
        let mut seeded = request(4);
        seeded.sampling.seed = Some(17);
        let (mut events, _) = leader
            .submit(Request::Generation(Box::new(seeded)))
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
        let stream = client.take_over(RequestId(5), 1).unwrap();
        let mut record = request(8);
        record.generated_token_ids = vec![u32::from(b'x')];
        record.cache.resume = Some(CacheResume {
            epoch: 1,
            request_id: 5,
            num_computed_tokens: 4,
        });
        let hold = Arc::new(RequestHold::new());
        let migrator = Migrator::new(Arc::clone(&hold), 0, None);
        let mut events = migrator
            .take_over(
                Some(stream),
                1,
                Some(Request::Generation(Box::new(record))),
                &Continuity::default(),
            )
            .unwrap();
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
            root: None,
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
        let (second, second_engine) =
            scripted_client(1, move |_| vec![token(b'b'), token(b'c'), finished(3)]);
        let leader = crate::test_support::leader_over(
            "sim-model".into(),
            vec![Arc::new(first), Arc::new(second)],
        );

        // The route computes the prompt on replica 0 and generates the tokens on replica 1.
        let (mut events, _) = leader
            .submit_routed(
                Request::Generation(Box::new(request(3))),
                Some((0, 0)),
                Some((1, 0)),
            )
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

    /// The events the next image of a daemon exec goes on with: `events` handed over as a
    /// response's choice crosses the exec, encoded and decoded as the handoff carries it
    /// (`node::choices::ChoiceHandoff`), and taken over on `leader`'s replica `replica`.
    fn across_exec(
        leader: &crate::leader::Leader,
        replica: usize,
        events: &mut RequestEvents,
    ) -> RequestEvents {
        use crate::node::choices::ChoiceHandoff;

        let handed = events.hand_over().expect("an open request is handed over");
        let handoff = ChoiceHandoff {
            replica,
            engine_request: handed.engine_request.map_or(0, |id| id.0),
            consumed: handed.consumed,
            record: handed.record,
            ended: false,
            continuity: handed.continuity,
        };
        let encoded = service::msgpack::encode(&handoff).unwrap();
        let handoff: ChoiceHandoff = service::msgpack::decode_lenient(&encoded).unwrap();
        let record = handoff
            .record
            .as_deref()
            .map(|bytes| Request::from_wire(prost::Message::decode(bytes).unwrap()).unwrap());
        leader
            .take_over(
                handoff.replica,
                RequestId(handoff.engine_request),
                handoff.consumed,
                record,
                &handoff.continuity,
            )
            .unwrap()
    }

    /// The tokens `events` delivers until its terminal event, which it returns, reading each step
    /// as a response does (`node::responses`): its first event, then the rest of its unit. Fails
    /// when the request ends without a terminal event or delivers nothing for five seconds.
    async fn read_to_end(events: &mut RequestEvents, tokens: &mut Vec<u32>) -> Event {
        let mut take = |event: Event| match event {
            Event::TextToken { id, .. } => {
                tokens.push(id);
                None
            }
            event if event.is_terminal() => Some(event),
            _ => None,
        };
        loop {
            let event = tokio::time::timeout(Duration::from_secs(5), events.recv())
                .await
                .expect("the request goes on")
                .expect("the request ends with a terminal event");
            if let Some(end) = take(event) {
                return end;
            }
            while let Some(event) = events.same_step() {
                if let Some(end) = take(event) {
                    return end;
                }
            }
        }
    }

    /// A drained request whose continuation waits for the next epoch's engine while the
    /// response's keep-alive expires, which drops the receive carrying the migration out, goes
    /// on when the response receives again: the migration stays pending, and the consumer reads
    /// every token once and the finish.
    #[tokio::test]
    async fn a_migration_whose_receive_is_dropped_goes_on_at_the_next_receive() {
        let hold = Arc::new(RequestHold::new());
        let (first, _) = scripted_client(1, |_| {
            let token = |letter: u8| Event::TextToken {
                id: u32::from(letter),
                logprob: None,
            };
            vec![
                scheduling(),
                token(b'a'),
                token(b'b'),
                migratable(MigrationCause::Drain, 0, &[]),
            ]
        });
        // Held to the test's end, as [`deployment`] states.
        let first = Arc::new(first);
        hold.set_target(HoldTarget::Engine(Arc::clone(&first)));
        let migrator = Migrator::new(Arc::clone(&hold), 0, None);
        let (mut events, _) = migrator
            .submit(Request::Generation(Box::new(request(4))), None, None)
            .await
            .unwrap();
        // The epoch the engine drains to has no engine yet: the continuation waits for one.
        hold.set_target(HoldTarget::Holding);

        // The response waits its keep-alive (`NextEvent::Idle`) while the continuation waits,
        // which drops the receive.
        let mut tokens = Vec::new();
        while let Ok(event) = tokio::time::timeout(Duration::from_millis(300), events.recv()).await
        {
            match event {
                Some(Event::TextToken { id, .. }) => tokens.push(id),
                Some(event) if event.is_terminal() => panic!("{event:?}"),
                Some(_) => {}
                None => panic!("the request ended before its engine drained"),
            }
        }
        assert_eq!(tokens, b"ab".map(u32::from));

        hold.set_target(HoldTarget::Engine(client()));
        let end = read_to_end(&mut events, &mut tokens).await;
        assert!(matches!(end, Event::Finished { .. }), "{end:?}");
        assert_eq!(tokens, b"abcd".map(u32::from));
    }

    /// An exec whose pause reaches a response right after the step of a prefill replica's first
    /// token, whose unit ends with the handoff's migratable event, hands the pending handoff
    /// over: the next image submits the continuation to the decode replica with the lend and
    /// the token, and its consumer reads every token once and the finish.
    #[tokio::test]
    async fn an_exec_after_a_handoff_step_continues_on_the_decode_replica() {
        let token = |letter: u8| Event::TextToken {
            id: u32::from(letter),
            logprob: None,
        };
        // The prefill replica's first token and its handoff are one step; its journal holds
        // nothing past them.
        let (first, _) =
            crate::test_support::scripted_steps_client(1, move |arrival| match arrival {
                Arrival::Submitted(_) => vec![
                    vec![scheduling()],
                    vec![
                        token(b'a'),
                        Event::Migratable {
                            cause: MigrationCause::Handoff,
                            denoised_steps: 0,
                            stored_layout: Vec::new(),
                            lend: Some(lend()),
                        },
                    ],
                ],
                Arrival::TakenOver(_) => Vec::new(),
            });
        let (second, second_engine) = scripted_client(1, move |_| {
            vec![scheduling(), token(b'b'), token(b'c'), finished(3)]
        });
        let leader = crate::test_support::leader_over(
            "sim-model".into(),
            vec![Arc::new(first), Arc::new(second)],
        );
        let (mut events, _) = leader
            .submit_routed(
                Request::Generation(Box::new(request(3))),
                Some((0, 0)),
                Some((1, 0)),
            )
            .await
            .unwrap();

        // The response reads the step of the first token whole, and its loop's next turn meets
        // the exec's pause.
        let mut tokens = Vec::new();
        while tokens.is_empty() {
            let event = events.recv().await.expect("the prefill replica serves");
            for event in std::iter::once(event).chain(std::iter::from_fn(|| events.same_step())) {
                match event {
                    Event::TextToken { id, .. } => tokens.push(id),
                    event if event.is_terminal() => panic!("{event:?}"),
                    _ => {}
                }
            }
        }
        let mut next = across_exec(&leader, 0, &mut events);
        drop(events);

        let end = read_to_end(&mut next, &mut tokens).await;
        assert!(matches!(end, Event::Finished { .. }), "{end:?}");
        assert_eq!(tokens, b"abc".map(u32::from));
        let Ok(Request::Generation(continued)) = second_engine.submitted.try_recv() else {
            panic!("the decode replica took no token request");
        };
        assert_eq!(continued.lend, Some(lend()));
        assert_eq!(continued.generated_token_ids, [u32::from(b'a')]);
    }

    /// A request that scores its prompt, handed over by an exec in the middle of its prefill and
    /// drained after it, receives every prompt score once: the next image knows the positions
    /// its consumer received, and the stream drops them when the next engine scores the prompt
    /// from its start again.
    #[tokio::test]
    async fn an_exec_in_a_scoring_prefill_repeats_no_prompt_score() {
        let prompt: Vec<u32> = b"abcdefgh".iter().copied().map(u32::from).collect();

        // The first engine sends the scores of positions 1 and 2 before the exec, and those of
        // 3 and 4, which its journal holds past the consumer's position, after it; then drains.
        let sent = prompt.clone();
        let (first, _) = scripted_client(1, move |arrival| match arrival {
            Arrival::Submitted(_) => vec![scheduling(), scores(&sent, 1..3)],
            Arrival::TakenOver(_) => vec![
                scores(&sent, 3..5),
                migratable(MigrationCause::Drain, 0, &[]),
            ],
        });
        // Held to the test's end, as [`deployment`] states.
        let first = Arc::new(first);
        let (leader, hold) = deployment(Arc::clone(&first));
        let mut asking = request(1);
        asking.prompt_token_ids = prompt.clone();
        asking.sampling.return_prompt_logprobs = true;
        asking.sampling.n_prompt_logprobs = 2;
        let (mut events, _) = leader
            .submit(Request::Generation(Box::new(asking)))
            .await
            .unwrap();

        let leading = |positions: &[PositionLogprobs]| -> Vec<u32> {
            positions
                .iter()
                .map(|position| position.entries[0].token_id)
                .collect()
        };
        let mut received = Vec::new();
        while received.len() < 2 {
            match events.recv().await {
                Some(Event::PromptLogprobs { positions }) => received.extend(leading(&positions)),
                Some(event) if event.is_terminal() => panic!("{event:?}"),
                Some(_) => {}
                None => panic!("the request ended in its prefill"),
            }
        }
        let mut next = across_exec(&leader, 0, &mut events);
        drop(events);

        // The engine of the epoch the first drains to scores every position again when the
        // continuation asks for the scores, as an engine does.
        let sent = prompt.clone();
        let (following, _) = scripted_client(2, move |arrival| {
            let asks = matches!(
                arrival,
                Arrival::Submitted(Request::Generation(request))
                    if request.sampling.prompt_logprobs_requested()
            );
            let mut events = vec![scheduling()];
            if asks {
                events.extend([scores(&sent, 1..4), scores(&sent, 4..8)]);
            }
            events.push(Event::TextToken {
                id: u32::from(b'z'),
                logprob: None,
            });
            events.push(finished(1));
            events
        });
        let following = Arc::new(following);
        hold.set_target(HoldTarget::Engine(Arc::clone(&following)));

        let end = loop {
            match tokio::time::timeout(Duration::from_secs(5), next.recv())
                .await
                .expect("the request goes on")
            {
                Some(Event::PromptLogprobs { positions }) => received.extend(leading(&positions)),
                Some(event) if event.is_terminal() => break event,
                Some(_) => {}
                None => panic!("the request ended without a terminal event"),
            }
        };
        assert!(matches!(end, Event::Finished { .. }), "{end:?}");
        assert_eq!(received, prompt[1..], "every position once, in order");
    }

    /// The migrations counted against `max_migrations` cross a daemon exec with the request: a
    /// request that survived its one allowed failed transfer before the exec fails on its next
    /// one after it, as it would have without the exec.
    #[tokio::test]
    async fn an_exec_keeps_the_migrations_a_request_survived() {
        let token = |letter: u8| Event::TextToken {
            id: u32::from(letter),
            logprob: None,
        };

        // The request's transfer fails after its first token, the engine serves its continuation,
        // and the transfer fails again once the next image takes the continuation over; a third
        // life finishes.
        let (engine, _) = scripted_client(1, move |arrival| match arrival {
            Arrival::Submitted(Request::Generation(request)) => {
                match request.generated_token_ids.len() {
                    0 => vec![
                        scheduling(),
                        token(b'a'),
                        migratable(MigrationCause::Transfer, 0, &[]),
                    ],
                    1 => vec![scheduling(), token(b'b')],
                    _ => vec![scheduling(), token(b'c'), finished(3)],
                }
            }
            Arrival::Submitted(_) => Vec::new(),
            Arrival::TakenOver(_) => vec![migratable(MigrationCause::Transfer, 0, &[])],
        });
        let leader = crate::test_support::leader_serving(
            crate::config::Config {
                model: Some("sim-model".into()),
                migration_config: crate::config::MigrationConfig { max_migrations: 1 },
                ..crate::config::Config::default()
            },
            crate::config::ModelKind::Chat,
            vec![Arc::new(engine)],
        );
        let (mut events, _) = leader
            .submit(Request::Generation(Box::new(request(3))))
            .await
            .unwrap();

        let mut tokens = Vec::new();
        while tokens.len() < 2 {
            match tokio::time::timeout(Duration::from_secs(5), events.recv())
                .await
                .expect("the request goes on")
            {
                Some(Event::TextToken { id, .. }) => tokens.push(id),
                Some(event) if event.is_terminal() => panic!("{event:?}"),
                Some(_) => {}
                None => panic!("the request ended before its continuation's token"),
            }
        }
        assert_eq!(tokens, b"ab".map(u32::from));

        let mut next = across_exec(&leader, 0, &mut events);
        drop(events);
        let end = read_to_end(&mut next, &mut tokens).await;
        match end {
            Event::Error { message } => assert!(message.contains("failed 2 times"), "{message}"),
            other => panic!("expected the second transfer to fail the request, got {other:?}"),
        }
        assert_eq!(tokens, b"ab".map(u32::from));
    }

    /// A media request continues from the calls its previous life computed, its pages named by
    /// the provenance its engine stated, and never from fewer calls than an earlier life
    /// reached.
    #[test]
    fn a_media_request_continues_from_the_calls_it_computed() {
        let mut record = Request::Media(Box::new(proto::request::MediaRequest {
            request_id: RequestId(3),
            trace: 0,
            priority: 0,
            media: hlse::request::Media::default(),
            cache: CachePolicy::default(),
            containers: Vec::new(),
        }));
        let drained = Migration::of(&migratable(MigrationCause::Drain, 0, &[]), 4, None).unwrap();
        let provenance = CacheResume {
            epoch: 4,
            request_id: 17,
            num_computed_tokens: 0,
        };

        let first = continuation(&mut record, &drained, None, Some(provenance), 9);
        assert_eq!(
            first.cache().resume,
            Some(CacheResume {
                num_computed_tokens: 9,
                ..provenance
            })
        );

        let later = continuation(&mut record, &drained, None, None, 5);
        assert_eq!(
            later
                .cache()
                .resume
                .map(|resume| resume.num_computed_tokens),
            Some(9)
        );
    }

    /// A stream wired to `WriteAheadLog` and `ReplayBuffer` records real prefill/decode batches
    /// and cleanly terminates with `Event::Error` on soft-fault rollback when trial tokens already
    /// crossed `emitted_cursor` instead of stitching contradictory text.
    #[tokio::test]
    async fn wal_terminates_stream_whose_trial_tokens_crossed_emitted_cursor_and_records_replay() {
        let wal = Arc::new(WriteAheadLog::new());
        let replay = Arc::new(ReplayBuffer::default());
        let (engine, _script) = scripted_client(1, |_| {
            vec![
                Event::Scheduled {
                    queued_at: 0.0,
                    scheduled_at: 0.0,
                    cached_tokens: 0,
                },
                Event::TextToken {
                    id: 101,
                    logprob: None,
                },
                Event::TextToken {
                    id: 102,
                    logprob: None,
                },
                Event::TextToken {
                    id: 103,
                    logprob: None,
                },
            ]
        });
        let engine = Arc::new(engine);
        let hold = Arc::new(RequestHold::new());
        hold.set_target(HoldTarget::Engine(Arc::clone(&engine)));
        let migrator = Migrator::new(Arc::clone(&hold), 0, None).with_wal_and_replay(
            Arc::clone(&wal),
            Arc::clone(&replay),
            64,
            64,
        );

        let (mut events, _) = migrator
            .submit(Request::Generation(Box::new(request(4))), None, None)
            .await
            .unwrap();

        // Consume Scheduled + first clean token before trial.
        assert!(matches!(events.recv().await, Some(Event::Scheduled { .. })));
        assert!(matches!(
            events.recv().await,
            Some(Event::TextToken { id: 101, .. })
        ));
        assert_eq!(wal.active_count(), 1);

        // Enter Trial generation 9 and deliver a trial-tainted token past emitted_cursor.
        wal.enter_trial(9);
        assert!(matches!(
            events.recv().await,
            Some(Event::TextToken { id: 102, .. })
        ));

        // Real prefill + decode rows were recorded into ReplayBuffer.
        let batches = replay.snapshot(&proto::replay::ReplayFilter::default());
        assert!(!batches.is_empty(), "real traffic populated ReplayBuffer");

        // Soft-fault rollback detects emitted trial token and terminates stream cleanly.
        let plan = wal.plan_soft_fault_recovery("trial NaN");
        assert_eq!(plan.terminated_count(), 1);
        match events.recv().await {
            Some(Event::Error { message }) => {
                assert!(message.contains("emitted past cursor"), "{message}");
            }
            other => panic!("expected clean WAL termination Event::Error, got {other:?}"),
        }
        assert_eq!(wal.active_count(), 0);
    }
}
