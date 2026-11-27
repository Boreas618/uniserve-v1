//! The execution cache: what the scheduler keeps of each request beside the serving machine, to
//! perform its effects (`evoserve_core::serving::Admit` inserts an entry, `Forget` removes it).
//!
//! An entry holds what the daemon submitted, which is immutable (the prompt, the sampling
//! parameters, the stop facts, the event window), the request's owner at the buffer pool, and the
//! bookkeeping of the effects in progress: the model's question held for the consumer's credit,
//! the scores of the tokens a row returned until their `Emit`, the clocks the statistics and
//! probes read. It holds no progress: what a request computed, holds and generated is the
//! machine's ([`evoserve_core::serving::Serving::view`], `Requests`' record), and nothing here
//! decides what a request computes next.

use std::collections::{BTreeMap, VecDeque};
use std::time::Instant;

use proto::request::{
    CacheResume, Event, FinishReason, GenerationRequest, MigrationCause, RequestId, TokenLogprob,
};
use storage::Key;
use storage::runtime::{GroupId, OwnerId};

use super::images::ImageBlock;

/// The events a request's window keeps free for its terminal events (SD §7.1).
pub(super) const TERMINAL_RESERVE: u32 = 2;

/// A request's entry in the execution cache, from its arrival to its `Forget`.
pub(super) struct Entry {
    /// What the daemon submitted: prompt, sampling, limits, priority, cache policy, and what a
    /// resumed request generated. Immutable.
    pub(super) input: GenerationRequest,
    /// The prompt as the machine records it: the prompt's tokens with the rows of each image's
    /// block at its place ([`super::images`]), then those a resumed request generated before it
    /// came here.
    pub(super) prompt: Vec<u32>,
    /// The blocks of the request's input images in `prompt`, in record order; empty for a
    /// request without images.
    pub(super) images: Vec<ImageBlock>,
    pub(super) arrival: Instant,
    /// When the machine admitted it.
    pub(super) admitted: Option<Instant>,
    /// When its last token was sent.
    pub(super) emitted: Instant,
    /// Its owner at the buffer pool and the group it is attached to, from its `Admit` on.
    pub(super) owner: Option<(OwnerId, GroupId)>,
    /// Whether the group's slot started the request's sampling state (`NewSlot`).
    pub(super) seen: bool,
    /// The positions its admission found cached (`Map::prefix`).
    pub(super) cached: u32,
    /// Whether its commits publish the blocks they fill (`Arrival::no_write` negated): its cache
    /// policy writes, narrowed at its admission to whether the deployment then caches prefixes
    /// (`kv_cache.prefix_caching`). A request that publishes nothing takes no checkpoint of its
    /// overwritten contexts either, so every page it needs follows from this as the machine
    /// holds it.
    pub(super) writes: bool,
    /// The checkpoint of its overwritten contexts to restore before its first row, by its
    /// position in the request's state table, when its admission mapped a cached prefix and no
    /// import has since written the state past it into the live page.
    pub(super) restore: Option<u32>,
    /// The prompt positions a launched chunk scored, from the first: a chunk computed again
    /// scores none of them twice.
    pub(super) scored: usize,
    /// Events the consumer can still take, and the most it holds.
    pub(super) credit: u32,
    pub(super) window: u32,
    /// The model's question about the request with the model's answer, held while its
    /// consumer's window lacks room for the events its next step may add; answered once credit
    /// returns.
    pub(super) held: Option<(evoserve_core::serving::Next, Option<(u32, u32)>)>,
    /// The function the model stated for its next step, by its number in the function table.
    pub(super) function: Option<u32>,
    /// The scores of the tokens its last finished row returned, in order, taken as `Emit` sends
    /// the tokens `Requests` committed.
    pub(super) scores: VecDeque<Vec<TokenLogprob>>,
    /// The tokens committed and not yet sent: sent at the end of the pass that committed them, the
    /// last one judged against the end that follows it.
    pub(super) unsent: Vec<u32>,
    /// Tokens sent to the client on this engine.
    pub(super) sent: u32,
    /// Whether its `Scheduled` event was sent.
    pub(super) scheduled: bool,
    /// The reason a cancellation stated, which its end reports.
    pub(super) cancelled: Option<FinishReason>,
    /// The terminal the scheduler chose for it in place of the machine's end: a request a
    /// prerequisite of whose step the pool refused, or a drain's migration.
    pub(super) terminal: Option<Event>,
    /// Whether its terminal was sent.
    pub(super) ended: bool,
    /// A warm-up request of the engine: its events are dropped (SD §3.2).
    pub(super) warm_up: bool,
    /// The lend of its committed positions the pool took for the replica that continues it, with
    /// the cause its end names (`Migratable { cause, lend }`): `Handoff` for P/D, the drain's
    /// cause for a drain's lend; its owner is the lend's from then.
    pub(super) lent: Option<(proto::request::Lend, MigrationCause)>,
    /// P/D: the pool refused to lend its positions, so it runs on here and lends nothing.
    pub(super) keeps: bool,
    /// The shared blocks the machine maps in its table, by `(context, index)`: those its
    /// admission and its commits mapped and those it published, until released.
    pub(super) shared: BTreeMap<(usize, usize), Key>,
    /// Whether its positions are being copied to another group of the scheduler (`Migrate`):
    /// it forms no step until the copy ends.
    pub(super) moving: bool,
    /// The tokens `Requests` committed to its record on this engine, in order: with `prompt`,
    /// its record, which a published block's event states.
    pub(super) generated: Vec<u32>,
    /// The runs of shared blocks its maps named that wait for their keys' commits, its
    /// admission map's pins the pool has not answered, and its clones not copied: it forms no
    /// step until none is left.
    pub(super) pins: u32,
    /// Whether an admission map of the request found blocks the pool no longer holds and the
    /// request was admitted again without them ([`Scheduler::map_settled`]): a second such map
    /// ends it.
    pub(super) missed: bool,
    /// The runs of its admission map the pool answered short, until every run is answered:
    /// each its class, the positions `[first, end)` the pool did not pin, and the machine's
    /// identities of the blocks there ([`Scheduler::map_short`]).
    pub(super) missing: Vec<(u8, u32, u32, Vec<usize>)>,
    /// The `(class, position)` of the blocks the host tier's loads put in the owner's pages
    /// before its admission: its admission's map pins none of them again.
    pub(super) loaded: Vec<(u8, u32)>,
    /// The prompt's tokens its first load from the host tier put in its pages, each once over
    /// its contexts: its host hit, counted once as its hit is; 0 before any load.
    pub(super) hosted: u32,
    /// Its `Pin`s and clones submitted whose answers have not been read: the executor's tables
    /// do not hold the blocks they map yet, so no batch of it reaches the executor until they
    /// are read ([`super::Scheduler::submit_queued`]).
    pub(super) unanswered: u32,
    /// The checkpoints a `Grow` placed for it that no commit of the machine snapshotted yet,
    /// as `(class, position)`: a step whose drafts were taken back before the block's end its
    /// checkpoint names leaves one the machine has no cell for. A later commit that crosses that
    /// end snapshots into it; a preemption releases it ([`super::Scheduler::release`]).
    pub(super) checkpoints: std::collections::BTreeSet<(u8, u32)>,
    /// A media request's record and calls (`super::media`); `None` for a token request, whose
    /// `input` is what the daemon submitted. A media request's `input` is the record the machine
    /// keeps of it: a generation of nothing whose prompt is its calls.
    pub(super) media: Option<Box<super::media::MediaWork>>,
}

impl Entry {
    /// The entry of `input`, which arrived at `arrival` under the event window `window`: a request
    /// that arrives without a continuation is named for one under `epoch`.
    pub(super) fn new(
        mut input: GenerationRequest,
        epoch: u64,
        arrival: Instant,
        window: u32,
        warm_up: bool,
    ) -> Self {
        if input.cache.resume.is_none() {
            input.cache.resume = Some(CacheResume {
                epoch,
                request_id: input.request_id.0,
                num_computed_tokens: 0,
            });
        }
        let mut prompt = input.prompt_token_ids.clone();
        prompt.extend_from_slice(&input.generated_token_ids);
        let writes = input.cache.write;
        Self {
            input,
            prompt,
            images: Vec::new(),
            arrival,
            admitted: None,
            emitted: arrival,
            owner: None,
            seen: false,
            cached: 0,
            writes,
            restore: None,
            scored: 0,
            credit: window,
            window,
            held: None,
            function: None,
            scores: VecDeque::new(),
            unsent: Vec::new(),
            sent: 0,
            scheduled: false,
            cancelled: None,
            terminal: None,
            ended: false,
            warm_up,
            lent: None,
            keeps: false,
            shared: BTreeMap::new(),
            moving: false,
            generated: Vec::new(),
            pins: 0,
            missed: false,
            missing: Vec::new(),
            loaded: Vec::new(),
            hosted: 0,
            unanswered: 0,
            checkpoints: std::collections::BTreeSet::new(),
            media: None,
        }
    }

    /// The request's id.
    pub(super) fn id(&self) -> RequestId {
        self.input.request_id
    }

    /// The events one token may add: the token, and its scores when the request asks for them.
    pub(super) fn events_per_token(&self) -> u32 {
        if self.input.sampling.generated_logprobs_requested() {
            2
        } else {
            1
        }
    }

    /// Whether the consumer's window holds the events of `tokens` more tokens beside the terminal
    /// events.
    pub(super) fn has_room(&self, tokens: u32) -> bool {
        let needed = tokens
            .saturating_mul(self.events_per_token())
            .saturating_add(TERMINAL_RESERVE);
        self.credit >= needed
    }
}
