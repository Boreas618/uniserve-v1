//! The execution cache: what the scheduler keeps of each request beside the serving machine, to
//! perform its effects (`hlse_core::serving::Admit` inserts an entry, `Forget` removes it).
//!
//! An entry holds what the daemon submitted, which is immutable (the prompt, the sampling
//! parameters, the stop facts, the event window), the request's owner at the buffer pool, and the
//! domain-owned bookkeeping of effects in progress: lifecycle timestamps ([`RequestTiming`]),
//! execution cursor ([`ExecutionCursor`]), consumer flow-control & emission ([`DeliveryState`]),
//! per-owner cache/pin bindings ([`CacheBinding`]), and cross-epoch handoff ([`RequestHandoff`]).
//! It holds no progress: what a request computed, holds and generated is the machine's
//! ([`hlse_core::serving::Serving::view`], `Requests`' record), and nothing here decides what a
//! request computes next.

use std::collections::{BTreeSet, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use proto::request::{
    CacheResume, Event, FinishReason, GenerationRequest, MigrationCause, TokenLogprob,
};
use storage::Key;
use storage::runtime::{GroupId, OwnerId};

use super::images::ImageBlock;
use super::media::MediaWork;

/// The events a request's window keeps free for its terminal events.
pub(super) const TERMINAL_RESERVE: u32 = 2;

/// Lifecycle timestamps for queue-wait, ITL, and latency reporting.
pub(super) struct RequestTiming {
    pub(super) arrival: Instant,
    /// When the machine admitted the request.
    pub(super) admitted: Option<Instant>,
    /// When its last token was sent.
    pub(super) emitted: Instant,
}

impl RequestTiming {
    pub(super) fn new(arrival: Instant) -> Self {
        Self {
            arrival,
            admitted: None,
            emitted: arrival,
        }
    }

    /// Time elapsed between arrival and `at`.
    pub(super) fn wait_at(&self, at: Instant) -> Duration {
        at.saturating_duration_since(self.arrival)
    }

    /// Time spent waiting before first admission, if admitted.
    #[cfg(test)]
    pub(super) fn queue_wait(&self) -> Option<Duration> {
        self.admitted.map(|admitted| self.wait_at(admitted))
    }
}

/// Active device-slot execution cursor for a request.
#[derive(Default)]
pub(super) struct ExecutionCursor {
    /// Whether the group's slot started the request's sampling state (`NewSlot`).
    pub(super) seen: bool,
    /// The prompt positions a launched chunk scored, from the first: a chunk computed again
    /// scores none of them twice.
    pub(super) scored: usize,
    /// The function the model stated for its next step, by its number in the function table.
    pub(super) function: Option<u32>,
}

impl ExecutionCursor {
    /// Records that a batch row for this request has been launched on its current device slot,
    /// advancing the high-water prompt-scoring cursor if `scored_to` extends it.
    pub(super) fn mark_launched(&mut self, scored_to: Option<usize>) {
        self.seen = true;
        if let Some(to) = scored_to {
            self.scored = self.scored.max(to);
        }
    }

    /// Clears the device-slot flag when a request moves onto a new group's slot.
    pub(super) fn reset_slot(&mut self) {
        self.seen = false;
    }
}

/// Consumer event flow control, token/logprob buffering, and terminal lifecycle.
pub(super) struct DeliveryState {
    /// Events the consumer can still take, and the most it holds.
    pub(super) credit: u32,
    pub(super) window: u32,
    /// The model's question about the request with the model's answer, held while its consumer's
    /// window lacks room for the events its next step may add; answered once credit returns.
    pub(super) held: Option<(hlse_core::serving::Next, Option<(u32, u32)>)>,
    /// The scores of the tokens its last finished row returned, in order, taken as `Emit` sends
    /// the tokens `Requests` committed.
    pub(super) scores: VecDeque<Vec<TokenLogprob>>,
    /// The tokens committed and not yet sent: sent at the end of the pass that committed them,
    /// the last one judged against the end that follows it.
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
    /// A warm-up request of the engine: its events are dropped.
    pub(super) warm_up: bool,
    /// Whether this request's prompt tokens have already been counted in [`Committed::prompt`]
    /// (initialized to `true` for continuations whose earlier life already counted the prompt).
    pub(super) prompt_counted: bool,
}

impl DeliveryState {
    pub(super) fn new(window: u32, warm_up: bool, prompt_counted: bool) -> Self {
        Self {
            credit: window,
            window,
            held: None,
            scores: VecDeque::new(),
            unsent: Vec::new(),
            sent: 0,
            scheduled: false,
            cancelled: None,
            terminal: None,
            ended: false,
            warm_up,
            prompt_counted,
        }
    }

    /// Whether the consumer window holds `tokens` more tokens (at `events_per_token` each)
    /// while preserving [`TERMINAL_RESERVE`] slots for terminal events.
    pub(super) fn has_room(&self, events_per_token: u32, tokens: u32) -> bool {
        let needed = tokens
            .saturating_mul(events_per_token)
            .saturating_add(TERMINAL_RESERVE);
        self.credit >= needed
    }

    /// Charges `events` against the consumer's flow-control credit.
    pub(super) fn charge(&mut self, events: u32) {
        self.credit = self.credit.saturating_sub(events);
    }

    /// Returns `events` of consumer flow-control credit, capped at `self.window`.
    pub(super) fn replenish(&mut self, events: u32) {
        self.credit = self.credit.saturating_add(events).min(self.window);
    }

    /// Marks the request as having emitted its `Scheduled` event once; returns `true` the first
    /// time it transitions.
    pub(super) fn mark_scheduled(&mut self) -> bool {
        if self.scheduled {
            false
        } else {
            self.scheduled = true;
            true
        }
    }

    /// Marks the request's prompt tokens as counted once; returns `true` the first time.
    pub(super) fn count_prompt_once(&mut self) -> bool {
        !std::mem::replace(&mut self.prompt_counted, true)
    }
}

/// Transient admission-time pin, clone, and host-load state for an owner binding.
#[derive(Default)]
pub(super) struct AdmissionMap {
    /// The runs of shared blocks its maps named that wait for their keys' commits, its admission
    /// map's pins the pool has not answered, and its clones not copied: it forms no step until
    /// none is left.
    pub(super) pins: u32,
    /// Whether an admission map of the request found blocks the pool no longer holds and the
    /// request was admitted again without them.
    pub(super) missed: bool,
    /// The runs of its admission map the pool answered short, until every run is answered:
    /// each its class, the positions `[first, end)` the pool did not pin, and the machine's
    /// identities of the blocks there.
    pub(super) missing: Vec<(u8, u32, u32, Vec<usize>)>,
    /// The `(class, position)` of the blocks the host tier's loads put in the owner's pages
    /// before its admission: its admission's map pins none of them again.
    pub(super) loaded: Vec<(u8, u32)>,
    /// The prompt's tokens its first load from the host tier put in its pages, each once over
    /// its contexts: its host hit, counted once as its hit is; 0 before any load.
    pub(super) hosted: u32,
    /// Its `Pin`s and clones submitted whose answers have not been read: the executor's tables
    /// do not hold the blocks they map yet, so no batch of it reaches the executor until they
    /// are read.
    pub(super) unanswered: u32,
}

impl AdmissionMap {
    /// Whether admission map resolution is still blocking step formation.
    pub(super) fn is_blocking(&self) -> bool {
        self.pins > 0 || !self.missing.is_empty()
    }

    /// Records the blocks loaded from the host tier and returns `Some(tokens)` the first time
    /// a host hit is recorded for this request so stats count it exactly once.
    pub(super) fn record_host_load(&mut self, filled: Vec<(u8, u32)>, tokens: u32) -> Option<u32> {
        self.loaded.extend(filled);
        if self.hosted == 0 {
            self.hosted = tokens;
            Some(tokens)
        } else {
            None
        }
    }

    /// Clears pending pin count and drains recorded short-pin spans `(class, first, end)` when
    /// the request is preempted before its admission map settles.
    pub(super) fn clear_on_preempt(&mut self) -> Vec<(u8, u32, u32)> {
        self.pins = 0;
        std::mem::take(&mut self.missing)
            .into_iter()
            .map(|(class, first, end, _)| (class, first, end))
            .collect()
    }
}

/// Dense per-context block-cell map indexed by `(context, block_index)` with O(1) direct indexing
/// and zero hashing. Contexts are small (`0..~4`) and block indices are contiguous (`0..blocks`).
#[derive(Clone, Debug)]
pub(super) struct CellMap<T> {
    rows: Vec<Vec<Option<T>>>,
    len: usize,
}

impl<T> Default for CellMap<T> {
    fn default() -> Self {
        Self {
            rows: Vec::new(),
            len: 0,
        }
    }
}

impl<T> CellMap<T> {
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Reserves room in `row` when callers know the batch length ahead of time.
    #[inline]
    pub(super) fn reserve(&mut self, _additional: usize) {}

    /// Inserts `value` at `(ctx, idx)`, returning the previous value if occupied.
    #[inline]
    pub(super) fn insert(&mut self, (ctx, idx): (usize, usize), value: T) -> Option<T> {
        if self.rows.len() <= ctx {
            self.rows.resize_with(ctx + 1, Vec::new);
        }
        let row = &mut self.rows[ctx];
        if row.len() <= idx {
            row.resize_with(idx + 1, || None);
        }
        let prev = row[idx].replace(value);
        if prev.is_none() {
            self.len += 1;
        }
        prev
    }

    /// Returns a shared reference to the value at `(ctx, idx)`.
    #[inline]
    pub(super) fn get(&self, &(ctx, idx): &(usize, usize)) -> Option<&T> {
        self.rows.get(ctx)?.get(idx)?.as_ref()
    }

    /// Removes and returns the value at `(ctx, idx)` in O(1) without hashing.
    #[inline]
    pub(super) fn remove(&mut self, &(ctx, idx): &(usize, usize)) -> Option<T> {
        let slot = self.rows.get_mut(ctx)?.get_mut(idx)?;
        let prev = slot.take();
        if prev.is_some() {
            self.len -= 1;
        }
        prev
    }

    /// Iterates every occupied `((ctx, idx), &value)` in ascending `(ctx, idx)` order.
    pub(super) fn iter(&self) -> impl Iterator<Item = ((usize, usize), &T)> {
        self.rows.iter().enumerate().flat_map(|(ctx, row)| {
            row.iter()
                .enumerate()
                .filter_map(move |(idx, slot)| slot.as_ref().map(|v| ((ctx, idx), v)))
        })
    }

    /// Consumes every occupied value in descending `(ctx, idx)` order without sorting.
    pub(super) fn into_descending_values(self) -> impl Iterator<Item = T> {
        self.rows
            .into_iter()
            .rev()
            .flat_map(|row| row.into_iter().rev().flatten())
    }
}

impl<T> Extend<((usize, usize), T)> for CellMap<T> {
    fn extend<I: IntoIterator<Item = ((usize, usize), T)>>(&mut self, iter: I) {
        for (cell, value) in iter {
            self.insert(cell, value);
        }
    }
}

/// Per-owner prefix cache, shared-block map, stray checkpoint, and admission-map binding.
pub(super) struct CacheBinding {
    /// The positions its admission found cached (`Map::prefix`).
    pub(super) cached: u32,
    /// How deep its admission found the blocks of every appended context cached (`Map::reach`):
    /// past `cached` when no snapshot of its overwritten contexts was cached there, so its prompt
    /// steps end there once, and the commit of that step takes the snapshot.
    pub(super) reach: u32,
    /// Whether its commits publish the blocks they fill (`Arrival::no_write` negated): its cache
    /// policy writes, narrowed at its admission to whether the deployment then caches prefixes.
    pub(super) writes: bool,
    /// The checkpoint of its overwritten contexts to restore before its first row, by its
    /// position in the request's state table.
    pub(super) restore: Option<u32>,
    /// The shared blocks the machine maps in its table, by `(context, index)`: those its
    /// admission and its commits mapped and those it published, until released.
    pub(super) shared: CellMap<Key>,
    /// Subset of `shared` cells that entered the owner's BufferPool table via in-place
    /// `Request::Take` while `core::contexts` retained them as duplicate `Cell::Own`, storing
    /// `(group_index, key)` so release/forget/migration symmetrically decrements `AdoptedHolders`.
    pub(super) adopted_shared: CellMap<(usize, Key)>,
    /// The positions of its overwritten contexts the pool placed for its current owner of which
    /// the machine has no cell, as `(class, position)`.
    pub(super) strays: BTreeSet<(u8, u32)>,
    /// The checkpoint block its decode published last, past its prompt: the one its next decode
    /// checkpoint supersedes (`Blocks::supersede`).
    pub(super) decode_checkpoint: Option<usize>,
    /// Transient admission pin/clone/host-load state for this owner binding.
    pub(super) admission: AdmissionMap,
}

impl CacheBinding {
    pub(super) fn new(writes: bool) -> Self {
        Self {
            cached: 0,
            reach: 0,
            writes,
            restore: None,
            shared: CellMap::default(),
            adopted_shared: CellMap::default(),
            strays: BTreeSet::new(),
            decode_checkpoint: None,
            admission: AdmissionMap::default(),
        }
    }

    /// Resets transient checkpoint restore and admission-map state when the request is preempted,
    /// returning any unpinned short-pin spans `(class, first, end)` that `Release` must omit.
    pub(super) fn clear_on_preempt(&mut self) -> Vec<(u8, u32, u32)> {
        self.restore = None;
        self.admission.clear_on_preempt()
    }

    /// Consumes the binding's shared-block tables on `Forget`, returning its adopted-holder
    /// `(group, key)` pairs and its shared block keys in descending `(context, index)` order so
    /// tail/leaf blocks always release into LRU before earlier prefix roots.
    pub(super) fn into_release_order(self) -> (Vec<(usize, Key)>, Vec<Key>) {
        let adopted = self.adopted_shared.into_descending_values().collect();
        let keys = self.shared.into_descending_values().collect();
        (adopted, keys)
    }
}

/// Cross-epoch lending and inter-group migration state for a request.
#[derive(Default)]
pub(super) struct RequestHandoff {
    /// The lend of its committed positions the pool took for the replica that continues it, with
    /// the cause its end names (`Migratable { cause, lend }`).
    pub(super) lent: Option<(proto::request::Lend, MigrationCause)>,
    /// P/D: the pool refused to lend its positions, so it runs on here and lends nothing.
    pub(super) keeps: bool,
    /// Whether its positions are being copied to another group of the scheduler (`Migrate`):
    /// it forms no step until the copy ends.
    pub(super) moving: bool,
}

/// A request's entry in the execution cache, from its arrival to its `Forget`.
pub(super) struct Entry {
    /// What the daemon submitted: prompt, sampling, limits, priority, cache policy, and what a
    /// resumed request generated. Immutable.
    pub(super) input: GenerationRequest,
    /// Pre-normalized opaque request extras shared immutably with the schedule/allocator host
    /// (`ISOLATION_KEY` is excluded and served strictly from the typed `cache.isolation_key`).
    pub(super) extras: Arc<[(String, String)]>,
    /// The prompt as the machine records it: the prompt's tokens with the rows of each image's
    /// block at its place ([`super::images`]), then those a resumed request generated before it
    /// came here.
    pub(super) prompt: Vec<u32>,
    /// The blocks of the request's input images in `prompt`, in record order; empty for a
    /// request without images.
    pub(super) images: Vec<ImageBlock>,
    /// Its owner at the buffer pool and the group it is attached to, from its `Admit` on.
    pub(super) owner: Option<(OwnerId, GroupId)>,
    /// Lifecycle timestamps (arrival, admission, emission).
    pub(super) timing: RequestTiming,
    /// Active slot execution cursor (`seen`, `scored`, `function`).
    pub(super) cursor: ExecutionCursor,
    /// Consumer event flow control, token/score buffering, and terminal lifecycle.
    pub(super) delivery: DeliveryState,
    /// Per-owner prefix cache, shared-block map, strays, and admission-map state.
    pub(super) binding: CacheBinding,
    /// Cross-epoch lending and inter-group move state.
    pub(super) handoff: RequestHandoff,
    /// A media request's record and calls ([`MediaWork`]); `None` for a token request.
    pub(super) media: Option<Box<MediaWork>>,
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
        let prompt_counted = !input.generated_token_ids.is_empty();
        let writes = input.cache.write;
        let extras: Arc<[(String, String)]> = input
            .extras
            .iter()
            .filter(|(k, _)| k.as_str() != super::package::ISOLATION_KEY)
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        Self {
            input,
            extras,
            prompt,
            images: Vec::new(),
            owner: None,
            timing: RequestTiming::new(arrival),
            cursor: ExecutionCursor::default(),
            delivery: DeliveryState::new(window, warm_up, prompt_counted),
            binding: CacheBinding::new(writes),
            handoff: RequestHandoff::default(),
            media: None,
        }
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
        self.delivery.has_room(self.events_per_token(), tokens)
    }

    /// Marks the request as migrating between worker groups so no new step forms while the old
    /// owner's lend is in flight; preserves the old owner's cursor and strays until `Lend` takes
    /// effect ([`Self::apply_group_move_owner`]).
    pub(super) fn begin_group_move(&mut self) {
        self.handoff.moving = true;
    }

    /// Resets the device-slot flag and clears the old owner's strays once `Lend` succeeds and the
    /// request switches to its new target-group owner.
    pub(super) fn apply_group_move_owner(&mut self) {
        self.cursor.reset_slot();
        self.binding.strays.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delivery_credit_enforces_terminal_reserve_and_window_cap() {
        let mut delivery = DeliveryState::new(6, false, false);
        assert!(delivery.has_room(1, 4));
        assert!(!delivery.has_room(1, 5));
        assert!(delivery.has_room(2, 2));
        assert!(!delivery.has_room(2, 3));

        delivery.charge(4);
        assert_eq!(delivery.credit, 2);
        assert!(!delivery.has_room(1, 1));
        delivery.replenish(10);
        assert_eq!(delivery.credit, 6);

        assert!(delivery.mark_scheduled());
        assert!(!delivery.mark_scheduled());
        assert!(delivery.count_prompt_once());
        assert!(!delivery.count_prompt_once());
    }

    #[test]
    fn binding_release_order_puts_leaves_before_prefix_roots() {
        let mut binding = CacheBinding::new(true);
        binding.shared.insert((0, 0), Key([1; 32]));
        binding.shared.insert((0, 2), Key([3; 32]));
        binding.shared.insert((0, 1), Key([2; 32]));
        binding.shared.insert((1, 0), Key([4; 32]));

        let (_, ordered) = binding.into_release_order();
        assert_eq!(
            ordered,
            vec![Key([4; 32]), Key([3; 32]), Key([2; 32]), Key([1; 32])]
        );
    }

    #[test]
    fn timing_and_preempt_clear_enforce_invariants() {
        let t0 = Instant::now();
        let mut timing = RequestTiming::new(t0);
        assert_eq!(timing.queue_wait(), None);
        timing.admitted = Some(t0 + Duration::from_millis(25));
        assert_eq!(timing.queue_wait(), Some(Duration::from_millis(25)));

        let mut binding = CacheBinding::new(true);
        binding.restore = Some(3);
        binding.admission.pins = 2;
        binding.admission.missing.push((0, 4, 6, vec![10, 11]));
        assert!(binding.admission.is_blocking());

        let dropped = binding.clear_on_preempt();
        assert_eq!(dropped, vec![(0, 4, 6)]);
        assert_eq!(binding.restore, None);
        assert!(!binding.admission.is_blocking());
    }
}
