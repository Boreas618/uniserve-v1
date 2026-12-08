//! Zero-cost static scheduling class composition (`SchedClass` + `Compose`).
//!
//! Inspired by OS scheduling classes (Linux `sched_class`), each policy implements only the
//! orthogonal decision hooks it specializes—request ordering, step budget capping, group
//! placement, shortage victim ordering, and admission rejection—using associated key types so
//! unspecialized axes compile away as zero-sized `()` tuples.
//!
//! [`Compose<A, B>`] combines any two [`SchedClass`] implementations statically and implements
//! both [`SchedClass`] (allowing arbitrary nesting via [`SchedClass::compose`]) and
//! [`hlse::schedule::Schedule`] (allowing direct registration with
//! `hlse::register::policy::schedule`).

use std::cmp::Reverse;
use std::num::NonZeroU32;

use hlse::decision::{Candidates, Pick};
use hlse::request::Request;
use hlse::schedule::{self, Batch, Block, Budget, Group, Packing, Schedule, Shortage, Victim};
use hlse::time::Instant;

/// Wire tag identifying soft state serialized by [`Compose`].
const COMPOSE_STATE: u32 = 0x436d_7031;

/// Maximum prefill tokens scheduled in a single step when active decodes are also running.
///
/// Slicing long unique-suffix prefills into 256-token chunks when decodes are in flight bounds
/// decode inter-token latency spikes (`Arrival` alternates 256-token prompt chunks with decode
/// batches; `ChunkedPrefill` caps prefill work attached to a decode step), aligns with captured
/// prefill buckets, KV page sizes, and recurrent checkpoint intervals, and leaves pure-prefill
/// steps (no active decodes) at the full `chunked_prefill_size`.
pub(crate) const DECODE_INTERLEAVE_PREFILL_TOKENS: u32 = 256;

/// Outcome of a [`SchedClass`] choosing a group for a waiting request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    /// Defer group selection to the next composed class, or default worst-fit if none decides.
    Defer,
    /// Admit the request onto `group`, reserving `reserved` positions there.
    Admit { group: usize, reserved: u32 },
    /// No group satisfies this class's room constraints; stop admission for the step.
    NoRoom,
}

/// Composable scheduling policy class evaluated statically without dynamic dispatch.
///
/// Associated keys compose lexicographically in [`Compose<A, B>`] as `(A::Key, B::Key)`.
/// Classes that do not specialize an ordering axis use `()` (zero-sized, zero runtime overhead).
pub trait SchedClass: hlse::Checkpointable {
    /// Ordering key for waiting requests (smaller is admitted earlier; arrival breaks ties).
    type WaitingKey: Ord;

    /// Ordering key for shortage preemption victims (smaller is evicted earlier; latest arrival
    /// breaks ties).
    type VictimKey: Ord;

    /// Called once at the start of `pick` so stateful classes can record budget shapes or
    /// initialize per-step quotas.
    fn begin_step(&mut self, _budget: &Budget) {}

    /// Whether running decodes (`generated() > 0`) compute unchunked before running prefills.
    fn decodes_first(&self) -> bool {
        false
    }

    /// Ordering key for waiting request `request`.
    fn rank_waiting(&self, _request: &Request) -> Self::WaitingKey;

    /// Upper bound on tokens a running request may take in this step, tightening `allowed`.
    fn cap_running(&self, _request: &Request, _budget: &Budget, allowed: u32) -> u32 {
        allowed
    }

    /// Upper bound on tokens a waiting request may take on admission, tightening `allowed`.
    /// Returning `0` stops admission for the remainder of the step.
    fn cap_waiting(&self, _request: &Request, _budget: &Budget, allowed: u32) -> u32 {
        allowed
    }

    /// Upper bound on total prefill tokens scheduled in a step that also runs decodes (`None`
    /// imposes no bound beyond `chunked_prefill_size` and `budget.tokens`).
    fn decode_interleave_prefill_tokens(&self) -> Option<u32> {
        None
    }

    /// Invoked after `request` receives `tokens` in the current step so per-step token shares
    /// can be debited.
    fn on_scheduled(&mut self, _request: &Request, _tokens: NonZeroU32) {}

    /// Selects a group for waiting `request` with `pending` pending tokens.
    fn place_group(
        &self,
        _request: &Request,
        _pending: NonZeroU32,
        _step: &Packing<'_>,
    ) -> Placement {
        Placement::Defer
    }

    /// Whether a shortage may evict held shared blocks (after unheld shared blocks) before
    /// preempting running requests.
    fn evict_held_blocks(&self) -> bool {
        false
    }

    /// Ordering key for a running request on the short group during `preempt` (smaller goes first).
    fn victim_key(&self, _request: &Request) -> Self::VictimKey;

    /// Whether waiting request `request` (admission not yet started) should be rejected at `now`.
    fn reject_waiting(&self, _request: &Request, _now: Instant, _chunk: u32) -> bool {
        false
    }

    /// Statically composes `self` with `other`, producing a zero-cost [`Compose`] schedule.
    fn compose<B: SchedClass>(self, other: B) -> Compose<Self, B>
    where
        Self: Sized,
    {
        Compose(self, other)
    }
}

/// Zero-cost static composition of two [`SchedClass`] policies.
///
/// - `begin_step` / `on_scheduled`: runs `self.0` then `self.1`.
/// - `decodes_first` / `evict_held_blocks` / `reject_waiting`: logical OR of both policies.
/// - `rank_waiting` / `victim_key`: lexicographic tuple `(A, B)`, so `self.0` takes precedence
///   and `self.1` breaks ties (or dominates if `self.0` uses `()`).
/// - `cap_running` / `cap_waiting`: chains both token bounds (tighter bound wins).
/// - `place_group`: uses `self.0` if it decides (`Admit` / `NoRoom`), otherwise delegates to `self.1`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Compose<A, B>(pub A, pub B);

impl<A: SchedClass, B: SchedClass> SchedClass for Compose<A, B> {
    type WaitingKey = (A::WaitingKey, B::WaitingKey);
    type VictimKey = (A::VictimKey, B::VictimKey);

    fn begin_step(&mut self, budget: &Budget) {
        self.0.begin_step(budget);
        self.1.begin_step(budget);
    }

    fn decodes_first(&self) -> bool {
        self.0.decodes_first() || self.1.decodes_first()
    }

    fn rank_waiting(&self, request: &Request) -> Self::WaitingKey {
        (self.0.rank_waiting(request), self.1.rank_waiting(request))
    }

    fn cap_running(&self, request: &Request, budget: &Budget, allowed: u32) -> u32 {
        let first = self.0.cap_running(request, budget, allowed);
        self.1.cap_running(request, budget, first)
    }

    fn cap_waiting(&self, request: &Request, budget: &Budget, allowed: u32) -> u32 {
        let first = self.0.cap_waiting(request, budget, allowed);
        self.1.cap_waiting(request, budget, first)
    }

    fn decode_interleave_prefill_tokens(&self) -> Option<u32> {
        match (
            self.0.decode_interleave_prefill_tokens(),
            self.1.decode_interleave_prefill_tokens(),
        ) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    fn on_scheduled(&mut self, request: &Request, tokens: NonZeroU32) {
        self.0.on_scheduled(request, tokens);
        self.1.on_scheduled(request, tokens);
    }

    fn place_group(&self, request: &Request, pending: NonZeroU32, step: &Packing<'_>) -> Placement {
        match self.0.place_group(request, pending, step) {
            Placement::Defer => self.1.place_group(request, pending, step),
            decided => decided,
        }
    }

    fn evict_held_blocks(&self) -> bool {
        self.0.evict_held_blocks() || self.1.evict_held_blocks()
    }

    fn victim_key(&self, request: &Request) -> Self::VictimKey {
        (self.0.victim_key(request), self.1.victim_key(request))
    }

    fn reject_waiting(&self, request: &Request, now: Instant, chunk: u32) -> bool {
        self.0.reject_waiting(request, now, chunk) || self.1.reject_waiting(request, now, chunk)
    }
}

impl<A: hlse::Checkpointable, B: hlse::Checkpointable> hlse::Checkpointable for Compose<A, B> {
    fn save(&mut self) -> Vec<u8> {
        let left = self.0.save();
        let right = self.1.save();
        if left.is_empty() && right.is_empty() {
            return Vec::new();
        }
        hlse::abi::encode(&(COMPOSE_STATE, left, right)).unwrap_or_default()
    }

    fn restore(&mut self, state: Vec<u8>) {
        if let Ok((COMPOSE_STATE, left, right)) =
            hlse::abi::decode::<(u32, Vec<u8>, Vec<u8>)>(&state)
        {
            self.0.restore(left);
            self.1.restore(right);
        }
    }
}

impl<A: SchedClass, B: SchedClass> Schedule for Compose<A, B> {
    fn pick<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        groups: Candidates<'s, Group>,
        budget: Budget,
    ) -> Vec<Batch<'s>> {
        pick_class(self, requests, groups, budget)
    }

    fn preempt<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        blocks: Candidates<'s, Block>,
        shortage: Shortage,
    ) -> Vec<Victim<'s>> {
        preempt_class(self, requests, blocks, shortage)
    }

    fn reject<'s>(&mut self, requests: Candidates<'s, Request>) -> Vec<Pick<'s, Request>> {
        reject_class(self, requests)
    }
}

/// Executes [`Schedule::pick`] for any [`SchedClass`] without dynamic dispatch.
pub fn pick_class<'s, C: SchedClass>(
    class: &mut C,
    requests: Candidates<'s, Request>,
    groups: Candidates<'s, Group>,
    budget: Budget,
) -> Vec<Batch<'s>> {
    class.begin_step(&budget);

    let chunk = schedule::chunk();
    let mut step = Packing::new(groups, &budget);
    let (running, waiting) = requests.partition(|request| request.group().is_some());

    let mut prefill_remaining: Option<u32> = None;
    if class.decodes_first() {
        let (decodes, prefills) = running.partition(|request| request.generated() > 0);
        let mut has_decodes = false;
        for (pick, request) in decodes.split() {
            let wanted = class.cap_running(&request, &budget, u32::MAX);
            if let Some(taken) = step.run(pick, &request, wanted) {
                has_decodes = true;
                class.on_scheduled(&request, taken);
            }
        }
        if has_decodes {
            prefill_remaining = class.decode_interleave_prefill_tokens();
        }
        for (pick, request) in prefills.split() {
            let cap = prefill_remaining.map_or(chunk.get(), |rem| chunk.get().min(rem));
            if cap == 0 {
                break;
            }
            let wanted = class.cap_running(&request, &budget, cap);
            if let Some(taken) = step.run(pick, &request, wanted) {
                if let Some(rem) = &mut prefill_remaining {
                    *rem = rem.saturating_sub(taken.get());
                }
                class.on_scheduled(&request, taken);
            }
        }
    } else {
        for (pick, request) in running.split() {
            let wanted = class.cap_running(&request, &budget, chunk.get());
            if let Some(taken) = step.run(pick, &request, wanted) {
                class.on_scheduled(&request, taken);
            }
        }
    }

    let mut waiting: Vec<(Pick<'s, Request>, Request, NonZeroU32)> = waiting
        .split()
        .into_iter()
        .filter_map(|(pick, request)| {
            let pending = NonZeroU32::new(request.pending())?;
            Some((pick, request, pending))
        })
        .collect();
    waiting
        .sort_by_cached_key(|(_, request, _)| (class.rank_waiting(request), request.arrived_at()));

    for (pick, request, pending) in waiting {
        if step.room().is_none() {
            break;
        }
        let cap = prefill_remaining.map_or(pending.min(chunk).get(), |rem| {
            pending.min(chunk).get().min(rem)
        });
        if cap == 0 {
            break;
        }
        let wanted = class.cap_waiting(&request, &budget, cap);
        if wanted == 0 {
            break;
        }
        let (group, reserved) = match class.place_group(&request, pending, &step) {
            Placement::Admit { group, reserved } => (group, reserved),
            Placement::NoRoom => break,
            Placement::Defer => {
                let Some(group) = step.worst_fit(0..step.groups().len(), pending.get()) else {
                    break;
                };
                (group, pending.get())
            }
        };
        if let Some(taken) = step.admit(group, pick, wanted, reserved) {
            if let Some(rem) = &mut prefill_remaining {
                *rem = rem.saturating_sub(taken.get());
            }
            class.on_scheduled(&request, taken);
        }
    }

    step.finish()
}

/// Executes [`Schedule::preempt`] for any [`SchedClass`]: shared blocks first, then the short
/// group's running requests ordered by `(class.victim_key(req), Reverse(arrived_at))`.
pub fn preempt_class<'s, C: SchedClass>(
    class: &C,
    requests: Candidates<'s, Request>,
    blocks: Candidates<'s, Block>,
    shortage: Shortage,
) -> Vec<Victim<'s>> {
    let evict_held = class.evict_held_blocks();
    schedule::reclaim(
        requests,
        blocks,
        shortage,
        |block| {
            if evict_held {
                Some((block.holders() > 0, block.used_at()))
            } else {
                Block::lru(block).map(|used_at| (false, used_at))
            }
        },
        |request| (class.victim_key(request), Reverse(request.arrived_at())),
    )
}

/// Executes [`Schedule::reject`] for any [`SchedClass`].
pub fn reject_class<'s, C: SchedClass>(
    class: &C,
    requests: Candidates<'s, Request>,
) -> Vec<Pick<'s, Request>> {
    let chunk = schedule::chunk().get();
    let now = Instant::now();
    requests
        .split()
        .into_iter()
        .filter(|(_, request)| class.reject_waiting(request, now, chunk))
        .map(|(pick, _)| pick)
        .collect()
}

#[cfg(test)]
mod tests {
    use hlse::schedule::BlockId;
    use hlse::time::Duration;
    use hlse_testing::{Base, Record, budget};

    use crate::{CacheAware, ChunkedPrefill, Deadline, PrefillShare, Reclaim, ShortestFirst};

    use super::*;

    fn waiting(arrived_at: u64, priority: i32, pending: u32) -> Record {
        Record {
            arrived_at,
            priority,
            pending,
            ..Record::default()
        }
    }

    fn decoding(arrived_at: u64, priority: i32, group: usize) -> Record {
        Record {
            arrived_at,
            priority,
            pending: 1,
            generated: 3,
            group: Some(group),
            ..Record::default()
        }
    }

    #[test]
    fn compose_cache_aware_and_chunked_prefill_runs_decodes_first_and_routes_by_hit() {
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 256;
        base.record(1, waiting(1, 0, 1000));
        base.record(2, decoding(2, 0, 0));
        base.hit(1, 1, 512);

        // Order-independent composition: both `Compose(CacheAware, ChunkedPrefill)` and
        // `ChunkedPrefill.compose(CacheAware)` prioritize decodes and place prompts on group 1.
        let mut left = Compose(CacheAware, ChunkedPrefill);
        let mut right = ChunkedPrefill.compose(CacheAware);
        let expected = vec![(0, 2, 1), (1, 1, 256)];

        assert_eq!(
            base.pick(&mut left, &[4096, 4096], budget(2048, 64)),
            expected
        );
        assert_eq!(
            base.pick(&mut right, &[4096, 4096], budget(2048, 64)),
            expected
        );
    }

    #[test]
    fn compose_deadline_prefill_share_and_reclaim_combines_reject_budget_and_eviction() {
        let mut base = Base::default();
        base.record(1, waiting(0, 1, 500));
        base.record(2, waiting(0, 0, 3000));
        base.record(3, decoding(1, 0, 0));
        base.record(4, decoding(2, 5, 0));

        let mut composed = Deadline::new([(1, Duration::from_secs(1))])
            .compose(PrefillShare::new(0.25))
            .compose(Reclaim);

        // Request 1 misses its 1 s deadline at 2 s; request 2 has no deadline.
        base.at(2_000_000_000);
        assert_eq!(base.reject(&mut composed), [1]);

        // Decodes run first, prefill is capped to 25% of 2048 = 512 tokens.
        let mut pick_base = Base::default();
        pick_base.record(2, waiting(0, 0, 3000));
        pick_base.record(3, decoding(1, 0, 0));
        let work = pick_base.pick(&mut composed, &[8192], budget(2048, 64));
        assert_eq!(work, [(0, 3, 1), (0, 2, 512)]);

        // Reclaim evicts unheld then held shared blocks, then PrefillShare/Reclaim request order.
        let blocks = vec![
            Block::new(BlockId(1), 1, Instant::from_nanos(5), 16),
            Block::new(BlockId(2), 0, Instant::from_nanos(10), 16),
        ];
        let victims = base.preempt(&mut composed, Shortage::new(0, 32), blocks);
        assert_eq!(victims, ["block 2", "block 1", "request 4", "request 3"]);
    }

    #[test]
    fn compose_reclaim_and_shortest_first_orders_waiting_by_priority_then_pending() {
        let mut base = Base::default();
        base.record(1, waiting(1, 1, 10));
        base.record(2, waiting(2, 0, 300));
        base.record(3, waiting(3, 0, 50));

        let mut composed = Reclaim.compose(ShortestFirst);
        let work = base.pick(&mut composed, &[4096], budget(8192, 64));

        // Priority 0 before priority 1; within priority 0, 50 pending before 300 pending.
        assert_eq!(work, [(0, 3, 50), (0, 2, 300), (0, 1, 10)]);
    }

    #[test]
    fn compose_checkpointable_round_trips_child_state() {
        use hlse::Checkpointable as _;

        // Stateless composition produces empty state.
        assert!(Reclaim.compose(ShortestFirst).save().is_empty());

        // Stateful composition (Deadline<Arrival> delegates to Arrival) preserves child state.
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 256;
        base.record(
            1,
            Record {
                arrived_at: 1,
                pending: 1000,
                generated: 0,
                group: Some(0),
                ..Record::default()
            },
        );
        base.record(2, decoding(2, 0, 0));

        let mut first = Deadline::new([]);
        assert_eq!(
            base.pick(&mut first, &[4096], budget(8192, 16)),
            [(0, 1, 256)]
        );

        let saved = first.compose(Reclaim).save();
        assert!(!saved.is_empty());

        let mut restored = Deadline::new([]).compose(Reclaim);
        restored.restore(saved);
        assert_eq!(
            base.pick(&mut restored.0, &[4096], budget(8192, 16)),
            [(0, 2, 1)]
        );
    }
}
