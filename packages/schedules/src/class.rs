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

use crate::checkpoint::{self, checkpoint_state};
use crate::roles::Role;

/// Magic tag for [`Compose`] soft-state checkpoint snapshots; wire version is derived
/// automatically from [`ComposeCheckpoint`]'s structural [`checkpoint::Schema::FINGERPRINT`].
const CHECKPOINT_MAGIC: [u8; 4] = *b"CMPS";

checkpoint_state! {
    struct ComposeCheckpoint {
        left: Vec<u8>,
        right: Vec<u8>,
    }
}

/// A runnable running request snapshot cached once per step to avoid repeated host crossings.
pub(crate) struct Running<'s> {
    pub(crate) pick: Pick<'s, Request>,
    pub(crate) request: Request,
    pub(crate) held: usize,
    pub(crate) pending: u32,
    pub(crate) role: Role,
    pub(crate) emitted_at: Instant,
    pub(crate) arrived_at: Instant,
    pub(crate) id: u64,
}

impl<'s> Running<'s> {
    /// Reads every running candidate that still has pending tokens and belongs to a group in
    /// `step`, caching its per-step fields from the base once.
    pub(crate) fn collect(running: Candidates<'s, Request>, step: &Packing<'_>) -> Vec<Self> {
        running
            .split()
            .into_iter()
            .filter_map(|(pick, request)| {
                let held = step.holding(&request)?;
                let pending = request.pending();
                if pending == 0 {
                    return None;
                }
                Some(Self {
                    pick,
                    held,
                    pending,
                    role: Role::of(&request),
                    emitted_at: request.emitted_at(),
                    arrived_at: request.arrived_at(),
                    id: request.id().0,
                    request,
                })
            })
            .collect()
    }

    /// Fairness ordering key for running decodes: longest wait since last emitted token first,
    /// then earliest arrival, then request id.
    pub(crate) fn decode_order(&self) -> (Instant, Instant, u64) {
        (self.emitted_at, self.arrived_at, self.id)
    }
}

/// Outcome of a [`SchedClass`] choosing a group for a waiting request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdmissionDecision {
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

    /// Invoked after `request` receives `tokens` in the current step so per-step token shares
    /// can be debited.
    fn on_scheduled(&mut self, _request: &Request, _tokens: NonZeroU32) {}

    /// Selects a group for waiting `request` with `pending` pending tokens.
    fn place_group(
        &self,
        _request: &Request,
        _pending: NonZeroU32,
        _step: &Packing<'_>,
    ) -> AdmissionDecision {
        AdmissionDecision::Defer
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

    fn on_scheduled(&mut self, request: &Request, tokens: NonZeroU32) {
        self.0.on_scheduled(request, tokens);
        self.1.on_scheduled(request, tokens);
    }

    fn place_group(
        &self,
        request: &Request,
        pending: NonZeroU32,
        step: &Packing<'_>,
    ) -> AdmissionDecision {
        match self.0.place_group(request, pending, step) {
            AdmissionDecision::Defer => self.1.place_group(request, pending, step),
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
        checkpoint::encode(CHECKPOINT_MAGIC, &ComposeCheckpoint { left, right })
    }

    fn restore(&mut self, state: Vec<u8>) {
        if let Some(saved) = checkpoint::decode::<ComposeCheckpoint>(CHECKPOINT_MAGIC, &state) {
            self.0.restore(saved.left);
            self.1.restore(saved.right);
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

    let mut running = Running::collect(running, &step);
    if class.decodes_first() {
        let (mut decodes, prefills): (Vec<_>, Vec<_>) = running
            .into_iter()
            .partition(|item| item.role == Role::Decode);
        decodes.sort_by_key(Running::decode_order);
        for item in decodes {
            let wanted = class.cap_running(&item.request, &budget, u32::MAX);
            if let Some(taken) = step.place(item.held, item.pick, item.pending.min(wanted)) {
                class.on_scheduled(&item.request, taken);
            }
        }
        for item in prefills {
            let wanted = class.cap_running(&item.request, &budget, chunk.get());
            if let Some(taken) = step.place(item.held, item.pick, item.pending.min(wanted)) {
                class.on_scheduled(&item.request, taken);
            }
        }
    } else {
        running.sort_by_key(Running::decode_order);
        for item in running {
            let wanted = class.cap_running(&item.request, &budget, chunk.get());
            if let Some(taken) = step.place(item.held, item.pick, item.pending.min(wanted)) {
                class.on_scheduled(&item.request, taken);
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
        let wanted = class.cap_waiting(&request, &budget, pending.min(chunk).get());
        if wanted == 0 {
            break;
        }
        let (group, reserved) = match class.place_group(&request, pending, &step) {
            AdmissionDecision::Admit { group, reserved } => (group, reserved),
            AdmissionDecision::NoRoom => break,
            AdmissionDecision::Defer => {
                let tie_start = (request.id().0 as usize).saturating_sub(1);
                let Some(group) =
                    step.worst_fit_from(0..step.groups().len(), pending.get(), tie_start)
                else {
                    break;
                };
                (group, pending.get())
            }
        };
        if let Some(taken) = step.admit(group, pick, wanted, reserved) {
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

        // Stateful composition (Deadline<Fcfs> delegates to Fcfs) preserves child state.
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

    #[test]
    fn pick_class_orders_decodes_by_longest_wait_before_running_prefills() {
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 256;
        base.record(
            1,
            Record {
                arrived_at: 1,
                emitted_at: 30,
                pending: 1,
                generated: 4,
                group: Some(0),
                ..Record::default()
            },
        );
        base.record(
            2,
            Record {
                arrived_at: 2,
                emitted_at: 10,
                pending: 1,
                generated: 4,
                group: Some(0),
                ..Record::default()
            },
        );
        base.record(
            3,
            Record {
                arrived_at: 3,
                emitted_at: 20,
                pending: 1,
                generated: 4,
                group: Some(0),
                ..Record::default()
            },
        );
        base.record(
            4,
            Record {
                arrived_at: 4,
                emitted_at: 1,
                pending: 1024,
                generated: 0,
                group: Some(0),
                ..Record::default()
            },
        );

        // Budget allows only 2 requests: longest-waiting decodes 2 (emitted 10) and 3 (emitted 20)
        // run before decode 1 (emitted 30) and before running prompt 4.
        let mut sched = ChunkedPrefill.compose(CacheAware);
        assert_eq!(
            base.pick(&mut sched, &[4096], budget(8192, 2)),
            [(0, 2, 1), (0, 3, 1)]
        );
    }
}
