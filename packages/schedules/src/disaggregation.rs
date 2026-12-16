//! Prefill and decode disaggregation and its ratio: a schedule whose first groups compute
//! prompts and whose other groups compute decodes, as many of each as the demand asks.
//!
//! Requests that have produced no token (`generated() == 0`) are admitted to the prefill
//! groups; requests that have are computed on the decode groups. A request that produced its
//! first token on a prefill group appears in a decode group's batch, the one computing the
//! fewest requests, and the base migrates its contexts there. A prompt continues on the
//! group it began on, so a change of the ratio moves no prompt half computed.
//!
//! How many groups prefill follows the demand the queue shows: the tokens waiting in prefill
//! (every pending token of the requests with no token yet) against the tokens waiting in decode
//! (the pending tokens of the others), each smoothed over about a second of the base's clock
//! (an exponentially weighted moving average) so that one step's burst does not move the ratio.
//! The groups are divided in proportion, at least one of each when there are two or more; with
//! one group, that group computes both. Called by the leader over the replicas as groups, the
//! same rule sends a new request to a prefill replica and, asked again once it has a token, to a
//! decode replica.
//!
//! In a shortage, the shared blocks no record holds are given up first, the least recently read
//! first; then the short group's running requests, the latest arrival first.
//!
//! It rejects no request: a waiting request waits until a step admits it.

use std::cmp::Reverse;
use std::num::NonZeroU32;

use hlse::decision::Candidates;
use hlse::register;
use hlse::request::Request;
use hlse::schedule::{
    self, Batch, Block, Bucket, Budget, Group, Packing, Schedule, Shortage, Victim,
};
use hlse::time::Instant;

use crate::checkpoint::{self, checkpoint_state};
use crate::phase::{self, Cadence, PhasePolicy, PhaseTurn};
use crate::roles::{self, ContinuationFit, Role, RoleOrder, RoleSplit};

/// Prompts on one end of the group list and decodes on the other, split in proportion to queued
/// token demand.
pub struct DemandSplit {
    /// Time constant of the demand moving average, in seconds (`0.0` applies each reading
    /// immediately without smoothing).
    smoothing_seconds: f64,
    /// Prefill group share used when total observed demand is zero, in `[0.0, 1.0]`.
    idle_prefill_share: f64,
    /// Static placement order of prefill vs. decode groups (`PrefillFirst` by default).
    order: RoleOrder,
    /// The smoothed compute-time demand in prefill and in decode (microseconds when `budget.buckets`
    /// carries measured timings, else normalized step units). Soft state: a replaced package starts
    /// again from the next queue it reads.
    prefill: f64,
    decode: f64,
    /// When the averages last took a queue in; `None` before the first.
    at: Option<Instant>,
    /// Last active `(groups, prefill_count)` split for deadband hysteresis and smooth 1-group-per-
    /// step transitions (prevents oscillation / migration storms across the `k ± 0.5` boundary).
    active_prefill: Option<(usize, usize)>,
    /// Smooth deficit turn tracker for groups holding both running decodes and running prompts.
    phase_turn: PhaseTurn,
    /// Round-robin tie-breaking cursor across equally roomy prefill groups.
    prefill_turn: usize,
    /// Round-robin tie-breaking cursor across equally loaded decode groups.
    decode_turn: usize,
}

impl DemandSplit {
    /// Creates a demand-driven split with explicit finite EWMA smoothing time constant
    /// (`>= 0.0` seconds; `0.0` applies readings immediately) and finite idle prefill share
    /// (`[0.0, 1.0]`).
    ///
    /// # Panics
    ///
    /// Panics if `smoothing_seconds` is non-finite or negative, or if `idle_prefill_share` is
    /// non-finite or outside `[0.0, 1.0]`.
    pub fn new(smoothing_seconds: f64, idle_prefill_share: f64) -> Self {
        assert!(
            smoothing_seconds.is_finite() && smoothing_seconds >= 0.0,
            "DemandSplit smoothing_seconds must be finite and >= 0.0, got {smoothing_seconds}"
        );
        roles::assert_share("DemandSplit idle_prefill_share", idle_prefill_share);
        Self {
            smoothing_seconds,
            idle_prefill_share,
            order: RoleOrder::PrefillFirst,
            prefill: 0.0,
            decode: 0.0,
            at: None,
            active_prefill: None,
            phase_turn: PhaseTurn::decode_first(),
            prefill_turn: 0,
            decode_turn: 0,
        }
    }

    /// Configures whether prefill groups occupy the leading or trailing slice of the group list.
    pub fn with_order(mut self, order: RoleOrder) -> Self {
        self.order = order;
        self
    }

    /// Measures queued prefill and decode work in compatible GPU-time units:
    /// - When `budget.buckets` carries profiled timings for both phases, prefill demand is
    ///   `prefill_tokens * (t_prefill / bucket_prefill_tokens)` (compute-bound µs) and decode
    ///   demand is `t_decode * max(1, decode_requests / bucket_decode_requests)` (bandwidth-bound
    ///   µs).
    /// - When no profiled buckets are present, compares normalized step units
    ///   (`prefill_tokens / step_prefill_tokens` vs `max(1, decode_requests / step_decode_cap)`).
    fn measure_demand(
        requests: &Candidates<'_, Request>,
        budget: &Budget,
        chunk: NonZeroU32,
    ) -> (f64, f64) {
        let mut prefill_tokens: u64 = 0;
        let mut decode_requests: u32 = 0;
        for request in requests.iter() {
            match Role::of(request) {
                Role::Prefill => {
                    prefill_tokens = prefill_tokens.saturating_add(u64::from(request.pending()));
                }
                Role::Decode => {
                    if request.pending() > 0 {
                        decode_requests = decode_requests.saturating_add(1);
                    }
                }
            }
        }

        let wanted_rows = decode_requests.max(1);
        let decode_bucket = budget
            .buckets
            .iter()
            .filter(|b| b.flags & Bucket::PROGRESS != 0 && b.micros > 0 && b.requests > 0)
            .filter(|b| b.requests >= wanted_rows)
            .min_by_key(|b| (b.requests, b.tokens))
            .or_else(|| {
                budget
                    .buckets
                    .iter()
                    .filter(|b| b.flags & Bucket::PROGRESS != 0 && b.micros > 0 && b.requests > 0)
                    .max_by_key(|b| (b.requests, b.tokens))
            });

        let wanted_tokens = chunk.get().min(budget.tokens).max(1);
        let prefill_bucket = budget
            .buckets
            .iter()
            .filter(|b| b.flags == 0 && b.micros > 0 && b.tokens > 0)
            .filter(|b| b.tokens >= wanted_tokens)
            .min_by_key(|b| (b.tokens, b.requests))
            .or_else(|| {
                budget
                    .buckets
                    .iter()
                    .filter(|b| b.flags == 0 && b.micros > 0 && b.tokens > 0)
                    .max_by_key(|b| (b.tokens, b.requests))
            });

        if let (Some(d_bucket), Some(p_bucket)) = (decode_bucket, prefill_bucket) {
            let prefill_us =
                (prefill_tokens as f64) * ((p_bucket.micros as f64) / f64::from(p_bucket.tokens));
            let decode_us = if decode_requests == 0 {
                0.0
            } else {
                let steps = (f64::from(decode_requests) / f64::from(d_bucket.requests)).max(1.0);
                (d_bucket.micros as f64) * steps
            };
            return (prefill_us, decode_us);
        }

        let max_running = schedule::options().max_running_requests;
        let decode_cap = if max_running > 0 {
            budget.requests.min(max_running)
        } else {
            budget.requests
        }
        .max(1);
        let prefill_steps = (prefill_tokens as f64) / f64::from(wanted_tokens);
        let decode_steps = if decode_requests == 0 {
            0.0
        } else {
            (f64::from(decode_requests) / f64::from(decode_cap)).max(1.0)
        };
        (prefill_steps, decode_steps)
    }

    /// Takes the demand the step's `requests` show into the averages, at the step's instant.
    fn observe(&mut self, requests: &Candidates<'_, Request>, budget: &Budget, chunk: NonZeroU32) {
        let (prefill, decode) = Self::measure_demand(requests, budget, chunk);

        // The weight of the new reading grows with the time since the last one.
        let now = Instant::now();
        let weight = match self.at {
            None => 1.0,
            Some(_) if self.smoothing_seconds <= 0.0 => 1.0,
            Some(at) => 1.0 - (-(now - at).as_secs_f64() / self.smoothing_seconds).exp(),
        };
        self.prefill += weight * (prefill - self.prefill);
        self.decode += weight * (decode - self.decode);
        self.at = Some(now);
    }

    /// Current smoothed prefill work fraction in `[0.0, 1.0]`.
    fn prefill_share(&self) -> f64 {
        let total = self.prefill + self.decode;
        if total > 0.0 {
            self.prefill / total
        } else {
            self.idle_prefill_share
        }
    }

    /// Divides `groups` into prefill and decode roles in proportion to smoothed compute-time
    /// demand, applying quarter-group deadband hysteresis and stepping at most 1 group per
    /// transition to prevent boundary oscillation and whole-cluster migration storms.
    fn update_roles(&mut self, groups: usize) -> RoleSplit {
        if groups < 2 {
            return RoleSplit::shared(groups);
        }
        let share = self.prefill_share();
        let count = match self.active_prefill {
            Some((prev_groups, current)) if prev_groups == groups => {
                let target = (groups as f64 * share).clamp(1.0, (groups - 1) as f64);
                // Require crossing half a quantization step plus a quarter-group deadband
                // (`±0.75`) before moving by at most one group.
                if target >= (current as f64) + 0.75 && current + 1 < groups {
                    current + 1
                } else if target <= (current as f64) - 0.75 && current > 1 {
                    current - 1
                } else {
                    current
                }
            }
            _ => RoleSplit::from_share(groups, share).prefill_count(),
        };
        self.active_prefill = Some((groups, count));
        RoleSplit::from_count(groups, count).with_order(self.order)
    }

    #[cfg(test)]
    fn prefill_groups(&self, groups: usize) -> usize {
        if groups < 2 {
            return groups;
        }
        match self.active_prefill {
            Some((prev_groups, current)) if prev_groups == groups => current,
            _ => RoleSplit::from_share(groups, self.prefill_share()).prefill_count(),
        }
    }
}

struct DemandPhasePolicy<'a> {
    budget: &'a Budget,
    chunk: NonZeroU32,
    fallback_share: f64,
    decode_turn: &'a mut usize,
}

impl PhasePolicy for DemandPhasePolicy<'_> {
    fn cadence(&self, active_decodes: u32) -> Cadence {
        Cadence::from_time_share(
            self.budget,
            self.chunk.get(),
            active_decodes,
            self.fallback_share,
        )
    }

    fn transfer_target(
        &mut self,
        step: &Packing<'_>,
        roles: RoleSplit,
        prompt_busy: &[bool],
    ) -> Option<usize> {
        let index = roles.transfer_target_from(step, prompt_busy, *self.decode_turn)?;
        *self.decode_turn = index + 1;
        Some(index)
    }
}

/// Magic tag for [`DemandSplit`] checkpoint snapshots; wire version is derived automatically from
/// [`DemandSplitCheckpoint`]'s structural [`checkpoint::Schema::FINGERPRINT`].
const CHECKPOINT_MAGIC: [u8; 4] = *b"DMND";

checkpoint_state! {
    struct DemandSplitCheckpoint {
        prefill: f64,
        decode: f64,
        at_nanos: Option<u64>,
        active_prefill: Option<(u64, u64)>,
        phase_turn: PhaseTurn,
        prefill_turn: u64,
        decode_turn: u64,
    }
}

impl hlse::Checkpointable for DemandSplit {
    fn save(&mut self) -> Vec<u8> {
        let payload = DemandSplitCheckpoint {
            prefill: self.prefill,
            decode: self.decode,
            at_nanos: self.at.map(Instant::as_nanos),
            active_prefill: self
                .active_prefill
                .map(|(groups, count)| (groups as u64, count as u64)),
            phase_turn: self.phase_turn,
            prefill_turn: self.prefill_turn as u64,
            decode_turn: self.decode_turn as u64,
        };
        checkpoint::encode(CHECKPOINT_MAGIC, &payload)
    }

    fn restore(&mut self, state: Vec<u8>) {
        let Some(saved) = checkpoint::decode::<DemandSplitCheckpoint>(CHECKPOINT_MAGIC, &state)
        else {
            return;
        };
        if !saved.prefill.is_finite()
            || saved.prefill < 0.0
            || !saved.decode.is_finite()
            || saved.decode < 0.0
        {
            return;
        }
        let active_prefill = match saved.active_prefill {
            Some((g, c)) => {
                let (Ok(g), Ok(c)) = (usize::try_from(g), usize::try_from(c)) else {
                    return;
                };
                Some((g, c))
            }
            None => None,
        };
        let (Ok(prefill_turn), Ok(decode_turn)) = (
            usize::try_from(saved.prefill_turn),
            usize::try_from(saved.decode_turn),
        ) else {
            return;
        };
        self.prefill = saved.prefill;
        self.decode = saved.decode;
        self.at = saved.at_nanos.map(Instant::from_nanos);
        self.active_prefill = active_prefill;
        self.phase_turn = saved.phase_turn;
        self.prefill_turn = prefill_turn;
        self.decode_turn = decode_turn;
    }
}

impl Schedule for DemandSplit {
    fn pick<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        groups: Candidates<'s, Group>,
        budget: Budget,
    ) -> Vec<Batch<'s>> {
        let chunk = schedule::chunk();
        self.observe(&requests, &budget, chunk);

        let mut step = Packing::new(groups, &budget);
        let roles = self.update_roles(step.groups().len());

        let (running, waiting) = requests.partition(|request| request.group().is_some());
        let mut policy = DemandPhasePolicy {
            budget: &budget,
            chunk,
            fallback_share: roles.fallback_share(self.idle_prefill_share),
            decode_turn: &mut self.decode_turn,
        };
        phase::schedule_running(
            running,
            &mut step,
            roles,
            chunk,
            &mut self.phase_turn,
            &mut policy,
        );

        // New prompts go to the prefill group with the most room (breaking equal-room ties
        // round-robin) and waiting continuations (already-generated migrations) go directly to the
        // least-loaded decode group with room, first come, first served.
        roles.admit_waiting(
            waiting,
            &mut step,
            chunk,
            ContinuationFit::RequireFree,
            (&mut self.prefill_turn, &mut self.decode_turn),
            |step, prefills, _, pending, turn| {
                roles.worst_fit_from(step, prefills, pending.get(), turn)
            },
        );

        step.finish()
    }

    /// Unheld shared blocks, least recently read first; then the short group's running
    /// requests, the latest arrival first.
    fn preempt<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        blocks: Candidates<'s, Block>,
        shortage: Shortage,
    ) -> Vec<Victim<'s>> {
        schedule::reclaim(requests, blocks, shortage, Block::lru, |request| {
            Reverse(request.arrived_at())
        })
    }
}

/// Registers the schedule with explicit EWMA smoothing time constant (seconds) and idle prefill
/// group share (`[0.0, 1.0]`).
pub fn register(smoothing_seconds: f64, idle_prefill_share: f64) {
    register_with_order(
        smoothing_seconds,
        idle_prefill_share,
        RoleOrder::PrefillFirst,
    );
}

/// Registers the schedule with explicit EWMA smoothing time constant (seconds), idle prefill group
/// share (`[0.0, 1.0]`), and group [`RoleOrder`].
pub fn register_with_order(smoothing_seconds: f64, idle_prefill_share: f64, order: RoleOrder) {
    register::policy::schedule(
        DemandSplit::new(smoothing_seconds, idle_prefill_share).with_order(order),
    );
}

#[cfg(test)]
mod tests {
    use hlse::schedule::BlockId;
    use hlse_testing::{Base, Record, budget};

    use super::*;

    fn waiting(arrived_at: u64, pending: u32) -> Record {
        Record {
            arrived_at,
            pending,
            ..Record::default()
        }
    }

    fn decoding(arrived_at: u64, group: usize) -> Record {
        Record {
            arrived_at,
            pending: 1,
            generated: 1,
            group: Some(group),
            ..Record::default()
        }
    }

    fn split() -> DemandSplit {
        DemandSplit::new(1.0, 0.5)
    }

    #[test]
    fn prompts_go_to_the_prefill_group_and_decodes_to_the_decode_group() {
        let mut base = Base::default();
        base.record(1, decoding(1, 0));
        base.record(2, decoding(2, 1));
        base.record(3, waiting(3, 200));
        let work = base.pick(&mut split(), &[4096, 4096], budget(8192, 256));

        // Request 1 produced its first token on group 0 and moves to group 1.
        assert_eq!(work, [(0, 3, 200), (1, 1, 1), (1, 2, 1)]);
    }

    #[test]
    fn a_new_request_is_routed_to_a_prefill_replica_then_transferred_to_a_decode_replica() {
        let mut base = Base::default();
        let mut schedule = split();
        base.record(1, waiting(1, 64));

        let first = base.pick(&mut schedule, &[4096, 4096], budget(8192, 256));
        assert_eq!(first, [(0, 1, 64)]);

        // Asked again once the request has a token, on the replica that computed its prompt.
        *base.record_mut(1) = decoding(1, 0);
        let second = base.pick(&mut schedule, &[4096, 4096], budget(8192, 256));
        assert_eq!(second, [(1, 1, 1)]);
    }

    #[test]
    fn waiting_continuations_admit_directly_to_decode_groups() {
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 2048;
        // 1 chunk of prefill (2048 tokens = 1.0 step) and 2 active decodes (1.0 decode step) split
        // 4 groups into 2P2D (`0..2` / `2..4`).
        base.record(1, decoding(1, 2));
        base.record(
            2,
            Record {
                arrived_at: 2,
                pending: 2048,
                generated: 8,
                ..Record::default()
            },
        );
        base.record(3, waiting(3, 2048));

        let work = base.pick(&mut split(), &[8192; 4], budget(8192, 256));

        // Waiting continuation 2 lands directly on idle decode group 3 (not prefill 0..2) with
        // 1 budget token; waiting new prompt 3 lands on prefill group 0.
        assert_eq!(work, [(0, 3, 2048), (2, 1, 1), (3, 2, 1)]);
    }

    #[test]
    fn one_group_computes_both_phases() {
        let mut base = Base::default();
        base.record(1, decoding(1, 0));
        base.record(2, waiting(2, 300));
        let work = base.pick(&mut split(), &[4096], budget(8192, 256));

        assert_eq!(work, [(0, 1, 1), (0, 2, 300)]);
    }

    #[test]
    fn the_ratio_follows_the_demand_the_queue_shows() {
        // Four groups and 3 chunks of prefill demand (3.0 steps) against 1 active decode step
        // (1.0 step): 3P 1D (`0..3` prefill, `3` decode).
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 50;
        base.record(1, decoding(1, 3));
        for id in 2..=4 {
            base.record(id, waiting(id, 50));
        }
        let work = base.pick(&mut split(), &[100, 201, 200, 100], budget(8192, 256));
        // Each prompt goes to the prefill group with the most room: 1 (201 -> 151), then 2
        // (200 -> 150), then 1 (151 -> 101); the decode stays on group 3.
        assert_eq!(work, [(1, 2, 50), (1, 4, 50), (2, 3, 50), (3, 1, 1)]);

        // Decodes that outweigh the prompts: one group prefills, three decode.
        let mut base = Base::default();
        for id in 1..=6 {
            base.record(id, decoding(id, 0));
        }
        base.record(7, waiting(7, 2));
        let work = base.pick(&mut split(), &[4096; 4], budget(8192, 256));
        let groups: Vec<usize> = work.iter().map(|(group, ..)| *group).collect();
        assert_eq!(groups, [0, 1, 1, 2, 2, 3, 3]);
    }

    #[test]
    fn one_step_s_burst_does_not_move_the_ratio_but_a_lasting_change_does() {
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 2048;
        let mut schedule = split();
        for id in 1..=6 {
            base.record(id, decoding(id, 3));
        }
        base.pick(&mut schedule, &[8192; 4], budget(8192, 256));
        assert_eq!(schedule.prefill_groups(4), 1);

        // A burst of 4 prefill chunks 10 ms later: the EWMA barely moves.
        base.record(7, waiting(7, 8192));
        base.at(10_000_000);
        base.pick(&mut schedule, &[8192; 4], budget(8192, 256));
        assert_eq!(schedule.prefill_groups(4), 1);

        // The sustained prefill demand stays five seconds later: smooth 1-group-per-step ramp
        // moves 1 -> 2 -> 3 without flipping multiple groups in a single step.
        base.at(5_000_000_000);
        base.pick(&mut schedule, &[8192; 4], budget(8192, 256));
        assert_eq!(schedule.prefill_groups(4), 2);
        base.at(10_000_000_000);
        base.pick(&mut schedule, &[8192; 4], budget(8192, 256));
        assert_eq!(schedule.prefill_groups(4), 3);
    }

    #[test]
    fn a_shortage_gives_up_unheld_blocks_then_the_latest_running_request() {
        let mut base = Base::default();
        base.record(1, decoding(1, 1));
        base.record(2, decoding(2, 1));
        let blocks = vec![
            Block::new(BlockId(1), 0, Instant::from_nanos(8), 16),
            Block::new(BlockId(2), 0, Instant::from_nanos(3), 16),
        ];

        let given = base.preempt(&mut split(), Shortage::new(1, 16), blocks);

        assert_eq!(given, ["block 2", "block 1", "request 2", "request 1"]);
    }

    #[test]
    fn mixed_single_group_alternates_homogeneous_decode_and_chunk_prefill_turns() {
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 512;
        base.record(
            1,
            Record {
                arrived_at: 1,
                emitted_at: 500,
                pending: 4,
                generated: 10,
                group: Some(0),
                ..Record::default()
            },
        );
        base.record(
            2,
            Record {
                arrived_at: 100,
                emitted_at: 100,
                pending: 4096,
                generated: 0,
                group: Some(0),
                ..Record::default()
            },
        );
        let mut schedule = split();
        assert_eq!(
            base.pick(&mut schedule, &[1 << 20], budget(512, 64)),
            [(0, 1, 4)]
        );
        assert_eq!(
            base.pick(&mut schedule, &[1 << 20], budget(512, 64)),
            [(0, 2, 512)]
        );
    }

    #[test]
    fn cross_group_decode_transfer_does_not_block_target_groups_running_prompt() {
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 512;

        // Equal prefill (512) and decode (512) demand splits 4 groups into 2P2D (`0..2` / `2..4`).
        // Decode 1 on prefill group 0 transfers to least-loaded decode group 2 while group 2
        // still holds leftover running prompt 2.
        base.record(
            1,
            Record {
                arrived_at: 1,
                pending: 256,
                generated: 1,
                group: Some(0),
                ..Record::default()
            },
        );
        base.record(
            2,
            Record {
                arrived_at: 2,
                pending: 512,
                generated: 0,
                group: Some(2),
                ..Record::default()
            },
        );
        base.record(
            3,
            Record {
                arrived_at: 3,
                pending: 128,
                generated: 5,
                group: Some(3),
                ..Record::default()
            },
        );
        base.record(
            4,
            Record {
                arrived_at: 4,
                pending: 128,
                generated: 5,
                group: Some(3),
                ..Record::default()
            },
        );

        let work = base.pick(&mut split(), &[1 << 20; 4], budget(8192, 128));
        assert_eq!(work, [(2, 1, 256), (2, 2, 512), (3, 3, 128), (3, 4, 128)]);
    }

    #[test]
    fn demand_split_checkpoint_roundtrip_preserves_ewma_state() {
        use hlse::Checkpointable;

        let mut sched = DemandSplit {
            smoothing_seconds: 1.0,
            idle_prefill_share: 0.5,
            order: RoleOrder::PrefillFirst,
            prefill: 120.5,
            decode: 34.25,
            at: Some(Instant::from_nanos(5_000_000)),
            active_prefill: Some((8, 5)),
            phase_turn: PhaseTurn {
                scaled_deficit: 180_180_000,
                start_prefill: false,
            },
            prefill_turn: 2,
            decode_turn: 5,
        };
        let snap = sched.save();
        sched.prefill = 0.0;
        sched.decode = 0.0;
        sched.at = None;
        sched.active_prefill = None;
        sched.phase_turn = PhaseTurn::decode_first();
        sched.prefill_turn = 0;
        sched.decode_turn = 0;
        sched.restore(snap);
        assert_eq!(sched.prefill, 120.5);
        assert_eq!(sched.decode, 34.25);
        assert_eq!(sched.at, Some(Instant::from_nanos(5_000_000)));
        assert_eq!(sched.active_prefill, Some((8, 5)));
        assert_eq!(sched.phase_turn.scaled_deficit, 180_180_000);
        assert_eq!(sched.prefill_turn, 2);
        assert_eq!(sched.decode_turn, 5);

        // Legacy v1 layout (`[magic][1u8][...]`) is rejected by the shape-derived fingerprint.
        let mut legacy = Vec::new();
        legacy.extend_from_slice(&CHECKPOINT_MAGIC);
        legacy.push(1);
        legacy.extend_from_slice(&99.0_f64.to_bits().to_le_bytes());
        legacy.extend_from_slice(&88.0_f64.to_bits().to_le_bytes());
        legacy.push(0);
        legacy.push(1);
        let mut fresh = DemandSplit::new(1.0, 0.5);
        fresh.restore(legacy);
        assert_eq!(fresh.prefill, 0.0);
        assert_eq!(fresh.decode, 0.0);
    }

    #[test]
    fn mixed_single_group_respects_declared_share_and_never_starves_running_prompt_at_zero_free() {
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 512;
        base.record(
            1,
            Record {
                arrived_at: 1,
                emitted_at: 500,
                pending: 4,
                generated: 10,
                group: Some(0),
                ..Record::default()
            },
        );
        base.record(
            2,
            Record {
                arrived_at: 100,
                emitted_at: 100,
                pending: 4096,
                generated: 0,
                group: Some(0),
                ..Record::default()
            },
        );
        // 25% prefill share -> 3 decode turns per 1 prefill chunk.
        let mut schedule = DemandSplit::new(1.0, 0.25);
        for _ in 0..3 {
            assert_eq!(
                base.pick(&mut schedule, &[1 << 20], budget(512, 64)),
                [(0, 1, 4)]
            );
        }
        // Step 4 prefers prefill: even with 0 free KV positions (high watermark / full overwrite
        // state ring), the already-running prompt places its full chunk so the engine can preempt
        // rather than starving into `Fault::Stalled`, then step 5 resumes decode.
        assert_eq!(
            base.pick(&mut schedule, &[0], budget(512, 64)),
            [(0, 2, 512)]
        );
        assert_eq!(
            base.pick(&mut schedule, &[1 << 20], budget(512, 64)),
            [(0, 1, 4)]
        );
    }

    #[test]
    fn zero_groups_and_zero_smoothing_boundaries_are_well_defined() {
        let mut base = Base::default();
        let mut schedule = DemandSplit::new(0.0, 0.0);
        assert_eq!(schedule.prefill_groups(0), 0);
        assert_eq!(schedule.prefill_groups(1), 1);
        assert_eq!(schedule.prefill_groups(4), 1);
        base.record(1, waiting(1, 32));
        assert!(base.pick(&mut schedule, &[], budget(1024, 16)).is_empty());

        let immediate = DemandSplit::new(0.0, 1.0);
        assert_eq!(immediate.prefill_groups(4), 3);
    }

    #[test]
    fn corrupt_non_finite_or_negative_checkpoint_does_not_poison_ewma() {
        use hlse::Checkpointable;

        let mut sched = DemandSplit::new(1.0, 0.5);
        sched.prefill = 10.0;
        sched.decode = 20.0;

        for (bad_p, bad_d) in [
            (f64::NAN, 1.0),
            (1.0, f64::INFINITY),
            (f64::NEG_INFINITY, 1.0),
            (-1.0, 1.0),
            (1.0, -0.5),
        ] {
            let bad = checkpoint::encode(
                CHECKPOINT_MAGIC,
                &DemandSplitCheckpoint {
                    prefill: bad_p,
                    decode: bad_d,
                    at_nanos: None,
                    active_prefill: None,
                    phase_turn: PhaseTurn::decode_first(),
                    prefill_turn: 0,
                    decode_turn: 0,
                },
            );
            sched.restore(bad);
            assert_eq!(sched.prefill, 10.0);
            assert_eq!(sched.decode, 20.0);
        }
    }

    #[test]
    #[should_panic(expected = "smoothing_seconds")]
    fn rejects_nan_smoothing_seconds() {
        let _ = DemandSplit::new(f64::NAN, 0.5);
    }

    #[test]
    #[should_panic(expected = "smoothing_seconds")]
    fn rejects_infinite_smoothing_seconds() {
        let _ = DemandSplit::new(f64::INFINITY, 0.5);
    }

    #[test]
    #[should_panic(expected = "smoothing_seconds")]
    fn rejects_negative_smoothing_seconds() {
        let _ = DemandSplit::new(-0.1, 0.5);
    }

    #[test]
    #[should_panic(expected = "idle_prefill_share")]
    fn rejects_nan_idle_prefill_share() {
        let _ = DemandSplit::new(1.0, f64::NAN);
    }

    #[test]
    #[should_panic(expected = "idle_prefill_share")]
    fn rejects_out_of_range_idle_prefill_share() {
        let _ = DemandSplit::new(1.0, 1.5);
    }

    #[test]
    #[should_panic(expected = "idle_prefill_share")]
    fn rejects_negative_idle_prefill_share() {
        let _ = DemandSplit::new(1.0, -0.1);
    }

    #[test]
    fn dep4_plus_dep4_demand_split_balances_both_units_and_swaps_roles_cleanly() {
        use hlse::Checkpointable;

        // 1. P0+D1 (`PrefillFirst`): with balanced step-time demand (`prefill == decode` -> 4P/4D),
        //    4 consecutive single-request routes (`Router::route` pattern) spread evenly across
        //    Unit 0 (`0..4`) for prefill AND Unit 1 (`4..8`) for decode.
        let mut p0_d1 = DemandSplit::new(1.0, 0.5).with_order(RoleOrder::PrefillFirst);
        {
            let mut warmup = Base::default();
            warmup.options_mut().chunked_prefill_size = 64;
            warmup.record(100, waiting(100, 64));
            warmup.record(101, decoding(101, 4));
            let _ = warmup.pick(&mut p0_d1, &[4096; 8], budget(8192, 256));
            // Reset turns after warmup so the 4-request check starts from turn 0.
            p0_d1.prefill_turn = 0;
            p0_d1.decode_turn = 0;
        }
        let mut prefills = Vec::new();
        let mut decodes = Vec::new();
        for id in 1..=4u64 {
            let mut base = Base::default();
            base.options_mut().chunked_prefill_size = 64;
            base.record(id, waiting(id, 64));
            let first = base.pick(&mut p0_d1, &[4096; 8], budget(8192, 256));
            assert_eq!(first.len(), 1);
            let p = first[0].0;
            prefills.push(p);

            *base.record_mut(id) = decoding(id, p);
            let second = base.pick(&mut p0_d1, &[4096; 8], budget(8192, 256));
            assert_eq!(second.len(), 1);
            decodes.push(second[0].0);
        }
        assert_eq!(prefills, [0, 1, 2, 3]);
        assert_eq!(decodes, [4, 5, 6, 7]);

        // 2. Program hot-swap to D0+P1 (`DecodeFirst`) via checkpoint restore: static `order`
        //    reverses Unit 0 (`0..4` = Decode) and Unit 1 (`4..8` = Prefill), migrating active
        //    decodes off Unit 1 evenly onto Unit 0 while keeping Unit 0's in-flight prompts.
        let snap = p0_d1.save();
        let mut d0_p1 = DemandSplit::new(0.0, 0.5).with_order(RoleOrder::DecodeFirst);
        d0_p1.restore(snap);

        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 4;
        // 4 active decodes (1 decode step) + 4 new prompts of 1 token each (1 prefill step) -> 4P/4D.
        for i in 0..4u64 {
            base.record(10 + i, decoding(10 + i, (4 + i) as usize));
            base.record(20 + i, waiting(20 + i, 1));
        }
        let work = base.pick(&mut d0_p1, &[4096; 8], budget(8192, 256));
        let mut d_targets: Vec<usize> = work
            .iter()
            .filter(|&&(_, id, _)| (10..14).contains(&id))
            .map(|&(g, _, _)| g)
            .collect();
        let mut p_targets: Vec<usize> = work
            .iter()
            .filter(|&&(_, id, _)| (20..24).contains(&id))
            .map(|&(g, _, _)| g)
            .collect();
        d_targets.sort_unstable();
        p_targets.sort_unstable();
        assert_eq!(
            d_targets,
            [0, 1, 2, 3],
            "D0+P1 must migrate all 4 Unit 1 decodes evenly across Unit 0"
        );
        assert_eq!(
            p_targets,
            [4, 5, 6, 7],
            "D0+P1 must spread all 4 new prompts evenly across Unit 1"
        );
    }

    #[test]
    fn measured_bucket_step_time_prevents_long_prompt_from_starving_active_decodes_and_uses_hysteresis()
     {
        use std::borrow::Cow;

        let profiled = Budget {
            tokens: 4096,
            requests: 64,
            buckets: vec![
                Bucket {
                    function: Cow::Borrowed("decode"),
                    tokens: 16,
                    requests: 16,
                    micros: 15_000,
                    capacity: 0,
                    flags: Bucket::PROGRESS,
                    microbatches: 1,
                },
                Bucket {
                    function: Cow::Borrowed("prefill"),
                    tokens: 4096,
                    requests: 1,
                    micros: 25_000,
                    capacity: 0,
                    flags: 0,
                    microbatches: 1,
                },
            ],
        };

        // 1 × 4096-token prompt (25 ms GPU compute) vs 16 active decodes (15 ms GPU bandwidth):
        // previously raw token ratio gave `4096 / 4112 = 99.6%` -> 7P 1D starving decode!
        // With measured step-time demand: `25 / (25 + 15) = 62.5%` -> 5P 3D on 8 GPUs.
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 4096;
        for id in 1..=16u64 {
            base.record(id, decoding(id, 4 + (id as usize % 4)));
        }
        base.record(100, waiting(100, 4096));
        let mut schedule = DemandSplit::new(0.0, 0.5);
        let _ = base.pick(&mut schedule, &[1 << 20; 8], profiled.clone());
        assert_eq!(
            schedule.prefill_groups(8),
            5,
            "25ms prefill vs 15ms decode must yield 5P 3D, never 7P 1D decode starvation"
        );

        // 64 active decodes (4 × 15ms = 60ms) vs 1 × 4096-token prompt (25ms) -> target ~2.35P.
        // Smooth transition steps down by at most 1 group per observation (`5 -> 4 -> 3 -> 2`).
        for id in 17..=64u64 {
            base.record(id, decoding(id, 4 + (id as usize % 4)));
        }
        let _ = base.pick(&mut schedule, &[1 << 20; 8], profiled.clone());
        assert_eq!(schedule.prefill_groups(8), 4);
        let _ = base.pick(&mut schedule, &[1 << 20; 8], profiled.clone());
        assert_eq!(schedule.prefill_groups(8), 3);

        // Small jitter around the `3 - 0.5 = 2.5` midpoint (`2.4` is within the `±0.75` deadband of
        // `3`, i.e., `> 2.25`): must NOT thrash down to 2!
        base.record_mut(100).pending = 4400; // ~26.85ms vs 60ms -> share = 0.309 -> target = 2.47
        let _ = base.pick(&mut schedule, &[1 << 20; 8], profiled);
        assert_eq!(
            schedule.prefill_groups(8),
            3,
            "quarter-group deadband hysteresis must prevent boundary oscillation"
        );
    }
}
