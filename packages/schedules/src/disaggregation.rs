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
use hlse::schedule::{self, Batch, Block, Budget, Group, Packing, Schedule, Shortage, Victim};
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
    /// The smoothed tokens waiting in prefill and in decode. Soft state: a replaced package
    /// starts again from the next queue it reads.
    prefill: f64,
    decode: f64,
    /// When the averages last took a queue in; `None` before the first.
    at: Option<Instant>,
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

    /// Takes the demand the step's `requests` show into the averages, at the step's instant.
    fn observe(&mut self, requests: &Candidates<'_, Request>) {
        let (mut prefill, mut decode) = (0.0, 0.0);
        for request in requests.iter() {
            let pending = f64::from(request.pending());
            match Role::of(request) {
                Role::Prefill => prefill += pending,
                Role::Decode => decode += pending,
            }
        }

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

    /// Divides `groups` into prefill and decode roles in proportion to smoothed demand.
    fn roles(&self, groups: usize) -> RoleSplit {
        let total = self.prefill + self.decode;
        let share = if total > 0.0 {
            self.prefill / total
        } else {
            self.idle_prefill_share
        };
        RoleSplit::from_share(groups, share).with_order(self.order)
    }

    #[cfg(test)]
    fn prefill_groups(&self, groups: usize) -> usize {
        self.roles(groups).prefill_count()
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
        let (Ok(prefill_turn), Ok(decode_turn)) = (
            usize::try_from(saved.prefill_turn),
            usize::try_from(saved.decode_turn),
        ) else {
            return;
        };
        self.prefill = saved.prefill;
        self.decode = saved.decode;
        self.at = saved.at_nanos.map(Instant::from_nanos);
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
        self.observe(&requests);

        let chunk = schedule::chunk();
        let mut step = Packing::new(groups, &budget);
        let roles = self.roles(step.groups().len());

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
        // Equal prefill and decode pending demand splits 4 groups into 2P2D (`0..2` / `2..4`).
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
        base.record(3, waiting(3, 2049));

        let work = base.pick(&mut split(), &[8192; 4], budget(8192, 256));

        // Waiting continuation 2 lands directly on idle decode group 3 (not prefill 0..2) with
        // 1 budget token; waiting new prompt 3 lands on prefill group 0.
        assert_eq!(work, [(0, 3, 2049), (2, 1, 1), (3, 2, 1)]);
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
        // Four groups and prompts that outweigh the decodes three to one: three prefill.
        let mut base = Base::default();
        base.record(1, decoding(1, 3));
        for id in 2..=4 {
            base.record(id, waiting(id, 1));
        }
        let work = base.pick(&mut split(), &[100, 201, 200, 100], budget(8192, 256));
        // Each prompt goes to the prefill group with the most room (breaking equal-room ties
        // round-robin): 1 (201 -> 200), then 2 (tied at 200 after 1 -> 199), then 1 (200 > 199);
        // the decode stays on group 3.
        assert_eq!(work, [(1, 2, 1), (1, 4, 1), (2, 3, 1), (3, 1, 1)]);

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
        let mut schedule = split();
        for id in 1..=6 {
            base.record(id, decoding(id, 3));
        }
        base.pick(&mut schedule, &[4096; 4], budget(8192, 256));
        assert_eq!(schedule.prefill_groups(4), 1);

        // A burst of prompts 10 ms later: the average barely moves.
        base.record(7, waiting(7, 60));
        base.at(10_000_000);
        base.pick(&mut schedule, &[4096; 4], budget(8192, 256));
        assert_eq!(schedule.prefill_groups(4), 1);

        // The prompts still wait five seconds later: three groups prefill.
        base.at(5_000_000_000);
        base.pick(&mut schedule, &[4096; 4], budget(8192, 256));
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
        sched.phase_turn = PhaseTurn::decode_first();
        sched.prefill_turn = 0;
        sched.decode_turn = 0;
        sched.restore(snap);
        assert_eq!(sched.prefill, 120.5);
        assert_eq!(sched.decode, 34.25);
        assert_eq!(sched.at, Some(Instant::from_nanos(5_000_000)));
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

        // 1. P0+D1 (`PrefillFirst`): with balanced EWMA demand (`prefill == decode` -> 4P/4D), 4
        //    consecutive single-request routes (`Router::route` pattern) spread evenly across
        //    Unit 0 (`0..4`) for prefill AND Unit 1 (`4..8`) for decode.
        let mut p0_d1 = DemandSplit::new(1.0, 0.5).with_order(RoleOrder::PrefillFirst);
        {
            let mut warmup = Base::default();
            warmup.record(100, waiting(100, 64));
            warmup.record(101, decoding(101, 4));
            warmup.record_mut(101).pending = 64;
            let _ = warmup.pick(&mut p0_d1, &[4096; 8], budget(8192, 256));
            // Reset turns after warmup so the 4-request check starts from turn 0.
            p0_d1.prefill_turn = 0;
            p0_d1.decode_turn = 0;
        }
        let mut prefills = Vec::new();
        let mut decodes = Vec::new();
        for id in 1..=4u64 {
            let mut base = Base::default();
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
        // 4 active decodes on Unit 1 (`4..8`) + 4 new prompts (balanced 50/50 demand -> 4P/4D).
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
}
