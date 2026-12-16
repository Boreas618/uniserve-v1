//! The built-in schedule: what a deployment that registers no schedule of its own is served by.
//!
//! Every step it fills the budget in two passes, each in arrival order:
//!
//! 1. Running requests: those that have generated tokens each their pending tokens (one for a
//!    decode, one and its drafts for a verification), and those still computing their prompt
//!    each its next chunk, at most `chunked_prefill_size` tokens and what the step's budget has
//!    left. A step that has both computes one of the two, in turn from step to step: a step's
//!    batches are one phase each, and a group's queue of batches in flight may have room for only
//!    one of them, so neither keeps the other waiting.
//! 2. Waiting requests, each with its first chunk to the group that computes the fewest requests
//!    (breaking ties in favour of a group whose free positions hold its uncached pending tokens,
//!    then round-robin from the group after the one the last admission went to), the admissions of
//!    the step counted. Keeping every group eligible prevents a stale `free` report during a
//!    concurrent burst from piling requests onto one rank. The base admits them in this order until
//!    the first whose memory it cannot place, so a later request never takes the room an earlier
//!    one waits for. An admission computes nothing in the step that starts it, so the budget
//!    bounds the running requests alone.
//!
//! The leader calls the same schedule over the deployment's replicas as groups for each new
//! request, so the built-in rule routes a request to the replica with the fewest requests in
//! flight, equally loaded replicas in turn.
//!
//! The running pass stops at the step's token or request budget; what it leaves out computes in a
//! later step. In a shortage the shared blocks no record holds go first, the least recently read first,
//! then the short group's running requests, the lowest priority and the latest arrival first.
//!
//! It rejects no request: a waiting request waits until a step admits it, however long that takes;
//! only the base's limits (`max_queued_requests`, `request_timeout`) refuse or end one.
//!
//! Its soft state, which phase computes next and which group takes the next tie, is handed to the
//! `Fcfs` that replaces it (`Checkpointable::save`, `Checkpointable::restore`), so a replaced schedule's
//! turns go on where they were.

use std::cmp::Reverse;
use std::num::NonZeroU32;

use hlse::decision::Candidates;
use hlse::register;
use hlse::request::Request;
use hlse::schedule::{self, Batch, Block, Budget, Group, Packing, Schedule, Shortage, Victim};

use crate::checkpoint::{self, checkpoint_state};
use crate::phase::{self, Cadence, PhasePolicy, PhaseTurn};
use crate::placement;
use crate::roles::RoleSplit;

/// First come first served.
#[derive(Debug)]
pub struct Fcfs {
    /// Smooth deficit turn tracker for mixed decode/prompt groups, opening with prefill.
    phase_turn: PhaseTurn,
    /// The group the next tie among equally loaded groups starts from.
    turn: usize,
}

impl Default for Fcfs {
    fn default() -> Self {
        Self {
            phase_turn: PhaseTurn::prefill_first(),
            turn: 0,
        }
    }
}

struct ArrivalPhasePolicy<'a> {
    budget: &'a Budget,
    chunk: NonZeroU32,
}

impl PhasePolicy for ArrivalPhasePolicy<'_> {
    fn cadence(&self, active_decodes: u32) -> Cadence {
        Cadence::from_time_share(self.budget, self.chunk.get(), active_decodes, 0.5)
    }
}

impl Schedule for Fcfs {
    fn pick<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        groups: Candidates<'s, Group>,
        budget: Budget,
    ) -> Vec<Batch<'s>> {
        let chunk = schedule::chunk();
        let mut step = Packing::new(groups, &budget);
        let count = step.groups().len();

        let (running, waiting) = requests.partition(|request| request.group().is_some());
        let mut policy = ArrivalPhasePolicy {
            budget: &budget,
            chunk,
        };
        phase::schedule_running(
            running,
            &mut step,
            RoleSplit::shared(count),
            chunk,
            &mut self.phase_turn,
            &mut policy,
        );

        // Then the admissions, each with its first chunk and out of the step's budget: an
        // admission computes nothing in the step that starts it. The base admits until the
        // first it cannot place.
        for (pick, request) in waiting.split() {
            let Some(pending) = NonZeroU32::new(request.pending()) else {
                continue;
            };
            let Some((index, hit)) = self.select_group(&step, &request, pending.get()) else {
                break;
            };
            self.turn = index + 1;
            step.reserve(
                index,
                pick,
                pending.min(chunk),
                pending.get().saturating_sub(hit),
            );
        }

        step.finish()
    }

    /// Unheld shared blocks, least recently read first; then the short group's running
    /// requests: lower priorities are served first, so the highest number and the latest
    /// arrival give up first.
    fn preempt<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        blocks: Candidates<'s, Block>,
        shortage: Shortage,
    ) -> Vec<Victim<'s>> {
        schedule::reclaim(requests, blocks, shortage, Block::lru, |request| {
            Reverse((request.priority(), request.arrived_at()))
        })
    }
}

/// Magic tag for [`Fcfs`] checkpoint snapshots; wire version is derived automatically from
/// [`ArrivalCheckpoint`]'s structural [`checkpoint::Schema::FINGERPRINT`].
const CHECKPOINT_MAGIC: [u8; 4] = *b"ARRV";

checkpoint_state! {
    struct ArrivalCheckpoint {
        phase_turn: PhaseTurn,
        turn: u64,
    }
}

impl hlse::Checkpointable for Fcfs {
    fn save(&mut self) -> Vec<u8> {
        let payload = ArrivalCheckpoint {
            phase_turn: self.phase_turn,
            turn: self.turn as u64,
        };
        checkpoint::encode(CHECKPOINT_MAGIC, &payload)
    }

    fn restore(&mut self, state: Vec<u8>) {
        // Another schedule's state, or another schema of it, is not read: this one starts with
        // its own turns.
        if let Some(saved) = checkpoint::decode::<ArrivalCheckpoint>(CHECKPOINT_MAGIC, &state)
            && let Ok(turn) = usize::try_from(saved.turn)
        {
            self.phase_turn = saved.phase_turn;
            self.turn = turn;
        }
    }
}

impl Fcfs {
    /// Selects a group for an admission of `pending` tokens using the shared cache-aware
    /// placement rule ([`placement::pick_group`]): keeps every group in contention so live request
    /// load always dominates stale per-rank free-position reports, preferring a group whose free
    /// positions hold the request's uncached tokens (`pending - hit <= free`) as a tie-breaker
    /// among equally loaded groups before round-robin [`Fcfs::turn`]. Returns `None` without a
    /// group.
    fn select_group(
        &self,
        step: &Packing<'_>,
        request: &Request,
        pending: u32,
    ) -> Option<(usize, u32)> {
        let count = step.groups().len();
        if count == 0 {
            return None;
        }
        let groups = step.groups();
        let candidates: Vec<usize> = (0..count).collect();
        let turn = self.turn % count;
        placement::pick_group(step, request, &candidates, |group| {
            let fits = pending.saturating_sub(groups[group].hit(request)) <= step.free(group);
            (!fits, (group + count - turn) % count)
        })
    }
}

/// Registers the schedule at `"schedule"`.
pub fn register() {
    register::policy::schedule(Fcfs::default());
}

#[cfg(test)]
mod tests {
    use hlse::Checkpointable;
    use hlse::schedule::BlockId;
    use hlse::time::Instant;
    use hlse_testing::{Base, Record, budget};

    use super::*;

    fn waiting(arrived_at: u64, pending: u32) -> Record {
        Record {
            arrived_at,
            pending,
            ..Record::default()
        }
    }

    fn running(arrived_at: u64, pending: u32, generated: u32) -> Record {
        Record {
            arrived_at,
            pending,
            generated,
            group: Some(0),
            ..Record::default()
        }
    }

    #[test]
    fn prompts_and_decodes_take_turns_and_admissions_follow() {
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 256;
        base.record(1, running(1, 1000, 0));
        base.record(2, running(2, 1, 5));
        base.record(3, waiting(3, 100));
        let mut schedule = Fcfs::default();

        let first = base.pick(&mut schedule, &[4096], budget(8192, 16));
        let second = base.pick(&mut schedule, &[4096], budget(8192, 16));

        assert_eq!(first, [(0, 1, 256), (0, 3, 100)]);
        assert_eq!(second, [(0, 2, 1), (0, 3, 100)]);
    }

    #[test]
    fn prompts_beside_decodes_honor_configured_chunk_and_interleave_one_chunk_per_turn() {
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 4096;
        base.record(1, running(1, 4096, 0));
        base.record(2, running(2, 4096, 0));
        base.record(3, running(3, 1, 5));
        let mut schedule = Fcfs::default();

        // Active decode present: prompt turn honors the full configured `chunked_prefill_size`
        // (4096, never silently clamped to 256) while bounding total tokens per prompt turn to one
        // configured chunk before yielding to decodes.
        let first = base.pick(&mut schedule, &[16384], budget(8192, 16));
        let second = base.pick(&mut schedule, &[16384], budget(8192, 16));
        assert_eq!(first, [(0, 1, 4096)]);
        assert_eq!(second, [(0, 3, 1)]);

        // Without active decodes, pure prefill packs multiple prompts up to the full step budget.
        let mut pure_prefill = Base::default();
        pure_prefill.options_mut().chunked_prefill_size = 4096;
        pure_prefill.record(1, running(1, 4096, 0));
        pure_prefill.record(2, running(2, 4096, 0));
        let work = pure_prefill.pick(&mut Fcfs::default(), &[16384], budget(8192, 16));
        assert_eq!(work, [(0, 1, 4096), (0, 2, 4096)]);
    }

    #[test]
    fn a_replacement_takes_its_turns_up_where_the_schedule_it_replaces_left_them() {
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 256;
        base.record(1, running(1, 1000, 0));
        base.record(2, running(2, 1, 5));
        let mut replaced = Fcfs::default();

        // The replaced schedule computed the prompt last.
        let first = base.pick(&mut replaced, &[4096], budget(8192, 16));
        let mut replacing = Fcfs::default();
        replacing.restore(replaced.save());
        let next = base.pick(&mut replacing, &[4096], budget(8192, 16));

        assert_eq!(first, [(0, 1, 256)]);
        assert_eq!(next, [(0, 2, 1)]);

        // A state of no encoding it reads leaves its own turns: the prompt first again.
        let mut fresh = Fcfs::default();
        fresh.restore(vec![1, 2, 3]);
        assert_eq!(
            base.pick(&mut fresh, &[4096], budget(8192, 16)),
            [(0, 1, 256)]
        );
    }

    #[test]
    fn the_budget_bounds_the_running_requests_and_every_waiting_one_is_named() {
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 512;
        base.record(1, running(1, 400, 0));
        base.record(2, running(2, 400, 0));
        base.record(3, waiting(3, 400));

        let work = base.pick(&mut Fcfs::default(), &[8192], budget(500, 16));

        assert_eq!(work, [(0, 1, 400), (0, 2, 100), (0, 3, 400)]);
    }

    #[test]
    fn each_admission_goes_to_the_least_loaded_group_that_holds_it_in_turn() {
        let mut base = Base::default();
        base.record(1, waiting(1, 300));
        base.record(2, waiting(2, 500));
        base.record(3, waiting(3, 10));
        base.record(4, waiting(4, 10));

        let work = base.pick(&mut Fcfs::default(), &[200, 400, 400], budget(8192, 16));

        // Request 1 fits groups 1 and 2 only and takes the first; request 2 fits none, so every
        // group is a candidate and the least loaded in turn from group 2 takes it; requests 3
        // and 4 then go to group 0, which holds no request, and to group 1, next in turn.
        assert_eq!(work, [(0, 3, 10), (1, 1, 300), (1, 4, 10), (2, 2, 500)]);
    }

    #[test]
    fn requests_one_at_a_time_rotate_over_equally_loaded_groups() {
        let mut base = Base::default();
        base.record(1, waiting(1, 10));
        let mut schedule = Fcfs::default();

        let groups: Vec<usize> = (0..4)
            .map(|_| base.pick(&mut schedule, &[100, 100], budget(8192, 16))[0].0)
            .collect();

        assert_eq!(groups, [0, 1, 0, 1]);
    }

    #[test]
    fn no_request_is_rejected_however_long_it_waited() {
        let mut base = Base::default();
        base.record(1, running(1, 1, 3));
        base.record(2, waiting(2, 100));
        base.record(
            3,
            Record {
                admitting: true,
                ..waiting(3, 100)
            },
        );
        // An hour after the waiting requests arrived.
        base.at(3_600_000_000_000);

        let rejected = base.reject(&mut Fcfs::default());

        assert!(rejected.is_empty(), "{rejected:?}");
    }

    #[test]
    fn a_shortage_takes_free_blocks_oldest_first_then_lowest_priority_latest_requests() {
        let mut base = Base::default();
        base.record(
            1,
            Record {
                priority: 0,
                ..running(1, 1, 3)
            },
        );
        base.record(
            2,
            Record {
                priority: 2,
                ..running(2, 1, 3)
            },
        );
        base.record(
            3,
            Record {
                priority: 0,
                ..running(3, 1, 3)
            },
        );
        let blocks = vec![
            Block::new(BlockId(7), 0, Instant::from_nanos(9), 16),
            Block::new(BlockId(8), 0, Instant::from_nanos(4), 16),
        ];

        let named = base.preempt(&mut Fcfs::default(), Shortage::new(0, 32), blocks);

        assert_eq!(
            named,
            ["block 8", "block 7", "request 2", "request 3", "request 1"]
        );
    }

    #[test]
    fn running_decodes_rotate_fairly_when_concurrency_exceeds_batch_budget() {
        let mut base = Base::default();
        // 64 earlier-arriving streams that just emitted at t=100, plus 4 newer streams that
        // finished prefill earlier (emitted_at=50) and have been waiting longer for their next
        // decode token. Under a 64-request step budget, the 4 longest-waiting streams must run
        // immediately rather than starving behind the 64 earlier arrivals.
        for id in 1..=64 {
            base.record(
                id,
                Record {
                    arrived_at: id,
                    emitted_at: 100,
                    ..running(id, 1, 20)
                },
            );
        }
        for id in 65..=68 {
            base.record(
                id,
                Record {
                    arrived_at: id,
                    emitted_at: 50,
                    ..running(id, 1, 1)
                },
            );
        }

        let work = base.pick(&mut Fcfs::default(), &[1 << 20], budget(8192, 64));
        assert_eq!(work.len(), 64);
        let picked_ids: Vec<u64> = work.iter().map(|&(_, id, _)| id).collect();
        for newer in 65..=68 {
            assert!(
                picked_ids.contains(&newer),
                "newly prefilled decode {newer} must not starve when running=68 > budget=64"
            );
        }
    }

    #[test]
    fn measured_buckets_derive_time_fair_cadence_and_unplaceable_prompt_never_wastes_step() {
        use hlse::schedule::Bucket;
        use std::borrow::Cow;

        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 512;
        base.record(1, running(1, 2048, 0));
        base.record(2, running(2, 1, 5));

        let profiled = Budget {
            tokens: 512,
            requests: 16,
            buckets: vec![
                Bucket {
                    function: Cow::Borrowed("decode"),
                    tokens: 8,
                    requests: 8,
                    micros: 10_000,
                    capacity: 0,
                    flags: Bucket::PROGRESS,
                    microbatches: 1,
                },
                Bucket {
                    function: Cow::Borrowed("prefill"),
                    tokens: 512,
                    requests: 1,
                    micros: 30_000,
                    capacity: 0,
                    flags: 0,
                    microbatches: 1,
                },
            ],
        };

        // Prefill takes 3x decode (30ms vs 10ms) -> after the initial prefill turn, equal GPU
        // time schedules 3 decode steps before the next prefill chunk. Even when `free == [0]`
        // (high watermark / full overwrite state ring), an already-running prompt MUST still place
        // its full chunk so the engine can preempt rather than starving into `Fault::Stalled`.
        let mut schedule = Fcfs::default();
        assert_eq!(
            base.pick(&mut schedule, &[0], profiled.clone()),
            [(0, 1, 512)]
        );
        for _ in 0..3 {
            assert_eq!(
                base.pick(&mut schedule, &[1 << 20], profiled.clone()),
                [(0, 2, 1)]
            );
        }
        assert_eq!(base.pick(&mut schedule, &[0], profiled), [(0, 1, 512)]);
    }

    #[test]
    fn stale_free_report_never_skews_homogeneous_dp_burst() {
        let mut schedule = Fcfs::default();
        let mut loads = [0usize; 4];
        // Only rank 1 holds a stale free-position snapshot >= 2048; ranks 0/2/3 report
        // `< 2048` across the whole arrival burst (e.g. within one 250 ms report_period).
        let stale_free = [1024_u32, 8192, 0, 512];

        for req_idx in 0..192_u64 {
            let mut base = Base::default();
            base.options_mut().chunked_prefill_size = 8192;
            let mut next_id = 1_u64;
            for (group, &count) in loads.iter().enumerate() {
                for _ in 0..count {
                    base.record(
                        next_id,
                        Record {
                            arrived_at: next_id,
                            pending: 1,
                            generated: 4,
                            group: Some(group),
                            ..Record::default()
                        },
                    );
                    next_id += 1;
                }
            }
            let waiting_id = 10_000 + req_idx;
            base.record(waiting_id, waiting(waiting_id, 2048));

            let work = base.pick(&mut schedule, &stale_free, budget(8192, 256));
            let chosen = work
                .iter()
                .find_map(|&(group, id, _)| (id == waiting_id).then_some(group))
                .expect("waiting request must be placed");
            if req_idx == 0 {
                // Among equally loaded groups, the fitting rank still wins the tie.
                assert_eq!(chosen, 1);
            }
            loads[chosen] += 1;

            let min_load = *loads.iter().min().unwrap();
            let max_load = *loads.iter().max().unwrap();
            assert!(
                max_load - min_load <= 1,
                "burst step {req_idx} skewed loads to {loads:?}"
            );
            if req_idx + 1 == 128 {
                assert_eq!(loads, [32, 32, 32, 32]);
            }
        }
        assert_eq!(loads, [48, 48, 48, 48]);
    }

    #[test]
    fn global_imbalance_overrides_prefix_hit_even_when_least_loaded_group_has_low_stale_free() {
        let mut base = Base::default();
        base.options_mut().balance_abs_threshold = 2;
        base.options_mut().balance_rel_threshold = 1.5;
        for id in 1..=5_u64 {
            base.record(
                id,
                Record {
                    arrived_at: id,
                    pending: 1,
                    generated: 4,
                    group: Some(0),
                    ..Record::default()
                },
            );
        }
        base.record(
            6,
            Record {
                arrived_at: 6,
                pending: 1,
                generated: 4,
                group: Some(1),
                ..Record::default()
            },
        );
        base.record(7, waiting(7, 2048));
        base.hit(0, 7, 1024);

        let work = base.pick(&mut Fcfs::default(), &[8192, 0], budget(8192, 64));
        assert!(
            work.iter().any(|&(group, id, _)| group == 1 && id == 7),
            "imbalanced load must route to least-loaded group 1 despite stale free=0: {work:?}"
        );
    }
}
