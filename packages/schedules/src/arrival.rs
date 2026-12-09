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
//!    among those whose free positions hold its pending tokens (among all groups when none does),
//!    the admissions of the step counted; equally loaded groups take admissions in turn, from the
//!    group after the one the last admission went to. The base admits them in this order until the
//!    first whose memory it cannot place, so a later request never takes the room an earlier one
//!    waits for. An admission computes nothing in the step that starts it, so the budget bounds
//!    the running requests alone.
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
//! `Arrival` that replaces it (`Checkpointable::save`, `Checkpointable::restore`), so a replaced schedule's
//! turns go on where they were.

use std::cmp::Reverse;
use std::num::NonZeroU32;

use hlse::decision::{Candidates, Pick};
use hlse::register;
use hlse::request::Request;
use hlse::schedule::{self, Batch, Block, Budget, Group, Packing, Schedule, Shortage, Victim};
use hlse::time::Instant;
use serde::{Deserialize, Serialize};

/// First come first served.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Arrival {
    /// Whether the last step that had both decodes and prompts under way computed the prompts.
    prompts_first: bool,
    /// The group the next tie among equally loaded groups starts from.
    turn: usize,
}

/// A running request with tokens pending, as a step reads it: its pick, the position of the group
/// that holds it among the step's groups, its pending tokens, whether it decodes (it has
/// generated a token) rather than computes its prompt, and its fairness ordering key.
struct Running<'s> {
    pick: Pick<'s, Request>,
    index: usize,
    pending: u32,
    decodes: bool,
    emitted_at: Instant,
    arrived_at: Instant,
    id: u64,
}

impl Schedule for Arrival {
    fn pick<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        groups: Candidates<'s, Group>,
        budget: Budget,
    ) -> Vec<Batch<'s>> {
        let chunk = schedule::chunk();
        let mut step = Packing::new(groups, &budget);

        // Decodes first, then the prompts already under way; a running request computes on the
        // batch of the group that holds it. Each request's fields are read from the base once.
        let (running, waiting) = requests.partition(|request| request.group().is_some());
        let mut running: Vec<Running<'s>> = running
            .split()
            .into_iter()
            .filter_map(|(pick, request)| {
                let held = request.group()?;
                let pending = request.pending();
                if pending == 0 {
                    return None;
                }
                let index = step.groups().iter().position(|group| group.id() == held)?;
                let decodes = request.generated() > 0;
                Some(Running {
                    pick,
                    index,
                    pending,
                    decodes,
                    emitted_at: request.emitted_at(),
                    arrived_at: request.arrived_at(),
                    id: request.id().0,
                })
            })
            .collect();
        let decodes_waiting = running.iter().any(|running| running.decodes);
        let prompts_waiting = running.iter().any(|running| !running.decodes);
        // A step that has both computes one of them, the two in turn. When active decodes are
        // waiting, cap each prompt turn's total prefill tokens to the configured
        // `chunked_prefill_size` (rather than a hardcoded small constant that re-reads long KV
        // caches many times per prompt, or an unbounded multi-prompt batch that multiplies decode
        // stall); pure-prefill steps (no active decodes) pack up to the full step budget.
        let (decodes, most, mut step_cap) = match (decodes_waiting, prompts_waiting) {
            (true, true) => {
                self.prompts_first = !self.prompts_first;
                if self.prompts_first {
                    let cap = chunk.get();
                    (false, cap, cap)
                } else {
                    (true, u32::MAX, u32::MAX)
                }
            }
            (false, _) => (false, chunk.get(), u32::MAX),
            (true, false) => (true, u32::MAX, u32::MAX),
        };
        running.retain(|running| running.decodes == decodes);
        if decodes {
            // Serve the decode that has waited longest since its last token first so that when
            // running concurrency exceeds a step's batch budget (`running > max_batch`), newly
            // prefilled requests rotate fairly instead of starving behind earlier arrivals.
            running.sort_by_key(|running| (running.emitted_at, running.arrived_at, running.id));
        }
        for running in running {
            if step_cap == 0 {
                break;
            }
            let wanted = running.pending.min(most).min(step_cap);
            if let Some(placed) = step.place(running.index, running.pick, wanted) {
                step_cap = step_cap.saturating_sub(placed.get());
            }
        }

        // Then the admissions, each with its first chunk and out of the step's budget: an
        // admission computes nothing in the step that starts it. The base admits until the
        // first it cannot place.
        for (pick, request) in waiting.split() {
            let Some(pending) = NonZeroU32::new(request.pending()) else {
                continue;
            };
            let Some(index) = self.least_loaded(&step, pending.get()) else {
                break;
            };
            self.turn = index + 1;
            step.reserve(index, pick, pending.min(chunk), pending.get());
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

impl hlse::Checkpointable for Arrival {
    fn save(&mut self) -> Vec<u8> {
        hlse::abi::encode(&(STATE, &*self)).unwrap_or_default()
    }

    fn restore(&mut self, state: Vec<u8>) {
        // Another schedule's state, or another encoding of it, is not read: this one starts with
        // its own turns.
        if let Ok((STATE, saved)) = hlse::abi::decode::<(u32, Arrival)>(&state) {
            *self = saved;
        }
    }
}

/// The encoding of the soft state [`Arrival`] saves.
const STATE: u32 = 0x4172_7231;

impl Arrival {
    /// The group an admission of `pending` tokens goes to: the fewest requests among the groups
    /// of `step` whose free positions hold it, or among all groups when none does; equally
    /// loaded ones from [`Arrival::turn`] on, wrapping around. `None` without a group.
    fn least_loaded(&self, step: &Packing<'_>, pending: u32) -> Option<usize> {
        let count = step.groups().len();
        let fits = |group: &usize| step.free(*group) >= pending;
        let candidates: Vec<usize> = match (0..count).any(|group| fits(&group)) {
            true => (0..count).filter(fits).collect(),
            false => (0..count).collect(),
        };
        let turn = self.turn % count.max(1);

        candidates
            .into_iter()
            .min_by_key(|&group| (step.load(group), (group + count - turn) % count))
    }
}

/// Registers the schedule at `"schedule"`.
pub fn register() {
    register::policy::schedule(Arrival::default());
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
        let mut schedule = Arrival::default();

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
        let mut schedule = Arrival::default();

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
        let work = pure_prefill.pick(&mut Arrival::default(), &[16384], budget(8192, 16));
        assert_eq!(work, [(0, 1, 4096), (0, 2, 4096)]);
    }

    #[test]
    fn a_replacement_takes_its_turns_up_where_the_schedule_it_replaces_left_them() {
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 256;
        base.record(1, running(1, 1000, 0));
        base.record(2, running(2, 1, 5));
        let mut replaced = Arrival::default();

        // The replaced schedule computed the prompt last.
        let first = base.pick(&mut replaced, &[4096], budget(8192, 16));
        let mut replacing = Arrival::default();
        replacing.restore(replaced.save());
        let next = base.pick(&mut replacing, &[4096], budget(8192, 16));

        assert_eq!(first, [(0, 1, 256)]);
        assert_eq!(next, [(0, 2, 1)]);

        // A state of no encoding it reads leaves its own turns: the prompt first again.
        let mut fresh = Arrival::default();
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

        let work = base.pick(&mut Arrival::default(), &[8192], budget(500, 16));

        assert_eq!(work, [(0, 1, 400), (0, 2, 100), (0, 3, 400)]);
    }

    #[test]
    fn each_admission_goes_to_the_least_loaded_group_that_holds_it_in_turn() {
        let mut base = Base::default();
        base.record(1, waiting(1, 300));
        base.record(2, waiting(2, 500));
        base.record(3, waiting(3, 10));
        base.record(4, waiting(4, 10));

        let work = base.pick(&mut Arrival::default(), &[200, 400, 400], budget(8192, 16));

        // Request 1 fits groups 1 and 2 only and takes the first; request 2 fits none, so every
        // group is a candidate and the least loaded in turn from group 2 takes it; requests 3
        // and 4 then go to group 0, which holds no request, and to group 1, next in turn.
        assert_eq!(work, [(0, 3, 10), (1, 1, 300), (1, 4, 10), (2, 2, 500)]);
    }

    #[test]
    fn requests_one_at_a_time_rotate_over_equally_loaded_groups() {
        let mut base = Base::default();
        base.record(1, waiting(1, 10));
        let mut schedule = Arrival::default();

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

        let rejected = base.reject(&mut Arrival::default());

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

        let named = base.preempt(&mut Arrival::default(), Shortage::new(0, 32), blocks);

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

        let work = base.pick(&mut Arrival::default(), &[1 << 20], budget(8192, 64));
        assert_eq!(work.len(), 64);
        let picked_ids: Vec<u64> = work.iter().map(|&(_, id, _)| id).collect();
        for newer in 65..=68 {
            assert!(
                picked_ids.contains(&newer),
                "newly prefilled decode {newer} must not starve when running=68 > budget=64"
            );
        }
    }
}
