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
//! `Arrival` that replaces it (`Schedule::save`, `Schedule::restore`), so a replaced schedule's
//! turns go on where they were.

use std::cmp::Reverse;
use std::num::NonZeroU32;

use evoserve::decision::{Candidates, Pick};
use evoserve::register;
use evoserve::request::Request;
use evoserve::schedule::{self, Batch, Block, Budget, Group, Schedule, Shortage, Victim};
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
/// that holds it among the step's groups, its pending tokens and whether it decodes (it has
/// generated a token) rather than computes its prompt.
struct Running<'s> {
    pick: Pick<'s, Request>,
    index: usize,
    pending: u32,
    decodes: bool,
}

/// What a step has left: tokens and requests.
struct Left {
    tokens: u32,
    requests: u32,
}

impl Left {
    /// Takes up to `wanted` tokens and one request; `None` when the step has neither left.
    fn take(&mut self, wanted: u32) -> Option<NonZeroU32> {
        if self.requests == 0 {
            return None;
        }
        let tokens = NonZeroU32::new(wanted.min(self.tokens))?;
        self.tokens -= tokens.get();
        self.requests -= 1;
        Some(tokens)
    }
}

impl Schedule for Arrival {
    fn pick<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        groups: Candidates<'s, Group>,
        budget: Budget,
    ) -> Vec<Batch<'s>> {
        let chunk =
            NonZeroU32::new(schedule::options().chunked_prefill_size).unwrap_or(NonZeroU32::MIN);
        let (picks, groups): (Vec<Pick<'s, Group>>, Vec<Group>) =
            groups.split().into_iter().unzip();
        let mut batches: Vec<Batch<'s>> = picks.into_iter().map(Batch::new).collect();
        let mut left = Left {
            tokens: budget.tokens,
            requests: budget.requests,
        };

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
                let index = groups.iter().position(|group| group.id() == held)?;
                let decodes = request.generated() > 0;
                Some(Running {
                    pick,
                    index,
                    pending,
                    decodes,
                })
            })
            .collect();
        let decodes_waiting = running.iter().any(|running| running.decodes);
        let prompts_waiting = running.iter().any(|running| !running.decodes);
        // A step that has both computes one of them, the two in turn.
        let (decodes, most) = match (decodes_waiting, prompts_waiting) {
            (true, true) => {
                self.prompts_first = !self.prompts_first;
                let most = if self.prompts_first {
                    chunk.get()
                } else {
                    u32::MAX
                };
                (!self.prompts_first, most)
            }
            (false, _) => (false, chunk.get()),
            (true, false) => (true, u32::MAX),
        };
        running.retain(|running| running.decodes == decodes);
        for running in running {
            if let Some(tokens) = left.take(running.pending.min(most)) {
                batches[running.index].push(running.pick, tokens);
            }
        }

        // Then the admissions, each with its first chunk; the base admits until the first it
        // cannot place.
        let mut free: Vec<u32> = groups.iter().map(Group::free).collect();
        let mut load: Vec<usize> = groups.iter().map(Group::load).collect();
        for (pick, request) in waiting.split() {
            let Some(pending) = NonZeroU32::new(request.pending()) else {
                continue;
            };
            let Some(index) = self.least_loaded(&free, &load, pending.get()) else {
                break;
            };
            free[index] = free[index].saturating_sub(pending.get());
            load[index] += 1;
            self.turn = index + 1;
            batches[index].push(pick, pending.min(chunk));
        }

        batches
    }

    fn preempt<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        blocks: Candidates<'s, Block>,
        shortage: Shortage,
    ) -> Vec<Victim<'s>> {
        let mut blocks: Vec<(Pick<'s, Block>, Block)> = blocks
            .split()
            .into_iter()
            .filter(|(_, block)| block.holders() == 0)
            .collect();
        blocks.sort_by_key(|(_, block)| block.used_at());

        // Lower priorities are served first, so the highest number and latest arrival give up first.
        let mut requests: Vec<(Pick<'s, Request>, Request)> = requests
            .split()
            .into_iter()
            .filter(|(_, request)| request.group() == Some(shortage.group()))
            .collect();
        requests.sort_by_key(|(_, request)| Reverse((request.priority(), request.arrived_at())));

        blocks
            .into_iter()
            .map(|(block, _)| Victim::Block(block))
            .chain(
                requests
                    .into_iter()
                    .map(|(request, _)| Victim::Request(request)),
            )
            .collect()
    }

    fn reject<'s>(&mut self, _requests: Candidates<'s, Request>) -> Vec<Pick<'s, Request>> {
        Vec::new()
    }

    fn save(&mut self) -> Vec<u8> {
        evoserve::abi::encode(&(STATE, &*self)).unwrap_or_default()
    }

    fn restore(&mut self, state: Vec<u8>) {
        // Another schedule's state, or another encoding of it, is not read: this one starts with
        // its own turns.
        if let Ok((STATE, saved)) = evoserve::abi::decode::<(u32, Arrival)>(&state) {
            *self = saved;
        }
    }
}

/// The encoding of the soft state [`Arrival`] saves.
const STATE: u32 = 0x4172_7231;

impl Arrival {
    /// The group an admission of `pending` tokens goes to: the fewest requests of `load` among
    /// the groups whose `free` positions hold it, or among all groups when none does; equally
    /// loaded ones from [`Arrival::turn`] on, wrapping around. `None` without a group.
    fn least_loaded(&self, free: &[u32], load: &[usize], pending: u32) -> Option<usize> {
        let count = free.len();
        let fits = |group: &usize| free[*group] >= pending;
        let candidates: Vec<usize> = match (0..count).any(|group| fits(&group)) {
            true => (0..count).filter(fits).collect(),
            false => (0..count).collect(),
        };
        let turn = self.turn % count.max(1);

        candidates
            .into_iter()
            .min_by_key(|&group| (load[group], (group + count - turn) % count))
    }
}

/// Registers the schedule at `"schedule"`.
pub fn register() {
    register::schedule(Arrival::default());
}

#[cfg(test)]
mod tests {
    use evoserve::schedule::BlockId;
    use evoserve::time::Instant;
    use evoserve_testing::{Base, Record, budget};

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
}
