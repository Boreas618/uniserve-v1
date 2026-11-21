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

use std::cmp::Reverse;

use uniserve::register;
use uniserve::request::{Request, RequestId};
use uniserve::schedule::{Batch, Block, Budget, Group, Queue, Schedule, Shortage, Victim};

/// First come first served.
#[derive(Debug, Default)]
pub struct Arrival {
    /// Whether the last step that had both decodes and prompts under way computed the prompts.
    prompts_first: bool,
    /// The group the next tie among equally loaded groups starts from.
    turn: usize,
}

/// What a step has left: tokens and requests.
struct Left {
    tokens: u32,
    requests: u32,
}

impl Left {
    /// Takes up to `wanted` tokens and one request; `None` when the step has neither left.
    fn take(&mut self, wanted: u32) -> Option<u32> {
        if self.tokens == 0 || self.requests == 0 || wanted == 0 {
            return None;
        }
        let tokens = wanted.min(self.tokens);
        self.tokens -= tokens;
        self.requests -= 1;
        Some(tokens)
    }
}

impl Schedule for Arrival {
    fn pick(&mut self, queue: &Queue, budget: &Budget) -> Vec<Batch> {
        let chunk = queue.options().chunked_prefill_size.max(1);
        let mut batches: Vec<Batch> = queue.groups().iter().map(Batch::new).collect();
        let mut left = Left {
            tokens: budget.tokens,
            requests: budget.requests,
        };

        // Decodes first, then the prompts already under way.
        let running: Vec<(&Request, usize)> = queue
            .running()
            .filter_map(|request| Some((request, request.group()?)))
            .filter(|(_, group)| *group < batches.len())
            .collect();
        let (decodes, prompts): (Vec<_>, Vec<_>) = running
            .iter()
            .filter(|(request, _)| request.pending() > 0)
            .partition(|(request, _)| request.generated() > 0);
        // A step that has both computes one of them, the two in turn.
        let pass = match (decodes.is_empty(), prompts.is_empty()) {
            (false, false) => {
                self.prompts_first = !self.prompts_first;
                match self.prompts_first {
                    true => (&prompts, chunk),
                    false => (&decodes, u32::MAX),
                }
            }
            (true, _) => (&prompts, chunk),
            (false, true) => (&decodes, u32::MAX),
        };
        let (pass, most) = pass;
        for (request, group) in pass {
            if let Some(tokens) = left.take(request.pending().min(most)) {
                batches[*group].push(request, tokens);
            }
        }

        // Then the admissions, each with its first chunk; the base admits until the first it
        // cannot place.
        let mut free: Vec<u32> = queue.groups().iter().map(Group::free).collect();
        let mut load: Vec<usize> = queue.groups().iter().map(Group::load).collect();
        for request in queue.waiting().filter(|request| request.pending() > 0) {
            let Some(group) = self.least_loaded(&free, &load, request.pending()) else {
                break;
            };
            free[group] = free[group].saturating_sub(request.pending());
            load[group] += 1;
            self.turn = group + 1;
            batches[group].push(request, request.pending().min(chunk));
        }

        batches
    }

    fn preempt(&mut self, queue: &Queue, shortage: &Shortage) -> Vec<Victim> {
        let mut blocks: Vec<&Block> = shortage
            .blocks()
            .iter()
            .filter(|block| block.holders() == 0)
            .collect();
        blocks.sort_by_key(|block| block.used_at());

        // Lower priorities are served first, so the highest number and latest arrival give up first.
        let mut requests: Vec<&Request> = queue
            .groups()
            .get(shortage.group())
            .map(|group| group.running().collect())
            .unwrap_or_default();
        requests.sort_by_key(|request| Reverse((request.priority(), request.arrived_at())));

        blocks
            .into_iter()
            .map(Victim::from)
            .chain(requests.into_iter().map(Victim::from))
            .collect()
    }

    fn reject(&mut self, _queue: &Queue) -> Vec<RequestId> {
        Vec::new()
    }
}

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
    use uniserve::schedule::BlockId;
    use uniserve::time::Instant;
    use uniserve_testing::{Base, Record, budget, victims, work};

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
        let queue = base.queue(&[4096]);
        let mut schedule = Arrival::default();

        let first = base.run(|| schedule.pick(&queue, &budget(8192, 16)));
        let second = base.run(|| schedule.pick(&queue, &budget(8192, 16)));

        assert_eq!(work(&first), [(0, 1, 256), (0, 3, 100)]);
        assert_eq!(work(&second), [(0, 2, 1), (0, 3, 100)]);
    }

    #[test]
    fn the_budget_bounds_the_running_requests_and_every_waiting_one_is_named() {
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 512;
        base.record(1, running(1, 400, 0));
        base.record(2, running(2, 400, 0));
        base.record(3, waiting(3, 400));
        let queue = base.queue(&[8192]);

        let batches = base.run(|| Arrival::default().pick(&queue, &budget(500, 16)));

        assert_eq!(work(&batches), [(0, 1, 400), (0, 2, 100), (0, 3, 400)]);
    }

    #[test]
    fn each_admission_goes_to_the_least_loaded_group_that_holds_it_in_turn() {
        let mut base = Base::default();
        base.record(1, waiting(1, 300));
        base.record(2, waiting(2, 500));
        base.record(3, waiting(3, 10));
        base.record(4, waiting(4, 10));
        let queue = base.queue(&[200, 400, 400]);

        let batches = base.run(|| Arrival::default().pick(&queue, &budget(8192, 16)));

        // Request 1 fits groups 1 and 2 only and takes the first; request 2 fits none, so every
        // group is a candidate and the least loaded in turn from group 2 takes it; requests 3
        // and 4 then go to group 0, which holds no request, and to group 1, next in turn.
        assert_eq!(
            work(&batches),
            [(0, 3, 10), (1, 1, 300), (1, 4, 10), (2, 2, 500)]
        );
    }

    #[test]
    fn requests_one_at_a_time_rotate_over_equally_loaded_groups() {
        let mut base = Base::default();
        base.record(1, waiting(1, 10));
        let queue = base.queue(&[100, 100]);
        let mut schedule = Arrival::default();

        let groups: Vec<usize> = (0..4)
            .map(|_| {
                let batches = base.run(|| schedule.pick(&queue, &budget(8192, 16)));
                work(&batches)[0].0
            })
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
        let queue = base.queue(&[0]);

        let rejected = base.run(|| Arrival::default().reject(&queue));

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
        let queue = base.queue(&[0]);
        let shortage = Shortage::new(
            0,
            32,
            vec![
                Block::new(BlockId(7), 0, Instant::from_nanos(9), 16),
                Block::new(BlockId(8), 0, Instant::from_nanos(4), 16),
            ],
        );

        let named = base.run(|| Arrival::default().preempt(&queue, &shortage));

        assert_eq!(
            victims(&named),
            ["block 8", "block 7", "request 2", "request 3", "request 1"]
        );
    }
}
