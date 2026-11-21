//! Preemption and reclamation, shared blocks included: a schedule whose output for a shortage
//! gives up every shared block before any request's private contexts.
//!
//! In a shortage, the base takes victims in the order `preempt` returns them until the group has
//! room. Shared blocks come first, the ones no record refers to before the ones a request or a
//! client may still read, and among each the least recently read first: a block nobody will read
//! again costs nothing to give up, and one read long ago is the least likely to be read soon
//! (least recently used). Then the short group's running requests give up their private contexts,
//! the lowest priority first (the largest `priority()`), the latest arrival first among equals;
//! each continues later from the shared blocks that remain.
//!
//! Every step, the running requests continue in arrival order, each computing what it has
//! pending up to `chunked_prefill_size`; the waiting requests, those a shortage gave up among
//! them, are admitted highest priority first (the smallest `priority()`), the earliest arrival
//! first among equals, to the group with the most free positions while it holds the whole
//! prompt. Admission is the mirror of the victims' order, so a request given up for its low
//! priority also continues after every request of higher priority that waits with it.
//!
//! It rejects no request: a waiting request waits until a step admits it.

use std::cmp::Reverse;

use uniserve::register;
use uniserve::request::{Request, RequestId};
use uniserve::schedule::{Batch, Block, Budget, Group, Queue, Schedule, Shortage, Victim};

/// Shared blocks first, least recently used; then the lowest-priority, latest requests.
pub struct Reclaim;

impl Schedule for Reclaim {
    fn pick(&mut self, queue: &Queue, budget: &Budget) -> Vec<Batch> {
        let chunk = queue.options().chunked_prefill_size.max(1);
        let mut batches: Vec<Batch> = queue.groups().iter().map(Batch::new).collect();

        let mut tokens = budget.tokens;
        let mut requests = budget.requests;
        let mut free: Vec<u32> = queue.groups().iter().map(Group::free).collect();

        for request in queue.running() {
            let Some(group) = request.group().filter(|&group| group < batches.len()) else {
                continue;
            };
            let take = request.pending().min(chunk).min(tokens);
            if take == 0 || requests == 0 {
                continue;
            }

            batches[group].push(request, take);
            free[group] = free[group].saturating_sub(take);
            tokens -= take;
            requests -= 1;
        }

        let mut waiting: Vec<&Request> = queue
            .waiting()
            .filter(|request| request.pending() > 0)
            .collect();
        waiting.sort_by_key(|request| (request.priority(), request.arrived_at()));

        for request in waiting {
            if tokens == 0 || requests == 0 {
                break;
            }

            let Some(group) = (0..free.len()).max_by_key(|&group| (free[group], Reverse(group)))
            else {
                break;
            };
            if request.pending() > free[group] {
                break;
            }

            let take = request.pending().min(chunk).min(tokens);
            batches[group].push(request, take);
            free[group] -= request.pending();
            tokens -= take;
            requests -= 1;
        }

        batches
    }

    fn preempt(&mut self, queue: &Queue, shortage: &Shortage) -> Vec<Victim> {
        let mut blocks: Vec<&Block> = shortage.blocks().iter().collect();
        blocks.sort_by_key(|block| (block.holders() > 0, block.used_at()));

        let mut requests: Vec<&Request> = queue
            .groups()
            .get(shortage.group())
            .map(|group| group.running().collect())
            .unwrap_or_default();
        requests
            .sort_by_key(|request| (Reverse(request.priority()), Reverse(request.arrived_at())));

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

/// Registers the schedule.
pub fn register() {
    register::schedule(Reclaim);
}

#[cfg(test)]
mod tests {
    use uniserve::schedule::BlockId;
    use uniserve::time::Instant;
    use uniserve_testing::{Base, Record, budget, victims, work};

    use super::*;

    fn running(arrived_at: u64, priority: i32, group: usize) -> Record {
        Record {
            arrived_at,
            priority,
            pending: 1,
            generated: 2,
            group: Some(group),
            ..Record::default()
        }
    }

    fn block(id: u64, holders: u32, used_at: u64) -> Block {
        Block::new(BlockId(id), holders, Instant::from_nanos(used_at), 16)
    }

    #[test]
    fn unheld_blocks_go_first_then_held_ones_each_least_recently_used_first() {
        let base = Base::default();
        let queue = base.queue(&[0]);
        let shortage = Shortage::new(
            0,
            64,
            vec![
                block(1, 2, 10),
                block(2, 0, 40),
                block(3, 1, 5),
                block(4, 0, 20),
            ],
        );

        let given = Reclaim.preempt(&queue, &shortage);

        assert_eq!(
            victims(&given),
            ["block 4", "block 2", "block 3", "block 1"]
        );
    }

    #[test]
    fn requests_give_way_after_the_blocks_lowest_priority_then_latest_first() {
        let mut base = Base::default();
        base.record(1, running(1, 0, 0));
        base.record(2, running(2, 5, 0));
        base.record(3, running(3, 0, 0));
        base.record(4, running(4, -3, 0));
        // A request of another group is never a victim of this group's shortage.
        base.record(5, running(5, 9, 1));
        let queue = base.queue(&[0, 1000]);
        let shortage = Shortage::new(0, 64, vec![block(9, 1, 3)]);

        let given = base.run(|| Reclaim.preempt(&queue, &shortage));

        assert_eq!(
            victims(&given),
            [
                "block 9",
                "request 2",
                "request 3",
                "request 1",
                "request 4"
            ]
        );
    }

    #[test]
    fn waiting_requests_are_admitted_highest_priority_first_then_earliest_first() {
        let mut base = Base::default();
        let waiting = |arrived_at, priority| Record {
            arrived_at,
            priority,
            pending: 10,
            ..Record::default()
        };
        base.record(1, waiting(1, 9));
        base.record(2, waiting(2, 0));
        base.record(3, waiting(3, -1));
        base.record(4, waiting(4, 0));
        let queue = base.queue(&[4096]);

        let batches = base.run(|| Reclaim.pick(&queue, &budget(8192, 256)));

        assert_eq!(
            work(&batches),
            [(0, 3, 10), (0, 2, 10), (0, 4, 10), (0, 1, 10)]
        );
    }

    #[test]
    fn running_requests_continue_and_waiting_ones_are_admitted_in_arrival_order() {
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 128;
        base.record(1, running(1, 0, 0));
        base.record(
            2,
            Record {
                arrived_at: 2,
                pending: 300,
                ..Record::default()
            },
        );
        base.record(
            3,
            Record {
                arrived_at: 3,
                pending: 20,
                ..Record::default()
            },
        );
        let queue = base.queue(&[4096]);

        let batches = base.run(|| Reclaim.pick(&queue, &budget(8192, 256)));

        assert_eq!(work(&batches), [(0, 1, 1), (0, 2, 128), (0, 3, 20)]);
    }
}
