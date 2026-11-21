//! Admission and order: a schedule that admits waiting requests shortest first.
//!
//! Every step, the running requests continue on their groups in arrival order, each computing
//! what it has pending up to the chunk. The waiting requests are then taken by the tokens they
//! have pending, fewest first (shortest remaining processing time), and each is admitted to the
//! group with the most free positions while that group's free positions hold all its pending
//! tokens. The first waiting request that fits nowhere ends admission for the step: every one
//! after it is longer.
//!
//! In a shortage, the shared blocks no record holds are given up first, the least recently read
//! first; then the short group's running requests with the most pending, the latest arrival
//! first among equals: the reverse of the order they were served in.
//!
//! It rejects no request: a waiting request waits until a step admits it.

use std::cmp::Reverse;

use uniserve::register;
use uniserve::request::{Request, RequestId};
use uniserve::schedule::{Batch, Block, Budget, Group, Queue, Schedule, Shortage, Victim};

/// Shortest pending first.
pub struct ShortestFirst;

impl Schedule for ShortestFirst {
    fn pick(&mut self, queue: &Queue, budget: &Budget) -> Vec<Batch> {
        let chunk = queue.options().chunked_prefill_size.max(1);
        let mut batches: Vec<Batch> = queue.groups().iter().map(Batch::new).collect();

        // What the step may still compute, and the positions each group still holds after the
        // work given so far.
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
        waiting.sort_by_key(|request| (request.pending(), request.arrived_at()));

        for request in waiting {
            if tokens == 0 || requests == 0 {
                break;
            }

            // The group with the most room, the lowest index among equals; a request it cannot
            // hold fits nowhere, and neither does any longer one.
            let Some(group) = (0..free.len()).max_by_key(|&group| (free[group], Reverse(group)))
            else {
                break;
            };
            if request.pending() > free[group] {
                break;
            }

            let take = request.pending().min(chunk).min(tokens);
            batches[group].push(request, take);
            // The whole prompt is reserved at admission, so a later step's chunk still fits.
            free[group] -= request.pending();
            tokens -= take;
            requests -= 1;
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

        let mut requests: Vec<&Request> = queue
            .groups()
            .get(shortage.group())
            .map(|group| group.running().collect())
            .unwrap_or_default();
        requests.sort_by_key(|request| (Reverse(request.pending()), Reverse(request.arrived_at())));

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
    register::schedule(ShortestFirst);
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

    #[test]
    fn waiting_requests_are_admitted_shortest_pending_first() {
        let mut base = Base::default();
        base.record(1, waiting(1, 300));
        base.record(2, waiting(2, 20));
        base.record(3, waiting(3, 100));
        let queue = base.queue(&[4096]);

        let batches = base.run(|| ShortestFirst.pick(&queue, &budget(8192, 256)));

        assert_eq!(work(&batches), [(0, 2, 20), (0, 3, 100), (0, 1, 300)]);
    }

    #[test]
    fn running_requests_continue_before_any_admission() {
        let mut base = Base::default();
        base.record(
            1,
            Record {
                arrived_at: 1,
                pending: 1,
                generated: 5,
                group: Some(0),
                ..Record::default()
            },
        );
        base.record(2, waiting(2, 10));
        let queue = base.queue(&[4096]);

        let batches = base.run(|| ShortestFirst.pick(&queue, &budget(8192, 256)));

        assert_eq!(work(&batches), [(0, 1, 1), (0, 2, 10)]);
    }

    #[test]
    fn admission_stops_at_the_first_request_the_free_positions_do_not_hold() {
        let mut base = Base::default();
        base.record(1, waiting(1, 50));
        base.record(2, waiting(2, 60));
        base.record(3, waiting(3, 40));
        let queue = base.queue(&[100]);

        let batches = base.run(|| ShortestFirst.pick(&queue, &budget(8192, 256)));

        // 40 and 50 fill 90 of the 100 positions; 60 waits.
        assert_eq!(work(&batches), [(0, 3, 40), (0, 1, 50)]);
    }

    #[test]
    fn a_request_is_admitted_to_the_group_with_the_most_room() {
        let mut base = Base::default();
        base.record(1, waiting(1, 70));
        base.record(2, waiting(2, 60));
        let queue = base.queue(&[100, 120]);

        let batches = base.run(|| ShortestFirst.pick(&queue, &budget(8192, 256)));

        // 60 goes to group 1 (120 free), leaving 60 there; 70 then goes to group 0 (100 free).
        assert_eq!(work(&batches), [(0, 1, 70), (1, 2, 60)]);
    }

    #[test]
    fn a_long_prompt_computes_a_chunk_within_the_step_s_budget() {
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 512;
        base.record(1, waiting(1, 2000));
        base.record(2, waiting(2, 3000));
        let queue = base.queue(&[8192]);

        let batches = base.run(|| ShortestFirst.pick(&queue, &budget(700, 256)));

        assert_eq!(work(&batches), [(0, 1, 512), (0, 2, 188)]);
    }

    #[test]
    fn the_step_takes_no_more_requests_than_the_budget_allows() {
        let mut base = Base::default();
        for id in 1..=5 {
            base.record(id, waiting(id, 10));
        }
        let queue = base.queue(&[4096]);

        let batches = base.run(|| ShortestFirst.pick(&queue, &budget(8192, 2)));

        assert_eq!(work(&batches), [(0, 1, 10), (0, 2, 10)]);
    }

    #[test]
    fn a_shortage_gives_up_unheld_blocks_then_the_longest_running_request() {
        let mut base = Base::default();
        let running = |arrived_at, pending| Record {
            arrived_at,
            pending,
            generated: 1,
            group: Some(0),
            ..Record::default()
        };
        base.record(1, running(1, 1));
        base.record(2, running(2, 400));
        base.record(3, running(3, 1));
        let queue = base.queue(&[0]);
        let shortage = Shortage::new(
            0,
            64,
            vec![
                Block::new(BlockId(7), 1, Instant::from_nanos(1), 16),
                Block::new(BlockId(8), 0, Instant::from_nanos(9), 16),
                Block::new(BlockId(9), 0, Instant::from_nanos(5), 16),
            ],
        );

        let given = base.run(|| ShortestFirst.preempt(&queue, &shortage));

        // The held block 7 stays; the request with 400 pending goes first, then the latest.
        assert_eq!(
            victims(&given),
            ["block 9", "block 8", "request 2", "request 3", "request 1"]
        );
    }
}
