//! Routing: a schedule that sends a waiting request to the group that already holds most of
//! what it reads.
//!
//! The group a request first appears in is where it runs. A waiting request, in arrival order,
//! goes to the group with the largest `group.hit(request)`, the positions of its prompt that the
//! group's shared blocks already hold, so its prefill computes the fewest tokens; among groups
//! that hit equally, the one with the most free positions, then the one computing the fewest
//! requests. Only a group whose free positions hold the rest of the prompt is a candidate; a
//! request that fits nowhere waits, and every later one with it (first come, first served).
//! Running requests continue on their groups first, decodes and prompt chunks alike, each at
//! most `chunked_prefill_size` tokens.
//!
//! Called by the leader over the replicas as groups, the same rule routes a new request to a
//! replica; called by a replica's scheduler over its own groups, it routes within it.
//!
//! In a shortage, the shared blocks no record holds are given up first, the least recently read
//! first; then the short group's running requests, the latest arrival first.
//!
//! It rejects no request: a waiting request waits until a step admits it.

use std::cmp::Reverse;

use evoserve::register;
use evoserve::request::{Request, RequestId};
use evoserve::schedule::{Batch, Block, Budget, Group, Queue, Schedule, Shortage, Victim};

/// Each waiting request to the group with the largest hit.
pub struct CacheAware;

impl Schedule for CacheAware {
    fn pick(&mut self, queue: &Queue, budget: &Budget) -> Vec<Batch> {
        let chunk = queue.options().chunked_prefill_size.max(1);
        let groups = queue.groups();
        let mut batches: Vec<Batch> = groups.iter().map(Batch::new).collect();

        let mut tokens = budget.tokens;
        let mut requests = budget.requests;
        let mut free: Vec<u32> = groups.iter().map(Group::free).collect();
        // The requests each group computes, counting those admitted this step.
        let mut load: Vec<usize> = groups.iter().map(Group::load).collect();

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

        for request in queue.waiting().filter(|request| request.pending() > 0) {
            if tokens == 0 || requests == 0 {
                break;
            }

            // Each group's hit of the request, and the positions it would still add there.
            let candidates = groups.iter().filter_map(|group| {
                let hit = group.hit(request);
                let needed = request.pending().saturating_sub(hit);

                (needed <= free[group.id()]).then_some((group.id(), hit, needed))
            });
            let Some((group, _, needed)) = candidates.max_by_key(|&(group, hit, _)| {
                (hit, free[group], Reverse(load[group]), Reverse(group))
            }) else {
                break;
            };

            let take = request.pending().min(chunk).min(tokens);
            batches[group].push(request, take);
            free[group] -= needed;
            load[group] += 1;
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
        requests.sort_by_key(|request| Reverse(request.arrived_at()));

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
    register::schedule(CacheAware);
}

#[cfg(test)]
mod tests {
    use evoserve::schedule::BlockId;
    use evoserve::time::Instant;
    use evoserve_testing::{Base, Record, budget, victims, work};

    use super::*;

    fn waiting(arrived_at: u64, pending: u32) -> Record {
        Record {
            arrived_at,
            pending,
            ..Record::default()
        }
    }

    fn running(arrived_at: u64, group: usize) -> Record {
        Record {
            arrived_at,
            pending: 1,
            generated: 4,
            group: Some(group),
            ..Record::default()
        }
    }

    #[test]
    fn a_request_goes_to_the_group_that_holds_most_of_its_prompt() {
        let mut base = Base::default();
        base.record(1, waiting(1, 600));
        base.hit(0, 1, 64);
        base.hit(1, 1, 512);
        base.hit(2, 1, 128);
        let queue = base.queue(&[4096, 1024, 8192]);

        let batches = base.run(|| CacheAware.pick(&queue, &budget(8192, 256)));

        assert_eq!(work(&batches), [(1, 1, 600)]);
    }

    #[test]
    fn equal_hits_go_to_the_group_with_the_most_free_positions_then_the_fewest_requests() {
        let mut base = Base::default();
        base.record(1, running(1, 0));
        base.record(2, waiting(2, 100));
        base.record(3, waiting(3, 100));
        let queue = base.queue(&[5000, 5000, 4000]);

        let batches = base.run(|| CacheAware.pick(&queue, &budget(8192, 256)));

        // Group 0 and 1 have equal room before the step; the running decode takes one position
        // of group 0, so request 2 goes to group 1. Request 3 then finds group 0 with 4999 and
        // group 1 with 4900 free.
        assert_eq!(work(&batches), [(0, 1, 1), (0, 3, 100), (1, 2, 100)]);
    }

    #[test]
    fn with_equal_hits_and_room_the_group_computing_fewer_requests_wins() {
        let mut base = Base::default();
        base.record(1, running(1, 0));
        base.record(2, running(2, 0));
        base.record(3, running(3, 1));
        base.record(4, waiting(4, 50));
        // Groups 0 and 1 end the running work with 98 free each.
        let queue = base.queue(&[100, 99]);

        let batches = base.run(|| CacheAware.pick(&queue, &budget(8192, 256)));

        assert!(work(&batches).contains(&(1, 4, 50)));
    }

    #[test]
    fn a_group_too_full_for_the_rest_of_the_prompt_is_passed_over_despite_its_hit() {
        let mut base = Base::default();
        base.record(1, waiting(1, 1000));
        base.hit(0, 1, 200);
        let queue = base.queue(&[500, 2000]);

        let batches = base.run(|| CacheAware.pick(&queue, &budget(8192, 256)));

        // Group 0 would need 800 more positions and has 500.
        assert_eq!(work(&batches), [(1, 1, 1000)]);
    }

    #[test]
    fn a_shortage_gives_up_unheld_blocks_then_the_latest_running_request() {
        let mut base = Base::default();
        base.record(1, running(1, 1));
        base.record(2, running(2, 1));
        base.record(3, running(3, 0));
        let queue = base.queue(&[100, 0]);
        let shortage = Shortage::new(
            1,
            16,
            vec![Block::new(BlockId(3), 0, Instant::from_nanos(2), 16)],
        );

        let given = base.run(|| CacheAware.preempt(&queue, &shortage));

        assert_eq!(victims(&given), ["block 3", "request 2", "request 1"]);
    }
}
