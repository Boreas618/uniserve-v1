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
use std::num::NonZeroU32;

use evoserve::decision::{Candidates, Pick};
use evoserve::register;
use evoserve::request::Request;
use evoserve::schedule::{self, Batch, Block, Budget, Group, Schedule, Shortage, Victim};

/// Each waiting request to the group with the largest hit.
pub struct CacheAware;

/// The index among the lent `groups` of the group that holds `request`; `None` for a waiting
/// request or one whose group is not lent.
fn holding(groups: &[Group], request: &Request) -> Option<usize> {
    let group = request.group()?;
    groups.iter().position(|candidate| candidate.id() == group)
}

impl Schedule for CacheAware {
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

        // What the step may still compute: tokens, and requests.
        let mut tokens = budget.tokens;
        let mut requests_left = budget.requests;
        let mut free: Vec<u32> = groups.iter().map(Group::free).collect();
        // The requests each group computes, counting those admitted this step.
        let mut load: Vec<usize> = groups.iter().map(Group::load).collect();

        // Running requests continue on the group that holds them, in arrival order.
        let (running, waiting) = requests.partition(|request| request.group().is_some());
        for (pick, request) in running.split() {
            let Some(index) = holding(&groups, &request) else {
                continue;
            };
            let take = request.pending().min(chunk.get()).min(tokens);
            let Some(take) = NonZeroU32::new(take).filter(|_| requests_left > 0) else {
                continue;
            };

            batches[index].push(pick, take);
            free[index] = free[index].saturating_sub(take.get());
            tokens -= take.get();
            requests_left -= 1;
        }

        for (pick, request) in waiting.split() {
            let Some(pending) = NonZeroU32::new(request.pending()) else {
                continue;
            };
            // Once the step's tokens or requests are spent, every later request waits too.
            let Some(room) = NonZeroU32::new(tokens).filter(|_| requests_left > 0) else {
                break;
            };

            // Each group's hit of the request, and the positions it would still add there.
            let candidates = groups.iter().enumerate().filter_map(|(index, group)| {
                let hit = group.hit(&request);
                let needed = pending.get().saturating_sub(hit);

                (needed <= free[index]).then_some((index, hit, needed))
            });
            let Some((index, _, needed)) = candidates.max_by_key(|&(index, hit, _)| {
                (hit, free[index], Reverse(load[index]), Reverse(index))
            }) else {
                break;
            };

            let take = pending.min(chunk).min(room);
            batches[index].push(pick, take);
            free[index] -= needed;
            load[index] += 1;
            tokens -= take.get();
            requests_left -= 1;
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

        let mut requests: Vec<(Pick<'s, Request>, Request)> = requests
            .split()
            .into_iter()
            .filter(|(_, request)| request.group() == Some(shortage.group()))
            .collect();
        requests.sort_by_key(|(_, request)| Reverse(request.arrived_at()));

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
}

/// Registers the schedule.
pub fn register() {
    register::schedule(CacheAware);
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
        let work = base.pick(&mut CacheAware, &[4096, 1024, 8192], budget(8192, 256));

        assert_eq!(work, [(1, 1, 600)]);
    }

    #[test]
    fn equal_hits_go_to_the_group_with_the_most_free_positions_then_the_fewest_requests() {
        let mut base = Base::default();
        base.record(1, running(1, 0));
        base.record(2, waiting(2, 100));
        base.record(3, waiting(3, 100));
        let work = base.pick(&mut CacheAware, &[5000, 5000, 4000], budget(8192, 256));

        // Group 0 and 1 have equal room before the step; the running decode takes one position
        // of group 0, so request 2 goes to group 1. Request 3 then finds group 0 with 4999 and
        // group 1 with 4900 free.
        assert_eq!(work, [(0, 1, 1), (0, 3, 100), (1, 2, 100)]);
    }

    #[test]
    fn with_equal_hits_and_room_the_group_computing_fewer_requests_wins() {
        let mut base = Base::default();
        base.record(1, running(1, 0));
        base.record(2, running(2, 0));
        base.record(3, running(3, 1));
        base.record(4, waiting(4, 50));
        // Groups 0 and 1 end the running work with 98 free each.
        let work = base.pick(&mut CacheAware, &[100, 99], budget(8192, 256));

        assert!(work.contains(&(1, 4, 50)));
    }

    #[test]
    fn a_group_too_full_for_the_rest_of_the_prompt_is_passed_over_despite_its_hit() {
        let mut base = Base::default();
        base.record(1, waiting(1, 1000));
        base.hit(0, 1, 200);
        let work = base.pick(&mut CacheAware, &[500, 2000], budget(8192, 256));

        // Group 0 would need 800 more positions and has 500.
        assert_eq!(work, [(1, 1, 1000)]);
    }

    #[test]
    fn a_shortage_gives_up_unheld_blocks_then_the_latest_running_request() {
        let mut base = Base::default();
        base.record(1, running(1, 1));
        base.record(2, running(2, 1));
        base.record(3, running(3, 0));
        let blocks = vec![Block::new(BlockId(3), 0, Instant::from_nanos(2), 16)];

        let given = base.preempt(&mut CacheAware, Shortage::new(1, 16), blocks);

        assert_eq!(given, ["block 3", "request 2", "request 1"]);
    }
}
