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

use std::num::NonZeroU32;

use hlse::decision::Candidates;
use hlse::register;
use hlse::request::Request;
use hlse::schedule::{Batch, Block, Budget, Group, Packing, Schedule, Shortage, Victim};

use crate::class::{AdmissionDecision, SchedClass, pick_class, preempt_class};
use crate::placement;
use crate::roles;

/// Each waiting request to the group with the largest hit.
#[derive(Clone, Copy, Debug, Default)]
pub struct CacheAware;

impl hlse::Checkpointable for CacheAware {}

impl SchedClass for CacheAware {
    type WaitingKey = ();
    type VictimKey = ();

    fn rank_waiting(&self, _request: &Request) {}

    fn place_group(
        &self,
        request: &Request,
        pending: NonZeroU32,
        step: &Packing<'_>,
    ) -> AdmissionDecision {
        // Candidate groups whose free positions hold the request's uncached prompt positions.
        let candidates: Vec<usize> = step
            .groups()
            .iter()
            .enumerate()
            .filter_map(|(index, group)| {
                let needed = pending.get().saturating_sub(group.hit(request));
                (needed <= step.free(index)).then_some(index)
            })
            .collect();
        let count = step.groups().len();
        let tie_start = (request.id().0 as usize).saturating_sub(1);
        match placement::pick_group(step, request, &candidates, |index| {
            roles::tie_order(count, tie_start, index)
        }) {
            Some((group, hit)) => AdmissionDecision::Admit {
                group,
                reserved: pending.get().saturating_sub(hit),
            },
            None => AdmissionDecision::NoRoom,
        }
    }

    fn victim_key(&self, _request: &Request) {}
}

impl Schedule for CacheAware {
    fn pick<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        groups: Candidates<'s, Group>,
        budget: Budget,
    ) -> Vec<Batch<'s>> {
        pick_class(self, requests, groups, budget)
    }

    fn preempt<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        blocks: Candidates<'s, Block>,
        shortage: Shortage,
    ) -> Vec<Victim<'s>> {
        preempt_class(self, requests, blocks, shortage)
    }
}

/// Registers the schedule.
pub fn register() {
    register::policy::schedule(CacheAware);
}

#[cfg(test)]
mod tests {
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
    fn equal_hits_go_to_the_least_loaded_groups_and_imbalance_overrides_hits() {
        let mut base = Base::default();
        base.record(1, running(1, 0));
        base.record(2, waiting(2, 100));
        base.record(3, waiting(3, 100));
        let work = base.pick(&mut CacheAware, &[5000, 5000, 4000], budget(8192, 256));

        // Group 0 already runs request 1; groups 1 and 2 have load 0, so requests 2 and 3 spread
        // onto groups 1 and 2 in index order rather than piling onto group 0.
        assert_eq!(work, [(0, 1, 1), (1, 2, 100), (2, 3, 100)]);

        // When load spread exceeds `balance_abs_threshold` and `balance_rel_threshold`, the
        // least-loaded group wins despite a cache hit on the busy group.
        let mut imbalanced = Base::default();
        imbalanced.options_mut().balance_abs_threshold = 2;
        imbalanced.options_mut().balance_rel_threshold = 1.5;
        for id in 1..=4 {
            imbalanced.record(id, running(id, 0));
        }
        imbalanced.record(5, running(5, 1));
        imbalanced.record(6, waiting(6, 512));
        imbalanced.hit(0, 6, 512);
        let work = imbalanced.pick(&mut CacheAware, &[8192, 8192], budget(8192, 256));
        assert!(
            work.contains(&(1, 6, 512)),
            "imbalanced load must override prefix hit: {work:?}"
        );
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

    #[test]
    fn cold_equal_load_requests_rotate_across_groups_without_zero_index_bias() {
        let mut chosen = Vec::new();
        for id in 1..=4u64 {
            let mut base = Base::default();
            base.record(id, waiting(id, 64));
            let work = base.pick(&mut CacheAware, &[4096; 4], budget(8192, 256));
            assert_eq!(work.len(), 1);
            chosen.push(work[0].0);
        }
        assert_eq!(chosen, [0, 1, 2, 3]);
    }
}
