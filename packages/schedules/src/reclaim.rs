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

use hlse::decision::Candidates;
use hlse::register;
use hlse::request::Request;
use hlse::schedule::{Batch, Block, Budget, Group, Schedule, Shortage, Victim};

use crate::class::{SchedClass, pick_class, preempt_class};

/// Shared blocks first, least recently used; then the lowest-priority, latest requests.
#[derive(Clone, Copy, Debug, Default)]
pub struct Reclaim;

impl hlse::Checkpointable for Reclaim {}

impl SchedClass for Reclaim {
    type WaitingKey = i32;
    type VictimKey = Reverse<i32>;

    fn rank_waiting(&self, request: &Request) -> i32 {
        request.priority()
    }

    fn evict_held_blocks(&self) -> bool {
        true
    }

    fn victim_key(&self, request: &Request) -> Reverse<i32> {
        Reverse(request.priority())
    }
}

impl Schedule for Reclaim {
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
    register::policy::schedule(Reclaim);
}

#[cfg(test)]
mod tests {
    use hlse::schedule::BlockId;
    use hlse::time::Instant;
    use hlse_testing::{Base, Record, budget};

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
        let mut base = Base::default();
        let blocks = vec![
            block(1, 2, 10),
            block(2, 0, 40),
            block(3, 1, 5),
            block(4, 0, 20),
        ];

        let given = base.preempt(&mut Reclaim, Shortage::new(0, 64), blocks);

        assert_eq!(given, ["block 4", "block 2", "block 3", "block 1"]);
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

        let given = base.preempt(&mut Reclaim, Shortage::new(0, 64), vec![block(9, 1, 3)]);

        assert_eq!(
            given,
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

        let work = base.pick(&mut Reclaim, &[4096], budget(8192, 256));

        assert_eq!(work, [(0, 3, 10), (0, 2, 10), (0, 4, 10), (0, 1, 10)]);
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
        let work = base.pick(&mut Reclaim, &[4096], budget(8192, 256));

        assert_eq!(work, [(0, 1, 1), (0, 2, 128), (0, 3, 20)]);
    }
}
