//! Fairness and priority: a schedule that serves requests by the priority their clients stated,
//! and among equals the one served least so far.
//!
//! Every step, running and waiting requests alike are taken in one order: `priority()` (lower
//! first, as vLLM's `priority` field), then `generated()` (fewer first: among requests of one
//! priority the one that has received the least service goes first, so they progress together),
//! then `arrived_at()`. Each computes what it has pending up to `chunked_prefill_size`, until the
//! step's budget of tokens or of requests is spent; when it binds, the requests later in the
//! order wait for a later step. A waiting request is admitted to the group with the most free
//! positions while that group holds its whole prompt; the first that fits nowhere ends
//! admission for the step, so no lower-priority request takes the room it waits for, while the
//! running requests after it in the order still compute.
//!
//! In a shortage, the shared blocks no record holds are given up first, the least recently read
//! first; then the short group's running requests in the reverse of the order: the lowest
//! priority, the most served, the latest first.
//!
//! It rejects no request: a waiting request waits until a step admits it.

use std::cmp::Reverse;
use std::num::NonZeroU32;

use hlse::decision::{Candidates, Pick};
use hlse::register;
use hlse::request::Request;
use hlse::schedule::{self, Batch, Block, Budget, Group, Packing, Schedule, Shortage, Victim};
use hlse::time::Instant;

use crate::class::SchedClass;

/// Priority, then least service, then arrival.
#[derive(Clone, Copy, Debug, Default)]
pub struct Priority;

/// A request's place in the order: earlier is served first.
fn order(request: &Request) -> (i32, u32, Instant) {
    (
        request.priority(),
        request.generated(),
        request.arrived_at(),
    )
}

impl hlse::Checkpointable for Priority {}

impl SchedClass for Priority {
    type WaitingKey = (i32, u32);
    type VictimKey = Reverse<(i32, u32)>;

    fn rank_waiting(&self, request: &Request) -> (i32, u32) {
        (request.priority(), request.generated())
    }

    fn victim_key(&self, request: &Request) -> Reverse<(i32, u32)> {
        Reverse((request.priority(), request.generated()))
    }
}

impl Schedule for Priority {
    fn pick<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        groups: Candidates<'s, Group>,
        budget: Budget,
    ) -> Vec<Batch<'s>> {
        let options = schedule::options();
        let chunk = schedule::chunk();
        let mut step = Packing::new(groups, &budget);

        let running = requests.iter().filter(|request| request.group().is_some());
        let running_count = u32::try_from(running.count()).unwrap_or(u32::MAX);
        // Never spend step request budget admitting waiting requests when the deployment is
        // already at `max_running_requests`; otherwise a waiting request of equal or higher
        // priority could consume the sole budget slot while the scheduler cannot admit it,
        // starving the running request.
        let mut admission_slots = if options.max_running_requests > 0 {
            options.max_running_requests.saturating_sub(running_count)
        } else {
            u32::MAX
        };
        let mut admitting = true;

        // Running and waiting requests with tokens pending, in the one order.
        let mut ordered: Vec<(Pick<'s, Request>, Request, NonZeroU32)> = requests
            .split()
            .into_iter()
            .filter_map(|(pick, request)| {
                let pending = NonZeroU32::new(request.pending())?;
                Some((pick, request, pending))
            })
            .collect();
        ordered.sort_by_cached_key(|(_, request, _)| order(request));

        for (pick, request, pending) in ordered {
            if step.room().is_none() {
                break;
            }
            let wanted = pending.min(chunk).get();

            match request.group() {
                Some(_) => {
                    step.run(pick, &request, wanted);
                }
                None if !admitting || admission_slots == 0 => continue,
                None => {
                    // The first waiting request no group holds ends admission for the step.
                    let tie_start = (request.id().0 as usize).saturating_sub(1);
                    let Some(index) =
                        step.worst_fit_from(0..step.groups().len(), pending.get(), tie_start)
                    else {
                        admitting = false;
                        continue;
                    };

                    step.admit(index, pick, wanted, pending.get());
                    admission_slots -= 1;
                }
            }
        }

        step.finish()
    }

    /// Unheld shared blocks, least recently read first; then the short group's running
    /// requests in the reverse of the one order.
    fn preempt<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        blocks: Candidates<'s, Block>,
        shortage: Shortage,
    ) -> Vec<Victim<'s>> {
        schedule::reclaim(requests, blocks, shortage, Block::lru, |request| {
            Reverse(order(request))
        })
    }
}

/// Registers the schedule.
pub fn register() {
    register::policy::schedule(Priority);
}

#[cfg(test)]
mod tests {
    use hlse::schedule::BlockId;
    use hlse_testing::{Base, Record, budget};

    use super::*;

    fn waiting(arrived_at: u64, priority: i32, pending: u32) -> Record {
        Record {
            arrived_at,
            priority,
            pending,
            ..Record::default()
        }
    }

    fn decoding(arrived_at: u64, priority: i32, generated: u32) -> Record {
        Record {
            arrived_at,
            priority,
            pending: 1,
            generated,
            group: Some(0),
            ..Record::default()
        }
    }

    #[test]
    fn a_later_request_of_higher_priority_is_served_first() {
        let mut base = Base::default();
        base.record(1, decoding(1, 0, 10));
        base.record(2, decoding(2, 0, 4));
        base.record(3, waiting(3, -5, 30));
        let work = base.pick(&mut Priority, &[4096], budget(8192, 2));

        // Two requests a step: the urgent prompt, then the decode that has generated less.
        assert_eq!(work, [(0, 3, 30), (0, 2, 1)]);
    }

    #[test]
    fn requests_of_one_priority_take_turns_by_the_tokens_they_generated() {
        let mut base = Base::default();
        base.record(1, decoding(1, 0, 7));
        base.record(2, decoding(2, 0, 3));
        base.record(3, decoding(3, 0, 5));
        let work = base.pick(&mut Priority, &[4096], budget(8192, 1));

        assert_eq!(work, [(0, 2, 1)]);
    }

    #[test]
    fn the_token_budget_goes_to_the_highest_priority_prompt_first() {
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 512;
        base.record(1, waiting(1, 3, 400));
        base.record(2, waiting(2, 1, 400));
        base.record(3, waiting(3, 2, 400));
        let work = base.pick(&mut Priority, &[8192], budget(600, 256));

        assert_eq!(work, [(0, 2, 400), (0, 3, 200)]);
    }

    #[test]
    fn a_prompt_that_does_not_fit_keeps_lower_priority_prompts_out_but_not_running_requests() {
        let mut base = Base::default();
        base.record(1, waiting(1, 0, 500));
        base.record(2, waiting(2, 1, 50));
        base.record(3, decoding(3, 2, 9));
        let work = base.pick(&mut Priority, &[300], budget(8192, 256));

        assert_eq!(work, [(0, 3, 1)]);
    }

    #[test]
    fn a_shortage_gives_up_unheld_blocks_then_the_reverse_of_the_order() {
        let mut base = Base::default();
        base.record(1, decoding(1, 0, 3));
        base.record(2, decoding(2, 4, 1));
        base.record(3, decoding(3, 0, 8));
        let blocks = vec![
            Block::new(BlockId(1), 1, Instant::from_nanos(1), 16),
            Block::new(BlockId(2), 0, Instant::from_nanos(2), 16),
        ];

        let given = base.preempt(&mut Priority, Shortage::new(0, 16), blocks);

        assert_eq!(given, ["block 2", "request 2", "request 3", "request 1"]);
    }

    #[test]
    fn waiting_requests_do_not_starve_running_when_at_max_running_requests() {
        let mut base = Base::default();
        base.options_mut().max_running_requests = 1;
        base.record(1, decoding(1, 0, 70));
        base.record(2, waiting(2, 3, 12));
        base.record(3, waiting(3, 1, 12));
        base.record(4, waiting(4, 2, 12));
        base.record(5, waiting(5, 0, 12));
        let work = base.pick(&mut Priority, &[4096], budget(8192, 1));

        assert_eq!(work, [(0, 1, 1)]);
    }
}
