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

use uniserve::register;
use uniserve::request::{Request, RequestId};
use uniserve::schedule::{Batch, Block, Budget, Group, Queue, Schedule, Shortage, Victim};
use uniserve::time::Instant;

/// Priority, then least service, then arrival.
pub struct Priority;

/// A request's place in the order: earlier is served first.
fn order(request: &Request) -> (i32, u32, Instant) {
    (
        request.priority(),
        request.generated(),
        request.arrived_at(),
    )
}

impl Schedule for Priority {
    fn pick(&mut self, queue: &Queue, budget: &Budget) -> Vec<Batch> {
        let options = queue.options();
        let chunk = options.chunked_prefill_size.max(1);
        let mut batches: Vec<Batch> = queue.groups().iter().map(Batch::new).collect();

        let mut tokens = budget.tokens;
        let mut requests = budget.requests;
        let mut free: Vec<u32> = queue.groups().iter().map(Group::free).collect();
        let running_count = u32::try_from(queue.running().count()).unwrap_or(u32::MAX);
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

        let mut ordered: Vec<&Request> = queue
            .running()
            .chain(queue.waiting())
            .filter(|request| request.pending() > 0)
            .collect();
        ordered.sort_by_cached_key(|request| order(request));

        for request in ordered {
            if tokens == 0 || requests == 0 {
                break;
            }
            let take = request.pending().min(chunk).min(tokens);

            match request.group() {
                Some(group) if group < batches.len() => {
                    batches[group].push(request, take);
                    free[group] = free[group].saturating_sub(take);
                }
                Some(_) => continue,
                None if !admitting || admission_slots == 0 => continue,
                None => {
                    let Some(group) =
                        (0..free.len()).max_by_key(|&group| (free[group], Reverse(group)))
                    else {
                        continue;
                    };
                    if request.pending() > free[group] {
                        admitting = false;
                        continue;
                    }

                    batches[group].push(request, take);
                    free[group] -= request.pending();
                    admission_slots -= 1;
                }
            }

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
        requests.sort_by_cached_key(|request| Reverse(order(request)));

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
    register::schedule(Priority);
}

#[cfg(test)]
mod tests {
    use uniserve::schedule::BlockId;
    use uniserve_testing::{Base, Record, budget, victims, work};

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
        let queue = base.queue(&[4096]);

        let batches = base.run(|| Priority.pick(&queue, &budget(8192, 2)));

        // Two requests a step: the urgent prompt, then the decode that has generated less.
        assert_eq!(work(&batches), [(0, 3, 30), (0, 2, 1)]);
    }

    #[test]
    fn requests_of_one_priority_take_turns_by_the_tokens_they_generated() {
        let mut base = Base::default();
        base.record(1, decoding(1, 0, 7));
        base.record(2, decoding(2, 0, 3));
        base.record(3, decoding(3, 0, 5));
        let queue = base.queue(&[4096]);

        let batches = base.run(|| Priority.pick(&queue, &budget(8192, 1)));

        assert_eq!(work(&batches), [(0, 2, 1)]);
    }

    #[test]
    fn the_token_budget_goes_to_the_highest_priority_prompt_first() {
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 512;
        base.record(1, waiting(1, 3, 400));
        base.record(2, waiting(2, 1, 400));
        base.record(3, waiting(3, 2, 400));
        let queue = base.queue(&[8192]);

        let batches = base.run(|| Priority.pick(&queue, &budget(600, 256)));

        assert_eq!(work(&batches), [(0, 2, 400), (0, 3, 200)]);
    }

    #[test]
    fn a_prompt_that_does_not_fit_keeps_lower_priority_prompts_out_but_not_running_requests() {
        let mut base = Base::default();
        base.record(1, waiting(1, 0, 500));
        base.record(2, waiting(2, 1, 50));
        base.record(3, decoding(3, 2, 9));
        let queue = base.queue(&[300]);

        let batches = base.run(|| Priority.pick(&queue, &budget(8192, 256)));

        assert_eq!(work(&batches), [(0, 3, 1)]);
    }

    #[test]
    fn a_shortage_gives_up_unheld_blocks_then_the_reverse_of_the_order() {
        let mut base = Base::default();
        base.record(1, decoding(1, 0, 3));
        base.record(2, decoding(2, 4, 1));
        base.record(3, decoding(3, 0, 8));
        let queue = base.queue(&[0]);
        let shortage = Shortage::new(
            0,
            16,
            vec![
                Block::new(BlockId(1), 1, Instant::from_nanos(1), 16),
                Block::new(BlockId(2), 0, Instant::from_nanos(2), 16),
            ],
        );

        let given = base.run(|| Priority.preempt(&queue, &shortage));

        assert_eq!(
            victims(&given),
            ["block 2", "request 2", "request 3", "request 1"]
        );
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
        let queue = base.queue(&[4096]);

        let batches = base.run(|| Priority.pick(&queue, &budget(8192, 1)));

        assert_eq!(work(&batches), [(0, 1, 1)]);
    }
}
