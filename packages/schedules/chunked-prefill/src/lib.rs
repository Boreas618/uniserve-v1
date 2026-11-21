//! Chunked prefill: a schedule that computes a long prompt a chunk a step, in what the decodes
//! leave of the step.
//!
//! Every step, the requests that have produced a token (decodes) compute first, each what it
//! has pending. What the step's token budget leaves after them goes to the requests still in
//! prefill: first the running ones, then the waiting ones in arrival order, each computing at
//! most `chunked_prefill_size` tokens of its pending prompt, so one long prompt never holds the
//! decodes of a step back and its remainder continues in the next step. A waiting request is
//! admitted to the group with the most free positions while that group holds its whole prompt;
//! the first that fits nowhere waits, and every later one with it (first come, first served).
//!
//! In a shortage, the shared blocks no record holds are given up first, the least recently read
//! first; then the short group's running requests, the latest arrival first.
//!
//! It rejects no request: a waiting request waits until a step admits it.

use std::cmp::Reverse;

use uniserve::register;
use uniserve::request::{Request, RequestId};
use uniserve::schedule::{Batch, Block, Budget, Group, Queue, Schedule, Shortage, Victim};

/// Decodes first, prefill in chunks of `chunked_prefill_size` in what they leave.
pub struct ChunkedPrefill;

impl Schedule for ChunkedPrefill {
    fn pick(&mut self, queue: &Queue, budget: &Budget) -> Vec<Batch> {
        let chunk = queue.options().chunked_prefill_size.max(1);
        let mut batches: Vec<Batch> = queue.groups().iter().map(Batch::new).collect();

        // What the step may still compute, and the positions each group still holds.
        let mut tokens = budget.tokens;
        let mut requests = budget.requests;
        let mut free: Vec<u32> = queue.groups().iter().map(Group::free).collect();

        // Decodes, then running prefills: each on the group that holds it. A decode's pending
        // tokens are not chunked.
        let decodes = queue.running().filter(|request| request.generated() > 0);
        let prefills = queue.running().filter(|request| request.generated() == 0);
        for (request, bound) in decodes
            .map(|request| (request, u32::MAX))
            .chain(prefills.map(|request| (request, chunk)))
        {
            let Some(group) = request.group().filter(|&group| group < batches.len()) else {
                continue;
            };
            let take = request.pending().min(bound).min(tokens);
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

            let Some(group) = (0..free.len()).max_by_key(|&group| (free[group], Reverse(group)))
            else {
                break;
            };
            if request.pending() > free[group] {
                break;
            }

            let take = request.pending().min(chunk).min(tokens);
            batches[group].push(request, take);
            // The whole prompt is reserved at admission, so its later chunks fit.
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
    register::schedule(ChunkedPrefill);
}

#[cfg(test)]
mod tests {
    use uniserve::schedule::BlockId;
    use uniserve::time::Instant;
    use uniserve_testing::{Base, Record, budget, victims, work};

    use super::*;

    fn decoding(arrived_at: u64) -> Record {
        Record {
            arrived_at,
            pending: 1,
            generated: 3,
            group: Some(0),
            ..Record::default()
        }
    }

    fn waiting(arrived_at: u64, pending: u32) -> Record {
        Record {
            arrived_at,
            pending,
            ..Record::default()
        }
    }

    fn chunked(chunk: u32) -> Base {
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = chunk;
        base
    }

    #[test]
    fn a_long_prompt_computes_one_chunk_beside_the_decodes() {
        let mut base = chunked(256);
        base.record(1, waiting(1, 1000));
        base.record(2, decoding(2));
        base.record(3, decoding(3));
        let queue = base.queue(&[8192]);

        let batches = base.run(|| ChunkedPrefill.pick(&queue, &budget(2048, 256)));

        assert_eq!(work(&batches), [(0, 2, 1), (0, 3, 1), (0, 1, 256)]);
    }

    #[test]
    fn prefill_takes_only_what_the_decodes_leave_of_the_step() {
        let mut base = chunked(256);
        for id in 1..=3 {
            base.record(id, decoding(id));
        }
        base.record(4, waiting(4, 1000));
        let queue = base.queue(&[8192]);

        let batches = base.run(|| ChunkedPrefill.pick(&queue, &budget(100, 256)));

        assert_eq!(
            work(&batches),
            [(0, 1, 1), (0, 2, 1), (0, 3, 1), (0, 4, 97)]
        );
    }

    #[test]
    fn a_prompt_in_prefill_continues_with_its_next_chunk_before_new_admissions() {
        let mut base = chunked(256);
        base.record(
            1,
            Record {
                arrived_at: 1,
                pending: 744,
                group: Some(0),
                ..Record::default()
            },
        );
        base.record(2, waiting(2, 300));
        let queue = base.queue(&[8192]);

        let batches = base.run(|| ChunkedPrefill.pick(&queue, &budget(400, 256)));

        assert_eq!(work(&batches), [(0, 1, 256), (0, 2, 144)]);
    }

    #[test]
    fn admission_is_first_come_first_served_while_the_group_holds_the_prompt() {
        let mut base = chunked(8192);
        base.record(1, waiting(1, 80));
        base.record(2, waiting(2, 30));
        base.record(3, waiting(3, 10));
        let queue = base.queue(&[100]);

        let batches = base.run(|| ChunkedPrefill.pick(&queue, &budget(8192, 256)));

        // 80 fits; 30 does not, and 10 waits behind it.
        assert_eq!(work(&batches), [(0, 1, 80)]);
    }

    #[test]
    fn a_shortage_gives_up_unheld_blocks_then_the_latest_running_request() {
        let mut base = Base::default();
        base.record(1, decoding(1));
        base.record(2, decoding(2));
        let queue = base.queue(&[0]);
        let shortage = Shortage::new(
            0,
            16,
            vec![
                Block::new(BlockId(4), 2, Instant::from_nanos(1), 16),
                Block::new(BlockId(5), 0, Instant::from_nanos(3), 16),
            ],
        );

        let given = base.run(|| ChunkedPrefill.preempt(&queue, &shortage));

        assert_eq!(victims(&given), ["block 5", "request 2", "request 1"]);
    }
}
