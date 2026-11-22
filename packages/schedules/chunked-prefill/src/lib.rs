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
use std::num::NonZeroU32;

use evoserve::decision::{Candidates, Pick};
use evoserve::register;
use evoserve::request::Request;
use evoserve::schedule::{self, Batch, Block, Budget, Group, Schedule, Shortage, Victim};

/// Decodes first, prefill in chunks of `chunked_prefill_size` in what they leave.
pub struct ChunkedPrefill;

/// The index among the lent `groups` of the group that holds `request`; `None` for a waiting
/// request or one whose group is not lent.
fn holding(groups: &[Group], request: &Request) -> Option<usize> {
    let group = request.group()?;
    groups.iter().position(|candidate| candidate.id() == group)
}

impl Schedule for ChunkedPrefill {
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

        // What the step may still compute (tokens, and requests), and the positions each group
        // still holds.
        let mut tokens = budget.tokens;
        let mut requests_left = budget.requests;
        let mut free: Vec<u32> = groups.iter().map(Group::free).collect();

        // Decodes, then running prefills: each on the group that holds it. A decode's pending
        // tokens are not chunked.
        let (running, waiting) = requests.partition(|request| request.group().is_some());
        let (decodes, prefills) = running.partition(|request| request.generated() > 0);
        let decodes = decodes
            .split()
            .into_iter()
            .map(|(pick, request)| (pick, request, u32::MAX));
        let prefills = prefills
            .split()
            .into_iter()
            .map(|(pick, request)| (pick, request, chunk.get()));
        for (pick, request, bound) in decodes.chain(prefills) {
            let Some(index) = holding(&groups, &request) else {
                continue;
            };
            let take = request.pending().min(bound).min(tokens);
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

            let Some(index) = (0..free.len()).max_by_key(|&index| (free[index], Reverse(index)))
            else {
                break;
            };
            if pending.get() > free[index] {
                break;
            }

            let take = pending.min(chunk).min(room);
            batches[index].push(pick, take);
            // The whole prompt is reserved at admission, so its later chunks fit.
            free[index] -= pending.get();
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
    register::schedule(ChunkedPrefill);
}

#[cfg(test)]
mod tests {
    use evoserve::schedule::BlockId;
    use evoserve::time::Instant;
    use evoserve_testing::{Base, Record, budget};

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
        let work = base.pick(&mut ChunkedPrefill, &[8192], budget(2048, 256));

        assert_eq!(work, [(0, 2, 1), (0, 3, 1), (0, 1, 256)]);
    }

    #[test]
    fn prefill_takes_only_what_the_decodes_leave_of_the_step() {
        let mut base = chunked(256);
        for id in 1..=3 {
            base.record(id, decoding(id));
        }
        base.record(4, waiting(4, 1000));
        let work = base.pick(&mut ChunkedPrefill, &[8192], budget(100, 256));

        assert_eq!(work, [(0, 1, 1), (0, 2, 1), (0, 3, 1), (0, 4, 97)]);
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
        let work = base.pick(&mut ChunkedPrefill, &[8192], budget(400, 256));

        assert_eq!(work, [(0, 1, 256), (0, 2, 144)]);
    }

    #[test]
    fn admission_is_first_come_first_served_while_the_group_holds_the_prompt() {
        let mut base = chunked(8192);
        base.record(1, waiting(1, 80));
        base.record(2, waiting(2, 30));
        base.record(3, waiting(3, 10));
        let work = base.pick(&mut ChunkedPrefill, &[100], budget(8192, 256));

        // 80 fits; 30 does not, and 10 waits behind it.
        assert_eq!(work, [(0, 1, 80)]);
    }

    #[test]
    fn a_shortage_gives_up_unheld_blocks_then_the_latest_running_request() {
        let mut base = Base::default();
        base.record(1, decoding(1));
        base.record(2, decoding(2));
        let blocks = vec![
            Block::new(BlockId(4), 2, Instant::from_nanos(1), 16),
            Block::new(BlockId(5), 0, Instant::from_nanos(3), 16),
        ];

        let given = base.preempt(&mut ChunkedPrefill, Shortage::new(0, 16), blocks);

        assert_eq!(given, ["block 5", "request 2", "request 1"]);
    }
}
