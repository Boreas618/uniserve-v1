//! The share of prefill and decode in a step: a schedule that bounds the tokens of requests
//! still in prefill to a share of the step's token budget.
//!
//! Every step, the requests that have produced a token (decodes) compute first, each what it
//! has pending. The requests that have produced none (the running ones in prefill, then the
//! waiting ones in arrival order) share at most `share` of `budget.tokens`, and no more than the
//! decodes left, each computing at most `chunked_prefill_size` tokens of its prompt. A smaller
//! share keeps the time of a step, and so the time per output token, near that of a decode-only
//! step while prompts arrive; a larger one serves prompts sooner. A waiting request is admitted
//! to the group with the most free positions while that group holds its whole prompt, first
//! come, first served.
//!
//! In a shortage, the shared blocks no record holds are given up first, the least recently read
//! first; then the short group's requests in prefill, the latest arrival first, and only then
//! its decodes: a decode has produced output a client is reading.
//!
//! It rejects no request: a waiting request waits until a step admits it.

use std::cmp::Reverse;
use std::num::NonZeroU32;

use evoserve::decision::{Candidates, Pick};
use evoserve::register;
use evoserve::request::Request;
use evoserve::schedule::{self, Batch, Block, Budget, Group, Schedule, Shortage, Victim};

/// Decodes first; prefill bounded to `share` of the step's tokens.
pub struct PrefillShare {
    /// The fraction of `budget.tokens` that requests in prefill may take, in (0, 1].
    share: f64,
}

impl PrefillShare {
    /// The schedule that gives prefill at most `share` of a step's tokens, clamped to (0, 1].
    pub fn new(share: f64) -> Self {
        Self {
            share: share.clamp(f64::MIN_POSITIVE, 1.0),
        }
    }

    /// The tokens prefill may take of a step of `tokens`: at least one, so a prompt always
    /// progresses when the decodes leave room.
    fn bound(&self, tokens: u32) -> u32 {
        ((f64::from(tokens) * self.share) as u32).max(1)
    }
}

/// The index among the lent `groups` of the group that holds `request`; `None` for a waiting
/// request or one whose group is not lent.
fn holding(groups: &[Group], request: &Request) -> Option<usize> {
    let group = request.group()?;
    groups.iter().position(|candidate| candidate.id() == group)
}

impl Schedule for PrefillShare {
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

        let (running, waiting) = requests.partition(|request| request.group().is_some());
        let (decodes, prompts) = running.partition(|request| request.generated() > 0);

        for (pick, request) in decodes.split() {
            let Some(index) = holding(&groups, &request) else {
                continue;
            };
            let take = request.pending().min(tokens);
            let Some(take) = NonZeroU32::new(take).filter(|_| requests_left > 0) else {
                continue;
            };

            batches[index].push(pick, take);
            free[index] = free[index].saturating_sub(take.get());
            tokens -= take.get();
            requests_left -= 1;
        }

        // Prefill's part of the step: its share, within what the decodes left.
        let mut prefill = self.bound(budget.tokens).min(tokens);

        for (pick, request) in prompts.split() {
            let Some(index) = holding(&groups, &request) else {
                continue;
            };
            let take = request.pending().min(chunk.get()).min(prefill);
            let Some(take) = NonZeroU32::new(take).filter(|_| requests_left > 0) else {
                continue;
            };

            batches[index].push(pick, take);
            free[index] = free[index].saturating_sub(take.get());
            prefill -= take.get();
            requests_left -= 1;
        }

        for (pick, request) in waiting.split() {
            let Some(pending) = NonZeroU32::new(request.pending()) else {
                continue;
            };
            // Once prefill's part or the step's requests are spent, every later request waits
            // too.
            let Some(room) = NonZeroU32::new(prefill).filter(|_| requests_left > 0) else {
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
            free[index] -= pending.get();
            prefill -= take.get();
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
        requests
            .sort_by_key(|(_, request)| (request.generated() > 0, Reverse(request.arrived_at())));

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

/// Registers the schedule that gives prefill at most `share` of a step's tokens.
pub fn register(share: f64) {
    register::schedule(PrefillShare::new(share));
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
            generated: 2,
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

    #[test]
    fn prefill_takes_no_more_than_its_share_of_the_step() {
        let mut base = Base::default();
        base.record(1, decoding(1));
        base.record(2, waiting(2, 3000));
        base.record(3, waiting(3, 3000));
        let work = base.pick(&mut PrefillShare::new(0.25), &[16384], budget(2048, 256));

        // A quarter of 2048 is 512, all of it to the first prompt.
        assert_eq!(work, [(0, 1, 1), (0, 2, 512)]);
    }

    #[test]
    fn the_share_is_divided_among_prompts_in_arrival_order_within_the_chunk() {
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 300;
        base.record(1, waiting(1, 1000));
        base.record(2, waiting(2, 1000));
        let work = base.pick(&mut PrefillShare::new(0.5), &[16384], budget(1000, 256));

        assert_eq!(work, [(0, 1, 300), (0, 2, 200)]);
    }

    #[test]
    fn prefill_takes_only_what_the_decodes_leave_when_that_is_less_than_its_share() {
        let mut base = Base::default();
        for id in 1..=6 {
            base.record(id, decoding(id));
        }
        base.record(7, waiting(7, 100));
        let work = base.pick(&mut PrefillShare::new(0.5), &[16384], budget(8, 256));

        // Six decodes leave two tokens; the share would allow four.
        assert_eq!(work.last(), Some(&(0, 7, 2)));
        assert_eq!(work.len(), 7);
    }

    #[test]
    fn a_running_prompt_continues_within_the_share() {
        let mut base = Base::default();
        base.record(
            1,
            Record {
                arrived_at: 1,
                pending: 900,
                group: Some(0),
                ..Record::default()
            },
        );
        base.record(2, decoding(2));
        let work = base.pick(&mut PrefillShare::new(0.1), &[16384], budget(1000, 256));

        assert_eq!(work, [(0, 2, 1), (0, 1, 100)]);
    }

    #[test]
    fn a_shortage_gives_up_prompts_before_decodes() {
        let mut base = Base::default();
        base.record(1, decoding(1));
        base.record(
            2,
            Record {
                arrived_at: 2,
                pending: 500,
                group: Some(0),
                ..Record::default()
            },
        );
        base.record(3, decoding(3));
        let blocks = vec![Block::new(BlockId(1), 0, Instant::from_nanos(4), 16)];

        let given = base.preempt(&mut PrefillShare::new(0.25), Shortage::new(0, 16), blocks);

        assert_eq!(given, ["block 1", "request 2", "request 3", "request 1"]);
    }
}
