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

use std::num::NonZeroU32;

use hlse::decision::Candidates;
use hlse::register;
use hlse::request::Request;
use hlse::schedule::{Batch, Block, Budget, Group, Schedule, Shortage, Victim};

use crate::class::{SchedClass, pick_class, preempt_class};
use crate::roles::Role;

/// Decodes first; prefill bounded to `share` of the step's tokens.
#[derive(Clone, Copy, Debug)]
pub struct PrefillShare {
    /// The fraction of `budget.tokens` that requests in prefill may take, in (0, 1].
    share: f64,
    /// Remaining prefill tokens available in the current step.
    remaining: u32,
}

impl PrefillShare {
    /// The schedule that gives prefill at most `share` of a step's tokens, where `share` is
    /// finite and in `(0.0, 1.0]`.
    ///
    /// # Panics
    ///
    /// Panics if `share` is non-finite or outside `(0.0, 1.0]`.
    pub fn new(share: f64) -> Self {
        assert!(
            share.is_finite() && share > 0.0 && share <= 1.0,
            "PrefillShare share must be finite and in (0.0, 1.0], got {share}"
        );
        Self {
            share,
            remaining: 0,
        }
    }

    /// The tokens prefill may take of a step of `tokens`: at least one, so a prompt always
    /// progresses when the decodes leave room.
    fn bound(&self, tokens: u32) -> u32 {
        ((f64::from(tokens) * self.share) as u32).max(1)
    }
}

impl hlse::Checkpointable for PrefillShare {}

impl SchedClass for PrefillShare {
    type WaitingKey = ();
    type VictimKey = bool;

    fn begin_step(&mut self, budget: &Budget) {
        self.remaining = self.bound(budget.tokens);
    }

    fn decodes_first(&self) -> bool {
        true
    }

    fn rank_waiting(&self, _request: &Request) {}

    fn cap_running(&self, request: &Request, _budget: &Budget, allowed: u32) -> u32 {
        match Role::of(request) {
            Role::Decode => allowed,
            Role::Prefill => allowed.min(self.remaining),
        }
    }

    fn cap_waiting(&self, _request: &Request, _budget: &Budget, allowed: u32) -> u32 {
        allowed.min(self.remaining)
    }

    fn on_scheduled(&mut self, request: &Request, tokens: NonZeroU32) {
        if Role::of(request) == Role::Prefill {
            self.remaining = self.remaining.saturating_sub(tokens.get());
        }
    }

    fn victim_key(&self, request: &Request) -> bool {
        Role::of(request) == Role::Decode
    }
}

impl Schedule for PrefillShare {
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

/// Registers the schedule that gives prefill at most `share` of a step's tokens.
pub fn register(share: f64) {
    register::policy::schedule(PrefillShare::new(share));
}

#[cfg(test)]
mod tests {
    use hlse::schedule::BlockId;
    use hlse::time::Instant;
    use hlse_testing::{Base, Record, budget};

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

    #[test]
    fn rejects_non_finite_or_out_of_range_share() {
        for invalid in [0.0, -0.25, 1.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let result = std::panic::catch_unwind(|| PrefillShare::new(invalid));
            assert!(result.is_err(), "share={invalid} must be rejected");
        }
    }
}
