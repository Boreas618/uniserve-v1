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

use hlse::decision::Candidates;
use hlse::register;
use hlse::request::Request;
use hlse::schedule::{Batch, Block, Budget, Group, Schedule, Shortage, Victim};

use crate::class::{DECODE_INTERLEAVE_PREFILL_TOKENS, SchedClass, pick_class, preempt_class};

/// Decodes first, prefill in chunks of `chunked_prefill_size` in what they leave.
#[derive(Clone, Copy, Debug, Default)]
pub struct ChunkedPrefill;

impl hlse::Checkpointable for ChunkedPrefill {}

impl SchedClass for ChunkedPrefill {
    type WaitingKey = ();
    type VictimKey = ();

    fn decodes_first(&self) -> bool {
        true
    }

    fn decode_interleave_prefill_tokens(&self) -> Option<u32> {
        Some(DECODE_INTERLEAVE_PREFILL_TOKENS)
    }

    fn rank_waiting(&self, _request: &Request) {}

    fn victim_key(&self, _request: &Request) {}
}

impl Schedule for ChunkedPrefill {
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
    register::policy::schedule(ChunkedPrefill);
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
    fn large_chunk_slices_beside_decodes_and_stays_full_without_decodes() {
        let mut with_decodes = chunked(8192);
        with_decodes.record(1, decoding(1));
        with_decodes.record(2, waiting(2, 4096));
        with_decodes.record(3, waiting(3, 4096));
        let mixed = with_decodes.pick(&mut ChunkedPrefill, &[16384], budget(8192, 16));
        assert_eq!(mixed, [(0, 1, 1), (0, 2, 256)]);

        let mut pure_prefill = chunked(8192);
        pure_prefill.record(1, waiting(1, 4096));
        pure_prefill.record(2, waiting(2, 4096));
        let pure = pure_prefill.pick(&mut ChunkedPrefill, &[16384], budget(8192, 16));
        assert_eq!(pure, [(0, 1, 4096), (0, 2, 4096)]);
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
