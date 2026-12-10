//! Prefill and decode disaggregation and its ratio: a schedule whose first groups compute
//! prompts and whose other groups compute decodes, as many of each as the demand asks.
//!
//! Requests that have produced no token (`generated() == 0`) are admitted to the prefill
//! groups; requests that have are computed on the decode groups. A request that produced its
//! first token on a prefill group appears in a decode group's batch, the one computing the
//! fewest requests, and the base migrates its contexts there. A prompt continues on the
//! group it began on, so a change of the ratio moves no prompt half computed.
//!
//! How many groups prefill follows the demand the queue shows: the tokens waiting in prefill
//! (every pending token of the requests with no token yet) against the tokens waiting in decode
//! (the pending tokens of the others), each smoothed over about a second of the base's clock
//! (an exponentially weighted moving average) so that one step's burst does not move the ratio.
//! The groups are divided in proportion, at least one of each when there are two or more; with
//! one group, that group computes both. Called by the leader over the replicas as groups, the
//! same rule sends a new request to a prefill replica and, asked again once it has a token, to a
//! decode replica.
//!
//! In a shortage, the shared blocks no record holds are given up first, the least recently read
//! first; then the short group's running requests, the latest arrival first.
//!
//! It rejects no request: a waiting request waits until a step admits it.

use std::cmp::Reverse;
use std::num::NonZeroU32;

use hlse::decision::{Candidates, Pick};
use hlse::register;
use hlse::request::Request;
use hlse::schedule::{self, Batch, Block, Budget, Group, Packing, Schedule, Shortage, Victim};
use hlse::time::Instant;

/// Prompts on the first groups, decodes on the others, split in proportion to queued token demand.
pub struct DemandSplit {
    /// Time constant of the demand moving average, in seconds (`0.0` applies each reading
    /// immediately without smoothing).
    smoothing_seconds: f64,
    /// Prefill group share used when total observed demand is zero, in `[0.0, 1.0]`.
    idle_prefill_share: f64,
    /// The smoothed tokens waiting in prefill and in decode. Soft state: a replaced package
    /// starts again from the next queue it reads.
    prefill: f64,
    decode: f64,
    /// When the averages last took a queue in; `None` before the first.
    at: Option<Instant>,
    /// Alternation bit for groups holding both running decodes and running prompts: `false` serves
    /// decodes first, `true` serves one `chunk`-bounded prompt turn next.
    prompts_next: bool,
}

impl DemandSplit {
    /// Creates a demand-driven split with explicit finite EWMA smoothing time constant
    /// (`>= 0.0` seconds; `0.0` applies readings immediately) and finite idle prefill share
    /// (`[0.0, 1.0]`).
    ///
    /// # Panics
    ///
    /// Panics if `smoothing_seconds` is non-finite or negative, or if `idle_prefill_share` is
    /// non-finite or outside `[0.0, 1.0]`.
    pub fn new(smoothing_seconds: f64, idle_prefill_share: f64) -> Self {
        assert!(
            smoothing_seconds.is_finite() && smoothing_seconds >= 0.0,
            "DemandSplit smoothing_seconds must be finite and >= 0.0, got {smoothing_seconds}"
        );
        assert!(
            idle_prefill_share.is_finite() && (0.0..=1.0).contains(&idle_prefill_share),
            "DemandSplit idle_prefill_share must be finite and within [0.0, 1.0], got {idle_prefill_share}"
        );
        Self {
            smoothing_seconds,
            idle_prefill_share,
            prefill: 0.0,
            decode: 0.0,
            at: None,
            prompts_next: false,
        }
    }

    /// Takes the demand the step's `requests` show into the averages, at the step's instant.
    fn observe(&mut self, requests: &Candidates<'_, Request>) {
        let (mut prefill, mut decode) = (0.0, 0.0);
        for request in requests.iter() {
            let pending = f64::from(request.pending());
            if request.generated() == 0 {
                prefill += pending;
            } else {
                decode += pending;
            }
        }

        // The weight of the new reading grows with the time since the last one.
        let now = Instant::now();
        let weight = match self.at {
            None => 1.0,
            Some(_) if self.smoothing_seconds <= 0.0 => 1.0,
            Some(at) => 1.0 - (-(now - at).as_secs_f64() / self.smoothing_seconds).exp(),
        };
        self.prefill += weight * (prefill - self.prefill);
        self.decode += weight * (decode - self.decode);
        self.at = Some(now);
    }

    /// How many of `groups` groups prefill: in proportion to the demand, at least one of each
    /// when there are two or more, every group when there is one.
    fn prefill_groups(&self, groups: usize) -> usize {
        if groups < 2 {
            return groups;
        }

        let total = self.prefill + self.decode;
        let share = if total > 0.0 {
            self.prefill / total
        } else {
            self.idle_prefill_share
        };

        ((groups as f64 * share).round() as usize).clamp(1, groups - 1)
    }
}

/// Magic header and version tag for [`DemandSplit`] checkpoint snapshots.
const CHECKPOINT_MAGIC: [u8; 4] = *b"DMND";
const CHECKPOINT_VERSION: u8 = 1;

impl hlse::Checkpointable for DemandSplit {
    fn save(&mut self) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 + 1 + 8 + 8 + 1 + 8 + 1);
        out.extend_from_slice(&CHECKPOINT_MAGIC);
        out.push(CHECKPOINT_VERSION);
        out.extend_from_slice(&self.prefill.to_bits().to_le_bytes());
        out.extend_from_slice(&self.decode.to_bits().to_le_bytes());
        match self.at {
            Some(at) => {
                out.push(1);
                out.extend_from_slice(&at.as_nanos().to_le_bytes());
            }
            None => out.push(0),
        }
        out.push(u8::from(self.prompts_next));
        out
    }

    fn restore(&mut self, state: Vec<u8>) {
        if state.len() < 23 || state[0..4] != CHECKPOINT_MAGIC || state[4] != CHECKPOINT_VERSION {
            return;
        }
        let (Ok(prefill_bits), Ok(decode_bits)) = (
            state[5..13].try_into().map(u64::from_le_bytes),
            state[13..21].try_into().map(u64::from_le_bytes),
        ) else {
            return;
        };
        let (at, cursor) = match state[21] {
            0 => (None, &state[22..]),
            1 => {
                let Some(bytes) = state.get(22..30) else {
                    return;
                };
                let Ok(nanos) = bytes.try_into().map(u64::from_le_bytes) else {
                    return;
                };
                (Some(Instant::from_nanos(nanos)), &state[30..])
            }
            _ => return,
        };
        let prompts_next = match cursor {
            [0] => false,
            [1] => true,
            _ => return,
        };
        let prefill = f64::from_bits(prefill_bits);
        let decode = f64::from_bits(decode_bits);
        if !prefill.is_finite() || prefill < 0.0 || !decode.is_finite() || decode < 0.0 {
            return;
        }
        self.prefill = prefill;
        self.decode = decode;
        self.at = at;
        self.prompts_next = prompts_next;
    }
}

/// A runnable running request snapshot cached once per step.
struct Running<'s> {
    pick: Pick<'s, Request>,
    held: usize,
    pending: u32,
    decodes: bool,
    emitted_at: Instant,
    arrived_at: Instant,
    id: u64,
}

impl Schedule for DemandSplit {
    fn pick<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        groups: Candidates<'s, Group>,
        budget: Budget,
    ) -> Vec<Batch<'s>> {
        self.observe(&requests);

        let chunk = schedule::chunk();
        let mut step = Packing::new(groups, &budget);
        let count = step.groups().len();
        // The first `split` groups, in the order they are lent, prefill.
        let split = self.prefill_groups(count);
        // With one group, it computes both phases.
        let decoders = if split == count {
            0..count
        } else {
            split..count
        };

        let (running, waiting) = requests.partition(|request| request.group().is_some());
        let running: Vec<Running<'s>> = running
            .split()
            .into_iter()
            .filter_map(|(pick, request)| {
                let held = step.holding(&request)?;
                let pending = request.pending();
                if pending == 0 {
                    return None;
                }
                Some(Running {
                    pick,
                    held,
                    pending,
                    decodes: request.generated() > 0,
                    emitted_at: request.emitted_at(),
                    arrived_at: request.arrived_at(),
                    id: request.id().0,
                })
            })
            .collect();

        let mut group_has_prompts = vec![false; count];
        let mut group_has_decodes = vec![false; count];
        let mut decodes: Vec<Running<'s>> = Vec::new();
        let mut prompts: Vec<Running<'s>> = Vec::new();
        for item in running {
            if item.decodes {
                if decoders.contains(&item.held) {
                    group_has_decodes[item.held] = true;
                }
                decodes.push(item);
            } else {
                group_has_prompts[item.held] = true;
                prompts.push(item);
            }
        }

        let any_mixed = (0..count).any(|g| group_has_prompts[g] && group_has_decodes[g]);
        let run_prompts_on_mixed = if any_mixed && step.room().is_some() {
            let take_prompts = self.prompts_next;
            self.prompts_next = !self.prompts_next;
            take_prompts
        } else {
            false
        };

        // Decodes first: on a decode group they stay; on a prefill group they migrate to the
        // decode group computing the fewest requests. Groups holding both running decodes and
        // running prompts alternate homogeneous decode and single-chunk prompt turns.
        decodes.sort_by_key(|item| (item.emitted_at, item.arrived_at, item.id));
        let mut placed_decode = vec![false; count];
        for item in decodes {
            if step.room().is_none() {
                break;
            }

            let index = if decoders.contains(&item.held) {
                if group_has_prompts[item.held] && run_prompts_on_mixed {
                    continue;
                }
                item.held
            } else {
                let Some(index) = decoders
                    .clone()
                    .filter(|&g| !(group_has_prompts[g] && run_prompts_on_mixed))
                    .min_by_key(|&g| (step.load(g), Reverse(step.free(g)), g))
                else {
                    continue;
                };
                step.transfer(item.held, index);
                index
            };

            if step.place(index, item.pick, item.pending).is_some() && item.held == index {
                placed_decode[index] = true;
            }
        }

        // Prompts in progress continue where they began, in arrival order.
        prompts.sort_by_key(|item| (item.arrived_at, item.id));
        let mut mixed_prompt_cap = vec![chunk.get(); count];
        for item in prompts {
            if placed_decode[item.held] {
                continue;
            }
            let is_mixed = group_has_decodes[item.held];
            if is_mixed && !run_prompts_on_mixed {
                continue;
            }
            let group_limit = if is_mixed {
                mixed_prompt_cap[item.held]
            } else {
                u32::MAX
            };
            let wanted = item.pending.min(chunk.get()).min(group_limit);
            if let Some(placed) = step.place(item.held, item.pick, wanted)
                && is_mixed
            {
                mixed_prompt_cap[item.held] =
                    mixed_prompt_cap[item.held].saturating_sub(placed.get());
            }
        }

        // New prompts go to the prefill group with the most room and waiting continuations
        // (already-generated migrations) go directly to the least-loaded decode group with room,
        // first come, first served.
        for (pick, request) in waiting.split() {
            let Some(pending) = NonZeroU32::new(request.pending()) else {
                continue;
            };
            if step.room().is_none() {
                break;
            }
            let (index, wanted) = if request.generated() > 0 {
                let Some(index) = decoders
                    .clone()
                    .filter(|&index| step.free(index) >= pending.get())
                    .min_by_key(|&index| (step.load(index), Reverse(step.free(index)), index))
                else {
                    break;
                };
                (index, 1)
            } else {
                let Some(index) = step.worst_fit(0..split, pending.get()) else {
                    break;
                };
                (index, pending.min(chunk).get())
            };
            if step.admit(index, pick, wanted, pending.get()).is_none() {
                break;
            }
        }

        step.finish()
    }

    /// Unheld shared blocks, least recently read first; then the short group's running
    /// requests, the latest arrival first.
    fn preempt<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        blocks: Candidates<'s, Block>,
        shortage: Shortage,
    ) -> Vec<Victim<'s>> {
        schedule::reclaim(requests, blocks, shortage, Block::lru, |request| {
            Reverse(request.arrived_at())
        })
    }
}

/// Registers the schedule with explicit EWMA smoothing time constant (seconds) and idle prefill
/// group share (`[0.0, 1.0]`).
pub fn register(smoothing_seconds: f64, idle_prefill_share: f64) {
    register::policy::schedule(DemandSplit::new(smoothing_seconds, idle_prefill_share));
}

#[cfg(test)]
mod tests {
    use hlse::schedule::BlockId;
    use hlse_testing::{Base, Record, budget};

    use super::*;

    fn waiting(arrived_at: u64, pending: u32) -> Record {
        Record {
            arrived_at,
            pending,
            ..Record::default()
        }
    }

    fn decoding(arrived_at: u64, group: usize) -> Record {
        Record {
            arrived_at,
            pending: 1,
            generated: 1,
            group: Some(group),
            ..Record::default()
        }
    }

    fn split() -> DemandSplit {
        DemandSplit::new(1.0, 0.5)
    }

    #[test]
    fn prompts_go_to_the_prefill_group_and_decodes_to_the_decode_group() {
        let mut base = Base::default();
        base.record(1, decoding(1, 0));
        base.record(2, decoding(2, 1));
        base.record(3, waiting(3, 200));
        let work = base.pick(&mut split(), &[4096, 4096], budget(8192, 256));

        // Request 1 produced its first token on group 0 and moves to group 1.
        assert_eq!(work, [(0, 3, 200), (1, 1, 1), (1, 2, 1)]);
    }

    #[test]
    fn a_new_request_is_routed_to_a_prefill_replica_then_transferred_to_a_decode_replica() {
        let mut base = Base::default();
        let mut schedule = split();
        base.record(1, waiting(1, 64));

        let first = base.pick(&mut schedule, &[4096, 4096], budget(8192, 256));
        assert_eq!(first, [(0, 1, 64)]);

        // Asked again once the request has a token, on the replica that computed its prompt.
        *base.record_mut(1) = decoding(1, 0);
        let second = base.pick(&mut schedule, &[4096, 4096], budget(8192, 256));
        assert_eq!(second, [(1, 1, 1)]);
    }

    #[test]
    fn waiting_continuations_admit_directly_to_decode_groups() {
        let mut base = Base::default();
        // Equal prefill and decode pending demand splits 4 groups into 2P2D (`0..2` / `2..4`).
        base.record(1, decoding(1, 2));
        base.record(
            2,
            Record {
                arrived_at: 2,
                pending: 2048,
                generated: 8,
                ..Record::default()
            },
        );
        base.record(3, waiting(3, 2049));

        let work = base.pick(&mut split(), &[8192; 4], budget(8192, 256));

        // Waiting continuation 2 lands directly on idle decode group 3 (not prefill 0..2) with
        // 1 budget token; waiting new prompt 3 lands on prefill group 0.
        assert_eq!(work, [(0, 3, 2049), (2, 1, 1), (3, 2, 1)]);
    }

    #[test]
    fn one_group_computes_both_phases() {
        let mut base = Base::default();
        base.record(1, decoding(1, 0));
        base.record(2, waiting(2, 300));
        let work = base.pick(&mut split(), &[4096], budget(8192, 256));

        assert_eq!(work, [(0, 1, 1), (0, 2, 300)]);
    }

    #[test]
    fn the_ratio_follows_the_demand_the_queue_shows() {
        // Four groups and prompts that outweigh the decodes three to one: three prefill.
        let mut base = Base::default();
        base.record(1, decoding(1, 3));
        for id in 2..=4 {
            base.record(id, waiting(id, 1));
        }
        let work = base.pick(&mut split(), &[100, 201, 200, 100], budget(8192, 256));
        // Each prompt goes to the prefill group with the most room (the lower index among
        // equals): 1, then 1 again, then 2; the decode stays on group 3.
        assert_eq!(work, [(1, 2, 1), (1, 3, 1), (2, 4, 1), (3, 1, 1)]);

        // Decodes that outweigh the prompts: one group prefills, three decode.
        let mut base = Base::default();
        for id in 1..=6 {
            base.record(id, decoding(id, 0));
        }
        base.record(7, waiting(7, 2));
        let work = base.pick(&mut split(), &[4096; 4], budget(8192, 256));
        let groups: Vec<usize> = work.iter().map(|(group, ..)| *group).collect();
        assert_eq!(groups, [0, 1, 1, 2, 2, 3, 3]);
    }

    #[test]
    fn one_step_s_burst_does_not_move_the_ratio_but_a_lasting_change_does() {
        let mut base = Base::default();
        let mut schedule = split();
        for id in 1..=6 {
            base.record(id, decoding(id, 3));
        }
        base.pick(&mut schedule, &[4096; 4], budget(8192, 256));
        assert_eq!(schedule.prefill_groups(4), 1);

        // A burst of prompts 10 ms later: the average barely moves.
        base.record(7, waiting(7, 60));
        base.at(10_000_000);
        base.pick(&mut schedule, &[4096; 4], budget(8192, 256));
        assert_eq!(schedule.prefill_groups(4), 1);

        // The prompts still wait five seconds later: three groups prefill.
        base.at(5_000_000_000);
        base.pick(&mut schedule, &[4096; 4], budget(8192, 256));
        assert_eq!(schedule.prefill_groups(4), 3);
    }

    #[test]
    fn a_shortage_gives_up_unheld_blocks_then_the_latest_running_request() {
        let mut base = Base::default();
        base.record(1, decoding(1, 1));
        base.record(2, decoding(2, 1));
        let blocks = vec![
            Block::new(BlockId(1), 0, Instant::from_nanos(8), 16),
            Block::new(BlockId(2), 0, Instant::from_nanos(3), 16),
        ];

        let given = base.preempt(&mut split(), Shortage::new(1, 16), blocks);

        assert_eq!(given, ["block 2", "block 1", "request 2", "request 1"]);
    }

    #[test]
    fn mixed_single_group_alternates_homogeneous_decode_and_chunk_prefill_turns() {
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 512;
        base.record(
            1,
            Record {
                arrived_at: 1,
                emitted_at: 500,
                pending: 4,
                generated: 10,
                group: Some(0),
                ..Record::default()
            },
        );
        base.record(
            2,
            Record {
                arrived_at: 100,
                emitted_at: 100,
                pending: 4096,
                generated: 0,
                group: Some(0),
                ..Record::default()
            },
        );
        let mut schedule = split();
        assert_eq!(
            base.pick(&mut schedule, &[1 << 20], budget(512, 64)),
            [(0, 1, 4)]
        );
        assert_eq!(
            base.pick(&mut schedule, &[1 << 20], budget(512, 64)),
            [(0, 2, 512)]
        );
    }

    #[test]
    fn cross_group_decode_transfer_does_not_block_target_groups_running_prompt() {
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 512;

        // Equal prefill (512) and decode (512) demand splits 4 groups into 2P2D (`0..2` / `2..4`).
        // Decode 1 on prefill group 0 transfers to least-loaded decode group 2 while group 2
        // still holds leftover running prompt 2.
        base.record(
            1,
            Record {
                arrived_at: 1,
                pending: 256,
                generated: 1,
                group: Some(0),
                ..Record::default()
            },
        );
        base.record(
            2,
            Record {
                arrived_at: 2,
                pending: 512,
                generated: 0,
                group: Some(2),
                ..Record::default()
            },
        );
        base.record(
            3,
            Record {
                arrived_at: 3,
                pending: 128,
                generated: 5,
                group: Some(3),
                ..Record::default()
            },
        );
        base.record(
            4,
            Record {
                arrived_at: 4,
                pending: 128,
                generated: 5,
                group: Some(3),
                ..Record::default()
            },
        );

        let work = base.pick(&mut split(), &[1 << 20; 4], budget(8192, 128));
        assert_eq!(work, [(2, 1, 256), (2, 2, 512), (3, 3, 128), (3, 4, 128)]);
    }

    #[test]
    fn demand_split_checkpoint_roundtrip_preserves_ewma_state() {
        use hlse::Checkpointable;

        let mut sched = DemandSplit {
            smoothing_seconds: 1.0,
            idle_prefill_share: 0.5,
            prefill: 120.5,
            decode: 34.25,
            at: Some(Instant::from_nanos(5_000_000)),
            prompts_next: true,
        };
        let snap = sched.save();
        sched.prefill = 0.0;
        sched.decode = 0.0;
        sched.at = None;
        sched.prompts_next = false;
        sched.restore(snap);
        assert_eq!(sched.prefill, 120.5);
        assert_eq!(sched.decode, 34.25);
        assert_eq!(sched.at, Some(Instant::from_nanos(5_000_000)));
        assert!(sched.prompts_next);
    }

    #[test]
    fn zero_groups_and_zero_smoothing_boundaries_are_well_defined() {
        let mut base = Base::default();
        let mut schedule = DemandSplit::new(0.0, 0.0);
        assert_eq!(schedule.prefill_groups(0), 0);
        assert_eq!(schedule.prefill_groups(1), 1);
        assert_eq!(schedule.prefill_groups(4), 1);
        base.record(1, waiting(1, 32));
        assert!(base.pick(&mut schedule, &[], budget(1024, 16)).is_empty());

        let immediate = DemandSplit::new(0.0, 1.0);
        assert_eq!(immediate.prefill_groups(4), 3);
    }

    #[test]
    fn corrupt_non_finite_or_negative_checkpoint_does_not_poison_ewma() {
        use hlse::Checkpointable;

        let mut sched = DemandSplit::new(1.0, 0.5);
        sched.prefill = 10.0;
        sched.decode = 20.0;

        for (bad_p, bad_d) in [
            (f64::NAN, 1.0),
            (1.0, f64::INFINITY),
            (f64::NEG_INFINITY, 1.0),
            (-1.0, 1.0),
            (1.0, -0.5),
        ] {
            let mut bad = Vec::new();
            bad.extend_from_slice(&CHECKPOINT_MAGIC);
            bad.push(CHECKPOINT_VERSION);
            bad.extend_from_slice(&bad_p.to_bits().to_le_bytes());
            bad.extend_from_slice(&bad_d.to_bits().to_le_bytes());
            bad.push(0);
            bad.push(0);
            sched.restore(bad);
            assert_eq!(sched.prefill, 10.0);
            assert_eq!(sched.decode, 20.0);
        }
    }

    #[test]
    #[should_panic(expected = "smoothing_seconds")]
    fn rejects_nan_smoothing_seconds() {
        let _ = DemandSplit::new(f64::NAN, 0.5);
    }

    #[test]
    #[should_panic(expected = "smoothing_seconds")]
    fn rejects_infinite_smoothing_seconds() {
        let _ = DemandSplit::new(f64::INFINITY, 0.5);
    }

    #[test]
    #[should_panic(expected = "smoothing_seconds")]
    fn rejects_negative_smoothing_seconds() {
        let _ = DemandSplit::new(-0.1, 0.5);
    }

    #[test]
    #[should_panic(expected = "idle_prefill_share")]
    fn rejects_nan_idle_prefill_share() {
        let _ = DemandSplit::new(1.0, f64::NAN);
    }

    #[test]
    #[should_panic(expected = "idle_prefill_share")]
    fn rejects_out_of_range_idle_prefill_share() {
        let _ = DemandSplit::new(1.0, 1.5);
    }

    #[test]
    #[should_panic(expected = "idle_prefill_share")]
    fn rejects_negative_idle_prefill_share() {
        let _ = DemandSplit::new(1.0, -0.1);
    }
}
