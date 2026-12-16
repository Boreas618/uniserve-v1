//! Verification length of speculative decoding: a schedule that grants each decoding request as
//! many drafts as are likely to survive verification.
//!
//! A decoding request is one whose prompt positions were all issued to steps (`computed() +
//! in_flight() >= prompt()`). Of a model with a drafter, its `pending()` is the positions the
//! model's `next` stated for its next step: its certain token and the drafts the drafter proposes
//! after it, served while its earlier steps are still on the device. Its work is one plus the
//! drafts it verifies. Draft `i` (counting from one) is verified when the probability that it
//! survives, that the target accepts it and every draft before it, is at least `keep`:
//!
//! - the model's own estimate, `request.output("survival")[i - 1]`, when its last step stated
//!   one;
//! - otherwise `α^i`, where `α` is the request's measured acceptance of a draft: the drafts it
//!   had accepted over those accepted and those rejected, by Laplace's rule of succession
//!   (`(accepted + 1) / (accepted + rejected + 2)`, one half before any measurement). The first
//!   draft is then verified whatever its probability: one token more costs a decode step, bound
//!   by memory, almost nothing, and it keeps the acceptance measured.
//!
//! The acceptance is measured from the steps that land, which a request's `computed()` and
//! `in_flight()` state: a step adds its bound to `in_flight()` when the base issues it, and when
//! it lands it gives its bound back and adds the positions it committed to `computed()`. The
//! schedule holds the bounds it granted a request in the order it granted them; when one
//! verification of `d` drafts is all that landed since the request was last seen, the `c`
//! positions it committed are its certain token and `c - 1` accepted drafts, and one draft was
//! rejected unless all `d` were accepted. Several steps landing together, or a request whose
//! steps on the device are not the grants the schedule holds (a grant the base refused, steps
//! issued before the schedule saw the request), measure nothing: the schedule then holds what
//! is on the device as one step it does not measure. The measurements are soft state, kept per
//! request while the request is in the queue; a replaced package measures again from one half.
//!
//! Every decoding request's certain token is taken first, then the drafts, in arrival order, in
//! what the budget leaves. Once the base measured the step time of the verification shapes
//! (`budget.buckets`), the step verifies only as many drafts as pay for their time: of the
//! measured shapes that hold the step's certain tokens, the one whose expected committed tokens
//! (the certain tokens and the survival probabilities of the most likely drafts it holds) per
//! microsecond is highest bounds the drafts, the most likely kept. Prompts compute after them,
//! the running ones first, then the waiting ones in arrival order, each at most
//! `chunked_prefill_size` tokens, admitted to the group with the most free positions while it
//! holds the whole prompt.
//!
//! In a shortage, the shared blocks no record holds are given up first, the least recently read
//! first; then the short group's running requests, the latest arrival first.
//!
//! It rejects no request: a waiting request waits until a step admits it.

use std::cmp::Reverse;
use std::collections::{HashMap, HashSet, VecDeque};
use std::num::NonZeroU32;

use hlse::decision::{Candidates, Pick};
use hlse::register;
use hlse::request::{Request, RequestId};
use hlse::schedule::{self, Batch, Block, Budget, Group, Packing, Schedule, Shortage, Victim};

use crate::survival;

/// A step the schedule granted a request and holds to be on the device.
#[derive(Clone, Copy, Debug)]
struct Granted {
    /// The step's bound: the positions it may commit at most.
    bound: u32,
    /// Whether it verifies drafts after its certain token, so its landing measures them.
    verifies: bool,
}

/// What the schedule measured of one request, and the steps it holds on the device.
#[derive(Clone, Debug, Default)]
struct Acceptance {
    /// Drafts the target accepted, and verifications that rejected one.
    accepted: u32,
    rejected: u32,
    /// The steps granted and not yet landed, oldest first, whose bounds sum to the request's
    /// `in_flight()` while the schedule's view of them holds.
    granted: VecDeque<Granted>,
    /// The request's `computed()` when it was last seen.
    computed: u32,
}

impl Acceptance {
    /// The probability that one draft is accepted.
    fn rate(&self) -> f64 {
        f64::from(self.accepted + 1) / f64::from(self.accepted + self.rejected + 2)
    }

    /// Takes in the request's `computed` and `in_flight` positions: the oldest granted steps
    /// whose bounds left `in_flight` landed, committing the positions `computed` gained. A lone
    /// landed verification is measured. Positions that no landing of the held steps explains
    /// (a grant the base refused, a step the schedule did not grant) measure nothing, and what
    /// is on the device is then held as one step that measures nothing.
    fn observe(&mut self, computed: u32, in_flight: u32) {
        let committed = computed.saturating_sub(self.computed);
        self.computed = computed;

        let mut held: u32 = self.granted.iter().map(|step| step.bound).sum();
        let mut landed = Vec::new();
        while held > in_flight {
            let Some(step) = self.granted.pop_front() else {
                break;
            };
            held -= step.bound;
            landed.push(step);
        }

        // Each landed step commits at least its certain token and at most its bound.
        let bounds: u32 = landed.iter().map(|step| step.bound).sum();
        let explained =
            held == in_flight && committed >= landed.len() as u32 && committed <= bounds;
        if !explained {
            self.granted.clear();
            if in_flight > 0 {
                self.granted.push_back(Granted {
                    bound: in_flight,
                    verifies: false,
                });
            }
            return;
        }

        if let [
            Granted {
                bound,
                verifies: true,
            },
        ] = landed[..]
        {
            // The certain token and the drafts after it that stood.
            let accepted = committed - 1;
            self.accepted += accepted;
            if committed < bound {
                self.rejected += 1;
            }
        }
    }

    /// Holds a step of `bound` positions the schedule granted, which verifies drafts when
    /// `verifies`.
    fn grant(&mut self, bound: u32, verifies: bool) {
        self.granted.push_back(Granted { bound, verifies });
    }
}

/// Whether every prompt position of `request` was issued to a step: it decodes from here on.
fn prompt_issued(request: &Request) -> bool {
    request.computed().saturating_add(request.in_flight()) >= request.prompt()
}

/// One plus the drafts likely to survive.
pub struct Speculation {
    /// The least survival probability of a draft worth verifying.
    keep: f64,
    /// Per decoding request in the queue.
    measured: HashMap<RequestId, Acceptance>,
    /// Round-robin tie-breaking cursor across equally roomy groups during admission.
    turn: usize,
}

impl Speculation {
    /// The schedule that verifies a draft whose survival probability is at least `keep`
    /// (`[0.0, 1.0]`).
    ///
    /// # Panics
    ///
    /// Panics if `keep` is non-finite or outside `[0.0, 1.0]`.
    pub fn new(keep: f64) -> Self {
        assert!(
            keep.is_finite() && (0.0..=1.0).contains(&keep),
            "Speculation keep must be finite and within [0.0, 1.0], got {keep}"
        );
        Self {
            keep,
            measured: HashMap::new(),
            turn: 0,
        }
    }

    /// The survival probability of each draft worth verifying of `request`, at most
    /// `available`, in draft order: each below the one before it.
    fn drafts(&self, request: &Request, available: u32) -> Vec<f64> {
        if let Some(kept) = survival::prefix(request, self.keep, available) {
            return kept;
        }

        let rate = self
            .measured
            .get(&request.id())
            .map_or(0.5, Acceptance::rate);
        let worth = (1..=available)
            .take_while(|&draft| rate.powi(draft as i32) >= self.keep)
            .count() as u32;

        // The first draft is verified even below `keep`: one token more costs a decode step,
        // bound by memory, almost nothing, and it keeps the acceptance measured.
        (1..=worth.max(1).min(available))
            .map(|draft| rate.powi(draft as i32))
            .collect()
    }
}

/// The most drafts a step of `certain` verified requests pays for, given each draft's survival
/// probability: over the verification shapes of `budget` whose step time the base measured and
/// that hold the certain tokens, the drafts of the shape with the most expected committed tokens
/// per microsecond, the most likely drafts first. `None` while no such shape is measured.
fn paid(budget: &Budget, certain: u32, survivals: &[f64]) -> Option<u32> {
    let mut likely = survivals.to_vec();
    likely.sort_by(|one, other| other.total_cmp(one));

    // The expected committed tokens of a step that verifies the `drafts` most likely drafts.
    let expected = |drafts: usize| f64::from(certain) + likely[..drafts].iter().sum::<f64>();

    budget
        .buckets
        .iter()
        // A verify bucket is a progress bucket whose rows take more than one token each.
        .filter(|bucket| bucket.stride() > 1 && bucket.micros > 0)
        .filter(|bucket| bucket.tokens >= certain && bucket.requests >= certain)
        .map(|bucket| {
            let drafts = ((bucket.tokens - certain) as usize).min(likely.len());
            (drafts, expected(drafts) / bucket.micros as f64)
        })
        .max_by(|one, other| one.1.total_cmp(&other.1))
        .map(|(drafts, _)| drafts as u32)
}

use crate::checkpoint::{self, checkpoint_state};

/// Magic tag for [`Speculation`] checkpoint snapshots; wire version is derived automatically from
/// [`SpeculationCheckpoint`]'s structural [`checkpoint::Schema::FINGERPRINT`].
const CHECKPOINT_MAGIC: [u8; 4] = *b"SPEC";

checkpoint_state! {
    struct SpeculationCheckpoint {
        measured: Vec<(u64, u32, u32, u32)>,
        turn: u64,
    }
}

impl hlse::Checkpointable for Speculation {
    fn save(&mut self) -> Vec<u8> {
        // Persist learned per-request acceptance counts across reload/switchover; in-flight
        // granted steps re-synchronize from host `computed()`/`in_flight()` on the next pick.
        let mut entries: Vec<(u64, u32, u32, u32)> = self
            .measured
            .iter()
            .map(|(id, acc)| (id.0, acc.accepted, acc.rejected, acc.computed))
            .collect();
        entries.sort_unstable_by_key(|(id, _, _, _)| *id);
        checkpoint::encode(
            CHECKPOINT_MAGIC,
            &SpeculationCheckpoint {
                measured: entries,
                turn: self.turn as u64,
            },
        )
    }

    fn restore(&mut self, state: Vec<u8>) {
        let Some(saved) = checkpoint::decode::<SpeculationCheckpoint>(CHECKPOINT_MAGIC, &state)
        else {
            return;
        };
        let Ok(turn) = usize::try_from(saved.turn) else {
            return;
        };
        let mut measured = HashMap::with_capacity(saved.measured.len());
        for (id, accepted, rejected, computed) in saved.measured {
            measured.insert(
                RequestId(id),
                Acceptance {
                    accepted,
                    rejected,
                    granted: VecDeque::new(),
                    computed,
                },
            );
        }
        self.measured = measured;
        self.turn = turn;
    }
}

impl Schedule for Speculation {
    fn pick<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        groups: Candidates<'s, Group>,
        budget: Budget,
    ) -> Vec<Batch<'s>> {
        let chunk = schedule::chunk();
        let mut step = Packing::new(groups, &budget);

        let (running, waiting) = requests.partition(|request| request.group().is_some());

        // Every running request takes in the steps that landed since it was last seen; the
        // measurements of the requests no longer running are dropped. A request whose steps are
        // still on the device states its next step all the same and may be granted it.
        let active: HashSet<RequestId> = running.iter().map(Request::id).collect();
        self.measured.retain(|id, _| active.contains(id));
        for request in running.iter() {
            self.measured
                .entry(request.id())
                .or_default()
                .observe(request.computed(), request.in_flight());
        }
        let (decodes, prompts) = running.partition(prompt_issued);
        let decoding: Vec<(Pick<'s, Request>, Request, usize)> = decodes
            .split()
            .into_iter()
            .filter(|(_, request)| request.pending() > 0)
            .filter_map(|(pick, request)| {
                let index = step.holding(&request)?;
                Some((pick, request, index))
            })
            .collect();

        // Every decode's certain token, then its drafts in what is left. Each grant is the
        // request's pick, its view, the index of its group, and its work. The grants are counted
        // here against what the step has left and given to the step together once their drafts
        // are known, so the step takes each in full.
        let mut tokens = step.tokens();
        let mut requests_left = step.requests();
        let mut granted: Vec<(Pick<'s, Request>, Request, usize, NonZeroU32)> = Vec::new();
        for (pick, request, index) in decoding {
            if tokens == 0 || requests_left == 0 {
                break;
            }
            granted.push((pick, request, index, NonZeroU32::MIN));
            tokens -= 1;
            requests_left -= 1;
        }
        let survivals: Vec<Vec<f64>> = granted
            .iter()
            .map(|(_, request, ..)| self.drafts(request, request.pending() - 1))
            .collect();
        let mut counts: Vec<u32> = survivals.iter().map(|drafts| drafts.len() as u32).collect();

        // Of the drafts worth verifying, those the measured step time pays for: the most likely,
        // in arrival order between drafts as likely, so each request keeps its first ones, as a
        // request's drafts survive less one by one.
        let every: Vec<f64> = survivals.iter().flatten().copied().collect();
        if let Some(paid) = paid(&budget, granted.len() as u32, &every) {
            let mut likely: Vec<(f64, usize, usize)> = survivals
                .iter()
                .enumerate()
                .flat_map(|(index, drafts)| {
                    drafts
                        .iter()
                        .enumerate()
                        .map(move |(draft, &probability)| (probability, index, draft))
                })
                .collect();
            likely.sort_by(|one, other| {
                other
                    .0
                    .total_cmp(&one.0)
                    .then((one.1, one.2).cmp(&(other.1, other.2)))
            });

            counts.iter_mut().for_each(|count| *count = 0);
            for (_, index, _) in likely.into_iter().take(paid as usize) {
                counts[index] += 1;
            }
        }

        for ((.., work), &count) in granted.iter_mut().zip(&counts) {
            let drafts = count.min(tokens);
            *work = work.saturating_add(drafts);
            tokens -= drafts;
        }
        for (pick, request, index, work) in granted {
            step.place(index, pick, work.get());

            self.measured
                .entry(request.id())
                .or_default()
                .grant(work.get(), work.get() > 1);
        }

        for (pick, request) in prompts.split() {
            let Some(take) = step.run(pick, &request, chunk.get()) else {
                continue;
            };

            self.measured
                .entry(request.id())
                .or_default()
                .grant(take.get(), false);
        }

        let groups = 0..step.groups().len();
        for (request, take) in
            step.admit_waiting_from(waiting.split(), groups, chunk, &mut self.turn)
        {
            self.measured
                .entry(request.id())
                .or_default()
                .grant(take.get(), false);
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

/// Registers the schedule that verifies a draft whose survival probability is at least `keep`.
pub fn register(keep: f64) {
    register::policy::schedule(Speculation::new(keep));
}

#[cfg(test)]
mod tests {
    use hlse::schedule::{BlockId, Bucket, GroupId};
    use hlse::time::Instant;
    use hlse_testing::{Base, Record, budget};

    use super::*;

    /// The prompt positions of a decoding request of the tests.
    const PROMPT: u32 = 100;

    /// A request decoding on group 0, its prompt and `generated` tokens computed, with its
    /// certain token and `drafts` drafts waiting.
    fn decoding(arrived_at: u64, generated: u32, drafts: u32) -> Record {
        Record {
            arrived_at,
            pending: 1 + drafts,
            generated,
            prompt: PROMPT,
            computed: PROMPT + generated,
            group: Some(0),
            ..Record::default()
        }
    }

    /// The base issues the step `work` granted request `id`: its bound joins the request's
    /// positions in flight. Returns the bound.
    fn issue(base: &mut Base, work: &[(GroupId, u64, u32)], id: u64) -> u32 {
        let bound = drafts(work, id) + 1;
        base.record_mut(id).in_flight += bound;
        bound
    }

    /// A step of request `id` of `bound` positions lands, committing `committed` of them.
    fn land(base: &mut Base, id: u64, bound: u32, committed: u32) {
        let record = base.record_mut(id);
        record.in_flight -= bound;
        record.computed += committed;
        record.generated += committed;
    }

    #[test]
    fn the_model_s_survival_decides_how_many_drafts_are_verified() {
        let mut base = Base::default();
        base.record(
            1,
            Record {
                outputs: vec![("survival".to_owned(), vec![0.9, 0.7, 0.55, 0.3, 0.2])],
                ..decoding(1, 4, 5)
            },
        );
        let work = base.pick(&mut Speculation::new(0.5), &[4096], budget(8192, 256));

        assert_eq!(work, [(0, 1, 4)]);
    }

    #[test]
    fn without_a_stated_survival_the_measured_acceptance_decides() {
        let mut base = Base::default();
        let mut schedule = Speculation::new(0.5);
        base.record(1, decoding(1, 1, 7));
        base.record(2, decoding(2, 1, 7));

        // Before any measurement the acceptance is one half: one draft each.
        let mut work = base.pick(&mut schedule, &[4096], budget(8192, 256));
        assert_eq!(work, [(0, 1, 2), (0, 2, 2)]);

        // The target accepts every draft of request 1 and none of request 2: each step is
        // issued and lands before the next is granted.
        for _ in 0..6 {
            let one = issue(&mut base, &work, 1);
            let two = issue(&mut base, &work, 2);
            land(&mut base, 1, one, one);
            land(&mut base, 2, two, 1);
            work = base.pick(&mut schedule, &[4096], budget(8192, 256));
        }

        assert!(drafts(&work, 1) >= 4, "{work:?}");
        assert_eq!(drafts(&work, 2), 1, "{work:?}");
    }

    /// A request states its next verification while its last one is still on the device, and
    /// each verification is measured when it lands: two steps overlapping, every draft
    /// accepted, still raise its grant.
    #[test]
    fn verifications_on_the_device_are_measured_as_they_land() {
        let mut base = Base::default();
        let mut schedule = Speculation::new(0.5);
        base.record(1, decoding(1, 1, 7));

        // A verification is issued, and the next is granted behind it.
        let work = base.pick(&mut schedule, &[4096], budget(8192, 256));
        let mut on_device = VecDeque::from([issue(&mut base, &work, 1)]);
        let mut work = base.pick(&mut schedule, &[4096], budget(8192, 256));
        on_device.push_back(issue(&mut base, &work, 1));

        // From then on the older lands, every draft accepted, and the next is granted behind
        // the one still on the device.
        for _ in 0..8 {
            let bound = on_device.pop_front().unwrap();
            land(&mut base, 1, bound, bound);
            work = base.pick(&mut schedule, &[4096], budget(8192, 256));
            on_device.push_back(issue(&mut base, &work, 1));
        }

        assert!(drafts(&work, 1) >= 4, "{work:?}");
    }

    /// Steps that the schedule cannot tell apart measure nothing: two verifications landing
    /// together, or positions on the device it did not grant, leave the acceptance where the
    /// lone landings put it.
    #[test]
    fn landings_the_schedule_cannot_attribute_measure_nothing() {
        let mut base = Base::default();
        let mut schedule = Speculation::new(0.5);
        base.record(1, decoding(1, 1, 7));

        // Two verifications on the device, every draft accepted, landing together: were they
        // measured as one, the request would be granted more than one draft.
        let work = base.pick(&mut schedule, &[4096], budget(8192, 256));
        let first = issue(&mut base, &work, 1);
        let work = base.pick(&mut schedule, &[4096], budget(8192, 256));
        let second = issue(&mut base, &work, 1);
        land(&mut base, 1, first, first);
        land(&mut base, 1, second, second);
        let work = base.pick(&mut schedule, &[4096], budget(8192, 256));
        assert_eq!(drafts(&work, 1), 1, "{work:?}");

        // Positions on the device the schedule did not grant: they land unmeasured.
        let foreign = 6;
        base.record_mut(1).in_flight += foreign;
        base.pick(&mut schedule, &[4096], budget(8192, 256));
        land(&mut base, 1, foreign, foreign);
        let work = base.pick(&mut schedule, &[4096], budget(8192, 256));
        assert_eq!(drafts(&work, 1), 1, "{work:?}");
    }

    /// A request whose prompt's last chunk is still on the device decodes: its verification
    /// may follow the chunk at once, granted as a verification rather than as a prompt.
    #[test]
    fn a_request_decodes_once_its_whole_prompt_is_issued() {
        let mut base = Base::default();
        base.record(
            1,
            Record {
                arrived_at: 1,
                pending: 4,
                prompt: PROMPT,
                computed: PROMPT - 40,
                in_flight: 40,
                group: Some(0),
                ..Record::default()
            },
        );
        let work = base.pick(&mut Speculation::new(0.5), &[4096], budget(8192, 256));

        // Unmeasured, it verifies its first draft only.
        assert_eq!(work, [(0, 1, 2)]);
    }

    /// Once the verification shapes' step times are measured, a step verifies the drafts its
    /// time pays for: here a shape of 4 tokens takes 100 µs and one of 16 tokens 400 µs, so two
    /// requests' certain tokens and their two likeliest drafts, both request 1's (expected 3.7
    /// tokens, 0.037 a microsecond), are worth more than all six drafts (expected 6.0, 0.015).
    #[test]
    fn the_measured_step_time_bounds_the_drafts_verified() {
        let mut base = Base::default();
        let survival = |values: &[f32]| vec![("survival".to_owned(), values.to_vec())];
        base.record(
            1,
            Record {
                outputs: survival(&[0.9, 0.8, 0.6, 0.5]),
                ..decoding(1, 4, 4)
            },
        );
        base.record(
            2,
            Record {
                outputs: survival(&[0.7, 0.5]),
                ..decoding(2, 4, 4)
            },
        );
        // A verify bucket of the two decoding requests: two progress rows of `tokens / 2`
        // tokens each, one certain and the rest drafts.
        let verify = |tokens, micros| Bucket {
            function: "verify".into(),
            tokens,
            requests: 2,
            micros,
            capacity: 0,
            flags: Bucket::PROGRESS,
            microbatches: 1,
        };
        let measured = Budget {
            buckets: vec![verify(4, 100), verify(16, 400)],
            ..budget(8192, 256)
        };

        let mut schedule = Speculation::new(0.5);
        let unmeasured = base.pick(&mut schedule, &[4096], budget(8192, 256));
        let bounded = base.pick(&mut schedule, &[4096], measured);

        assert_eq!(unmeasured, [(0, 1, 5), (0, 2, 3)]);
        assert_eq!(bounded, [(0, 1, 3), (0, 2, 1)]);
    }

    /// The drafts request `id` was granted in a step's `work`, each as (group, request, tokens).
    fn drafts(work: &[(GroupId, u64, u32)], id: u64) -> u32 {
        work.iter()
            .find(|(_, request, _)| *request == id)
            .map_or(0, |(_, _, tokens)| tokens - 1)
    }

    #[test]
    fn drafts_never_exceed_what_is_pending() {
        let mut base = Base::default();
        base.record(
            1,
            Record {
                outputs: vec![("survival".to_owned(), vec![0.99; 8])],
                ..decoding(1, 3, 2)
            },
        );
        let work = base.pick(&mut Speculation::new(0.5), &[4096], budget(8192, 256));

        assert_eq!(work, [(0, 1, 3)]);
    }

    #[test]
    fn every_decode_s_certain_token_comes_before_any_draft() {
        let mut base = Base::default();
        let sure = vec![("survival".to_owned(), vec![0.99; 4])];
        for id in 1..=3 {
            base.record(
                id,
                Record {
                    outputs: sure.clone(),
                    ..decoding(id, 2, 4)
                },
            );
        }
        let work = base.pick(&mut Speculation::new(0.5), &[4096], budget(6, 256));

        // Three certain tokens, then the three tokens left go to the first request's drafts.
        assert_eq!(work, [(0, 1, 4), (0, 2, 1), (0, 3, 1)]);
    }

    #[test]
    fn prompts_compute_in_what_the_verifications_leave() {
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 64;
        base.record(
            1,
            Record {
                outputs: vec![("survival".to_owned(), vec![0.8, 0.6])],
                ..decoding(1, 2, 3)
            },
        );
        base.record(
            2,
            Record {
                arrived_at: 2,
                pending: 500,
                ..Record::default()
            },
        );
        let work = base.pick(&mut Speculation::new(0.5), &[4096], budget(40, 256));

        assert_eq!(work, [(0, 1, 3), (0, 2, 37)]);
    }

    #[test]
    fn a_shortage_gives_up_unheld_blocks_then_the_latest_running_request() {
        let mut base = Base::default();
        base.record(1, decoding(1, 2, 3));
        base.record(2, decoding(2, 2, 3));
        let blocks = vec![Block::new(BlockId(6), 0, Instant::from_nanos(1), 16)];

        let given = base.preempt(&mut Speculation::new(0.5), Shortage::new(0, 16), blocks);

        assert_eq!(given, ["block 6", "request 2", "request 1"]);
    }

    #[test]
    fn speculation_checkpoint_roundtrip_preserves_measured_acceptance() {
        use hlse::Checkpointable;

        let mut sched = Speculation::new(0.5);
        sched.measured.insert(
            RequestId(7),
            Acceptance {
                accepted: 11,
                rejected: 3,
                granted: VecDeque::new(),
                computed: 42,
            },
        );
        let snap = sched.save();
        let mut restored = Speculation::new(0.5);
        restored.restore(snap);
        let acc = restored.measured.get(&RequestId(7)).expect("restored req");
        assert_eq!((acc.accepted, acc.rejected, acc.computed), (11, 3, 42));
    }

    #[test]
    fn rejects_non_finite_or_out_of_range_keep() {
        for invalid in [-0.01, 1.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let result = std::panic::catch_unwind(|| Speculation::new(invalid));
            assert!(result.is_err(), "keep={invalid} must be rejected");
        }
    }
}
