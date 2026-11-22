//! Deadlines: a schedule that rejects a waiting request once it can no longer have its prompt
//! computed by the deadline it states.
//!
//! A request states its deadline through its priority, the field the protocol already carries
//! (`priority` of an OpenAI request, [`Request::priority`]). The deadlines are the package's
//! parameter: the deployment's `main` gives the most time a request of each bounded priority may
//! take from its arrival to the end of its prefill, its first token ([`register()`]). A request of a
//! priority the deployment bounds by no deadline is never rejected.
//!
//! Every step, before `pick`, a waiting request whose admission has not started is rejected when
//! the time it has waited (the step's instant, [`Instant::now`], less [`Request::arrived_at`])
//! plus the estimated time of its prefill exceeds its deadline: it cannot meet it even if it were
//! admitted now, so it ends at once with an error rather than late. The estimate computes the
//! request's pending tokens in chunks of `chunked_prefill_size`, each chunk at the step time the
//! base measured for the smallest prefill shape that holds it, or at the per-token time of the
//! largest measured one for a chunk beyond every one. The prefill shapes are the budget's buckets
//! of no capability flag ([`Bucket::flags`](evoserve::schedule::Bucket::flags) `0`) with a
//! measured step time, as the last `pick` read them; until one is measured, the estimate is zero
//! and the wait alone counts.
//!
//! Everything else is the built-in schedule's ([`Arrival`]): `pick` over the requests left after
//! the rejections, and `preempt`.

use std::collections::BTreeMap;

use arrival::Arrival;
use evoserve::decision::{Candidates, Pick};
use evoserve::register;
use evoserve::request::Request;
use evoserve::schedule::{self, Batch, Block, Budget, Group, Schedule, Shortage, Victim};
use evoserve::time::{Duration, Instant};

/// The built-in schedule, with the waiting requests past their deadline rejected.
#[derive(Debug, Default)]
pub struct Deadline {
    arrival: Arrival,
    /// By priority, the most time from a request's arrival to the end of its prefill.
    deadlines: BTreeMap<i32, Duration>,
    /// The prefill shapes the base measured, as `(tokens, step time in microseconds)`, from the
    /// budget of the last `pick`.
    prefill: Vec<(u32, u64)>,
}

impl Deadline {
    /// The schedule that holds a request of each priority of `deadlines` to its deadline.
    pub fn new(deadlines: impl IntoIterator<Item = (i32, Duration)>) -> Self {
        Self {
            deadlines: deadlines.into_iter().collect(),
            ..Self::default()
        }
    }

    /// The estimated time to compute `tokens` prompt tokens in chunks of `chunk`: each whole
    /// chunk and the rest at their measured step times.
    fn prefill_time(&self, tokens: u32, chunk: u32) -> Duration {
        let (chunks, rest) = (tokens / chunk, tokens % chunk);

        let mut micros = u64::from(chunks).saturating_mul(self.step_micros(chunk));
        if rest > 0 {
            micros = micros.saturating_add(self.step_micros(rest));
        }
        Duration::from_micros(micros)
    }

    /// The measured step time of a prefill step of `tokens` tokens, in microseconds: the one of
    /// the smallest measured prefill shape that holds them, or beyond every one the largest's time
    /// scaled by tokens; zero before any is measured.
    fn step_micros(&self, tokens: u32) -> u64 {
        let holding = self
            .prefill
            .iter()
            .filter(|(shape, _)| *shape >= tokens)
            .min_by_key(|(shape, _)| *shape);
        if let Some(&(_, micros)) = holding {
            return micros;
        }

        self.prefill
            .iter()
            .max_by_key(|(shape, _)| *shape)
            .map_or(0, |&(shape, micros)| {
                micros.saturating_mul(u64::from(tokens)) / u64::from(shape.max(1))
            })
    }
}

impl Schedule for Deadline {
    fn pick<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        groups: Candidates<'s, Group>,
        budget: Budget,
    ) -> Vec<Batch<'s>> {
        // The step times the next `reject` estimates prefills by.
        self.prefill = budget
            .buckets
            .iter()
            .filter(|bucket| bucket.flags == 0 && bucket.micros > 0 && bucket.tokens > 0)
            .map(|bucket| (bucket.tokens, bucket.micros))
            .collect();

        self.arrival.pick(requests, groups, budget)
    }

    fn preempt<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        blocks: Candidates<'s, Block>,
        shortage: Shortage,
    ) -> Vec<Victim<'s>> {
        self.arrival.preempt(requests, blocks, shortage)
    }

    /// The candidates are the waiting requests whose admission has not started: an admission
    /// under way is never rejected.
    fn reject<'s>(&mut self, requests: Candidates<'s, Request>) -> Vec<Pick<'s, Request>> {
        if self.deadlines.is_empty() {
            return Vec::new();
        }
        let chunk = schedule::options().chunked_prefill_size.max(1);
        let now = Instant::now();

        // The priority first: a request of an unbounded one reads nothing more.
        let late = |request: &Request| {
            let Some(&deadline) = self.deadlines.get(&request.priority()) else {
                return false;
            };
            let waited = now - request.arrived_at();
            let prefill = self.prefill_time(request.pending(), chunk);
            waited.saturating_add(prefill) > deadline
        };
        requests
            .split()
            .into_iter()
            .filter(|(_, request)| late(request))
            .map(|(pick, _)| pick)
            .collect()
    }
}

/// Registers the schedule at `"schedule"`, holding a request of each priority of `deadlines` to
/// its deadline: the most time from its arrival to its first token.
pub fn register(deadlines: impl IntoIterator<Item = (i32, Duration)>) {
    register::schedule(Deadline::new(deadlines));
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use evoserve::schedule::Bucket;
    use evoserve_testing::{Base, Record, budget};

    use super::*;

    /// The priority the cases bound, by a deadline of one second.
    const BOUNDED: i32 = 1;

    /// Milliseconds as nanoseconds of the base's clock.
    const MS: u64 = 1_000_000;

    fn waiting(priority: i32, pending: u32) -> Record {
        Record {
            priority,
            pending,
            ..Record::default()
        }
    }

    fn schedule() -> Deadline {
        Deadline::new([(BOUNDED, Duration::from_secs(1))])
    }

    fn shape(function: &'static str, tokens: u32, micros: u64, flags: u8) -> Bucket {
        Bucket {
            function: Cow::Borrowed(function),
            tokens,
            requests: 4,
            micros,
            capacity: 0,
            flags,
            microbatches: 1,
        }
    }

    /// A budget whose prefill shapes of 64 and 512 tokens step in 20 ms and 100 ms, a prefill of
    /// 4096 tokens is not measured yet, and a decode shape of 1 ms.
    fn measured() -> Budget {
        Budget {
            buckets: vec![
                shape("prefill", 64, 20_000, 0),
                shape("prefill", 512, 100_000, 0),
                shape("prefill", 4096, 0, 0),
                shape("decode", 8, 1_000, Bucket::PROGRESS),
            ],
            ..budget(8192, 16)
        }
    }

    /// Whether `schedule` rejects request 1 of `base` at `at` milliseconds.
    fn rejected_at(base: &mut Base, schedule: &mut Deadline, at: u64) -> bool {
        base.at(at * MS);
        base.reject(schedule) == [1]
    }

    #[test]
    fn a_waiting_request_is_rejected_once_its_wait_and_estimated_prefill_pass_its_deadline() {
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 512;
        // Two chunks of 512 tokens at 100 ms and a rest of 76, which the shape of 512 holds:
        // 300 ms of prefill.
        base.record(1, waiting(BOUNDED, 1100));
        let mut schedule = schedule();
        base.pick(&mut schedule, &[8192], measured());

        assert!(!rejected_at(&mut base, &mut schedule, 700));
        assert!(rejected_at(&mut base, &mut schedule, 701));
    }

    #[test]
    fn a_chunk_beyond_every_measured_shape_takes_the_largest_ones_time_per_token() {
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 4096;
        // One chunk of 2048 tokens, four times the largest measured shape: 400 ms.
        base.record(1, waiting(BOUNDED, 2048));
        let mut schedule = schedule();
        base.pick(&mut schedule, &[8192], measured());

        assert!(!rejected_at(&mut base, &mut schedule, 600));
        assert!(rejected_at(&mut base, &mut schedule, 601));
    }

    #[test]
    fn before_a_prefill_is_measured_the_wait_alone_counts() {
        let mut base = Base::default();
        base.record(1, waiting(BOUNDED, 1100));
        let mut schedule = schedule();

        assert!(!rejected_at(&mut base, &mut schedule, 1000));
        assert!(rejected_at(&mut base, &mut schedule, 1001));
    }

    #[test]
    fn no_deadline_binds_another_priority_an_admission_under_way_or_a_running_request() {
        let mut base = Base::default();
        base.record(1, waiting(0, 100));
        base.record(
            2,
            Record {
                admitting: true,
                ..waiting(BOUNDED, 100)
            },
        );
        base.record(
            3,
            Record {
                group: Some(0),
                ..waiting(BOUNDED, 100)
            },
        );
        // An hour after every request arrived.
        base.at(3_600_000 * MS);

        let rejected = base.reject(&mut schedule());

        assert!(rejected.is_empty(), "{rejected:?}");
    }
}
