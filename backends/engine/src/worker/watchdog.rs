//! The engine's job watchdog.
//!
//! The control thread serves its channels and never waits for a job. Each of its waits ends, at the
//! latest, when the job in flight longest reaches the stall bound (`worker_config.watchdog_timeout`):
//! a job in flight that long is reported ([`Stall`]) with the batch
//! it belongs to, and the channels go on being served. A job is in flight from the moment its
//! worker takes it until its submission completes ([`Queue::in_flight`](super::Queue::in_flight)):
//! the worker stopped inside it, such as a driver call that does not return or a collective whose
//! peer never arrives, or a batch whose step the worker launched and whose completion its runner's
//! lander waits for never arrives, while the worker performs other jobs or none. A stall fails the
//! epoch: the rank's group is replaced, and an update on trial is rolled back.
//!
//! A context an illegal memory access or a device-side assert left unusable is not the
//! watchdog's: the worker of that device finds the sticky error at its own wait and states it as
//! its device's fault ([`Worker::on_fault`](super::Worker::on_fault)), which fails the epoch at
//! once.
//!
//! The watchdog itself calls no driver function and reads no worker: it is given what each worker
//! has in flight ([`Worker::in_flight`](super::Worker::in_flight)), one entry per rank of the
//! process, and decides when the control thread looks and which job it reports.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::batch::BatchId;
use crate::error::{Error, Result};

/// A job in flight on the rank for at least the rank's stall bound, as the
/// rank's control thread observes it: the worker took the job and its
/// completion has not arrived.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Stall {
    /// The batch the job belongs to: the one whose forward, input
    /// admission or output wait it is. `None` for a job of no batch, such
    /// as a lifecycle command's work.
    pub batch_id: Option<u64>,
    /// How long the job has run, in milliseconds.
    pub running_ms: u64,
}

/// The stall bound and the once-per-job report.
#[derive(Debug)]
pub(crate) struct Watchdog {
    /// `worker_config.watchdog_timeout` (`None` disables stall detection cleanly).
    stall_bound: Option<Duration>,
    /// The jobs already reported, by rank, with the instant they were taken: a job is reported
    /// once, and a later job of the same rank is another report.
    reported: BTreeMap<usize, Instant>,
}

impl Watchdog {
    /// A watchdog that reports a job in flight for `watchdog_timeout` (`None` disables stall
    /// reporting).
    ///
    /// # Errors
    ///
    /// When `Some(Duration::ZERO)` is passed, which would report every job as it starts.
    pub(crate) fn new(watchdog_timeout: Option<Duration>) -> Result<Self> {
        if watchdog_timeout.is_some_and(|bound| bound.is_zero()) {
            return Err(Error::Invalid(
                "the watchdog timeout must be positive".into(),
            ));
        }

        Ok(Self {
            stall_bound: watchdog_timeout,
            reported: BTreeMap::new(),
        })
    }

    /// Reports a job in flight for `watchdog_timeout` from now on: a job already reported stays
    /// reported, and one in flight past the new bound is reported at the next look. `None`
    /// disables stall reporting.
    ///
    /// # Errors
    ///
    /// When `Some(Duration::ZERO)` is passed, with the bound unchanged.
    pub(crate) fn set_bound(&mut self, watchdog_timeout: Option<Duration>) -> Result<()> {
        if watchdog_timeout.is_some_and(|bound| bound.is_zero()) {
            return Err(Error::Invalid(
                "the watchdog timeout must be positive".into(),
            ));
        }
        self.stall_bound = watchdog_timeout;
        Ok(())
    }

    /// The instant the control thread must look again: when the oldest unreported job in flight
    /// reaches the stall bound. `None` when stall detection is disabled or while no unreported job
    /// is in flight, preventing a 0 ms busy-spin after a stall has already been reported.
    ///
    /// `in_flight` holds, per rank of the process, when its worker took the job in flight and
    /// the job's batch.
    pub(crate) fn deadline(
        &self,
        in_flight: &[Option<(Instant, Option<BatchId>)>],
    ) -> Option<Instant> {
        let stall_bound = self.stall_bound?;
        let oldest = in_flight
            .iter()
            .enumerate()
            .filter_map(|(rank, job)| {
                let (since, _) = (*job)?;
                (self.reported.get(&rank) != Some(&since)).then_some(since)
            })
            .min()?;
        Some(oldest + stall_bound)
    }

    /// The jobs in flight past the stall bound at `now` that were not reported yet, each as its
    /// rank and the stall the control thread sends for it. Automatically prunes settled reports.
    pub(crate) fn stalls(
        &mut self,
        now: Instant,
        in_flight: &[Option<(Instant, Option<BatchId>)>],
    ) -> Vec<(usize, Stall)> {
        self.settled(in_flight);
        let Some(stall_bound) = self.stall_bound else {
            return Vec::new();
        };
        let mut stalls = Vec::new();

        for (rank, job) in in_flight.iter().enumerate() {
            let Some((since, batch)) = *job else {
                continue;
            };
            let elapsed = now.saturating_duration_since(since);
            if elapsed < stall_bound || self.reported.get(&rank) == Some(&since) {
                continue;
            }

            self.reported.insert(rank, since);
            stalls.push((
                rank,
                Stall {
                    batch_id: batch.map(|batch| batch.0),
                    running_ms: u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX),
                },
            ));
        }
        stalls
    }

    /// Forgets the reports of the jobs that ended, so the reports do not grow
    /// with every job a long-serving process performs.
    pub(crate) fn settled(&mut self, in_flight: &[Option<(Instant, Option<BatchId>)>]) {
        self.reported.retain(|rank, since| {
            in_flight
                .get(*rank)
                .is_some_and(|job| job.is_some_and(|(taken, _)| taken == *since))
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn watchdog() -> Watchdog {
        Watchdog::new(Some(Duration::from_secs(15))).expect("a positive watchdog timeout")
    }

    /// A job of batch `batch` taken at `since`.
    fn job(batch: u64, since: Instant) -> Option<(Instant, Option<BatchId>)> {
        Some((since, Some(BatchId(batch))))
    }

    #[test]
    fn a_zero_watchdog_timeout_is_refused_and_none_disables_watchdog() {
        assert!(Watchdog::new(Some(Duration::ZERO)).is_err());
        assert!(Watchdog::new(Some(Duration::from_nanos(1))).is_ok());

        let mut disabled = Watchdog::new(None).expect("None disables stall detection");
        let now = Instant::now();
        let in_flight = [job(1, now - Duration::from_secs(600))];
        assert_eq!(disabled.deadline(&in_flight), None);
        assert!(disabled.stalls(now, &in_flight).is_empty());
    }

    #[test]
    fn a_job_under_the_bound_is_not_reported() {
        let mut watchdog = watchdog();
        let now = Instant::now();

        let in_flight = [job(7, now - Duration::from_secs(14))];
        assert!(watchdog.stalls(now, &in_flight).is_empty());
    }

    #[test]
    fn a_job_past_the_bound_is_reported_once_with_its_rank_and_batch() {
        let mut watchdog = watchdog();
        let now = Instant::now();

        // Rank 1 is between two jobs; rank 2 has been inside one for sixteen seconds.
        let in_flight = [
            job(3, now - Duration::from_secs(2)),
            None,
            job(7, now - Duration::from_secs(16)),
        ];
        let stalls = watchdog.stalls(now, &in_flight);

        assert_eq!(stalls.len(), 1);
        assert_eq!(stalls[0].0, 2);
        assert_eq!(stalls[0].1.batch_id, Some(7));
        assert_eq!(stalls[0].1.running_ms, 16_000);
        assert!(watchdog.stalls(now, &in_flight).is_empty());
    }

    #[test]
    fn a_job_of_no_batch_is_reported_without_one() {
        let mut watchdog = watchdog();
        let now = Instant::now();

        let stalls = watchdog.stalls(now, &[Some((now - Duration::from_secs(20), None))]);
        assert_eq!(stalls.len(), 1);
        assert_eq!(stalls[0].1.batch_id, None);
    }

    #[test]
    fn a_later_job_of_a_reported_rank_is_reported_again() {
        let mut watchdog = watchdog();
        let now = Instant::now();

        let first = [job(1, now - Duration::from_secs(16))];
        assert_eq!(watchdog.stalls(now, &first).len(), 1);

        // A job taken at another instant is another job, and its stall another report.
        let later = [job(2, now - Duration::from_secs(15))];
        assert_eq!(watchdog.stalls(now, &later).len(), 1);
    }

    #[test]
    fn the_deadline_is_the_bound_of_the_job_in_flight_longest() {
        let watchdog = watchdog();
        let now = Instant::now();

        // Rank 2 took its job 400 ms before rank 0 did: its bound is reached first.
        let in_flight = [job(1, now), None, job(2, now - Duration::from_millis(400))];
        assert_eq!(
            watchdog.deadline(&in_flight),
            Some(now + Duration::from_millis(14_600))
        );
    }

    #[test]
    fn nothing_is_in_flight_so_there_is_no_deadline() {
        assert_eq!(watchdog().deadline(&[None, None]), None);
        assert_eq!(watchdog().deadline(&[]), None);
    }

    #[test]
    fn settling_drops_the_reports_of_jobs_that_ended() {
        let mut watchdog = watchdog();
        let now = Instant::now();
        let in_flight = [job(1, now - Duration::from_secs(16))];

        assert_eq!(watchdog.stalls(now, &in_flight).len(), 1);

        // While the job is in flight its report is kept, and it is not reported again.
        watchdog.settled(&in_flight);
        assert!(watchdog.stalls(now, &in_flight).is_empty());

        watchdog.settled(&[None]);
        assert_eq!(watchdog.stalls(now, &in_flight).len(), 1);
    }

    #[test]
    fn reported_stall_does_not_keep_deadline_in_the_past_and_stalls_auto_prunes_settled() {
        let mut watchdog = watchdog();
        let now = Instant::now();
        let stalled_since = now - Duration::from_secs(16);
        let active_since = now - Duration::from_secs(2);
        let in_flight = [job(1, stalled_since), job(2, active_since)];

        // Before reporting, the stalled rank dominates the deadline.
        assert_eq!(
            watchdog.deadline(&in_flight),
            Some(stalled_since + Duration::from_secs(15))
        );

        // Once rank 0 is reported, deadline skips it so the control loop does not busy-spin at
        // 0 ms; it advances to rank 1's future bound, or None when no unreported jobs remain.
        assert_eq!(watchdog.stalls(now, &in_flight).len(), 1);
        assert_eq!(
            watchdog.deadline(&in_flight),
            Some(active_since + Duration::from_secs(15))
        );
        assert_eq!(watchdog.deadline(&[job(1, stalled_since), None]), None);

        // Calling `stalls` after rank 0 finishes auto-prunes its report without a manual `settled`.
        assert!(
            watchdog
                .stalls(now, &[None, job(2, active_since)])
                .is_empty()
        );
        assert_eq!(watchdog.stalls(now, &[job(1, stalled_since)]).len(), 1);
    }
}
