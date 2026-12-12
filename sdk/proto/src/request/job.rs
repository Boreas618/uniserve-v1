//! What a job's record keeps of its request's progress reports.
//!
//! A media request's time is measured once, by the scheduler that computes it, and stated in
//! its progress reports ([`super::Event::MediaProgress`]). Every record of such a request, the
//! one a synchronous response is formatted from as the one the leader keeps of a background
//! request, sums the reports here, so both state the same durations.

use super::Elapsed;
use super::wire::JobRecord;

/// The stage under which a record's `stage_durations` count the time its request waited for
/// admission, beside the phases its engine reports.
const QUEUED: &str = "queued";

impl JobRecord {
    /// Records a progress report of the record's request: its `phase` and `completed_steps`,
    /// and the time the report accounts for, `elapsed`.
    ///
    /// `stage_durations` sums the seconds by stage, the waits for admission under
    /// [`QUEUED`], and `inference_time_s` sums the seconds spent in the phases, so the stages
    /// other than [`QUEUED`] tile the inference time. A report that states no time adds to
    /// neither: a record none of whose reports state time has no durations. A request that
    /// migrated computes its calls again from its first: its record's steps do not go back,
    /// and its durations count every engine's reports.
    pub fn progress(&mut self, phase: String, completed_steps: u32, elapsed: Option<Elapsed>) {
        if let Some(elapsed) = elapsed {
            *self.stage_durations.entry(QUEUED.to_owned()).or_default() += elapsed.queued_s;
            *self.stage_durations.entry(phase.clone()).or_default() += elapsed.phase_s;
            *self.inference_time_s.get_or_insert(0.0) += elapsed.phase_s;
        }

        self.phase = Some(phase);
        self.completed_steps = self.completed_steps.max(completed_steps);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A report of a call of `phase` that landed after `phase_s` seconds in the phase, which
    /// followed `queued_s` seconds waiting for admission.
    fn report(record: &mut JobRecord, phase: &str, completed_steps: u32, times: (f64, f64)) {
        let (queued_s, phase_s) = times;
        let elapsed = Elapsed { queued_s, phase_s };
        record.progress(phase.to_owned(), completed_steps, Some(elapsed));
    }

    /// The record's stage durations, by stage name.
    fn stages(record: &JobRecord) -> Vec<(&str, f64)> {
        let mut stages: Vec<_> = record
            .stage_durations
            .iter()
            .map(|(stage, seconds)| (stage.as_str(), *seconds))
            .collect();
        stages.sort_by(|left, right| left.0.cmp(right.0));
        stages
    }

    /// A record sums its request's reports by stage: the waits under `queued`, each phase's
    /// seconds under the phase, and the phases' seconds together as its inference time.
    #[test]
    fn a_record_sums_its_progress_reports_by_stage() {
        let mut record = JobRecord::default();
        assert_eq!(record.inference_time_s, None);
        assert!(record.stage_durations.is_empty());

        report(&mut record, "preparing", 0, (0.25, 1.5));
        report(&mut record, "denoising", 1, (0.0, 2.0));
        report(&mut record, "denoising", 2, (0.0, 2.5));
        report(&mut record, "decoding", 2, (0.0, 0.75));

        assert_eq!(
            stages(&record),
            [
                ("decoding", 0.75),
                ("denoising", 4.5),
                ("preparing", 1.5),
                ("queued", 0.25),
            ]
        );
        assert_eq!(record.inference_time_s, Some(6.75));
        assert_eq!(record.phase.as_deref(), Some("decoding"));
        assert_eq!(record.completed_steps, 2);
    }

    /// The reports of a request that migrated start over from its first call: the record's
    /// steps stay where they were, and its durations go on summing.
    #[test]
    fn a_migrated_request_s_reports_add_to_its_record() {
        let mut record = JobRecord::default();
        report(&mut record, "denoising", 5, (0.5, 3.0));
        report(&mut record, "preparing", 0, (0.25, 1.0));

        assert_eq!(record.completed_steps, 5);
        assert_eq!(
            stages(&record),
            [("denoising", 3.0), ("preparing", 1.0), ("queued", 0.75)]
        );
        assert_eq!(record.inference_time_s, Some(4.0));
    }

    /// Reports that state no time advance the record's phase and steps and leave it without
    /// durations.
    #[test]
    fn reports_that_state_no_time_leave_a_record_without_durations() {
        let mut record = JobRecord::default();
        record.progress("denoising".to_owned(), 3, None);

        assert_eq!(record.phase.as_deref(), Some("denoising"));
        assert_eq!(record.completed_steps, 3);
        assert_eq!(record.inference_time_s, None);
        assert!(record.stage_durations.is_empty());
    }
}
