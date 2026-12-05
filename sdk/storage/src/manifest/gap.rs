//! Three-column migration timing report (`predicted`, `measured`, `bound`) ordered by gap.
//!
//! Every migration reports three headline figures — the planner's predicted copy duration
//! (`Manifest::predicted`), the actual measured duration, and the LP lower bound over measured
//! links, ends and pools (`Manifest::bound`) — followed by an additive breakdown of
//! `measured - bound` sorted from largest gap to smallest. The host's hardware plugin validation
//! state (`Platform::validated`) is always carried alongside so unmeasured vendor-specification
//! platforms (such as GB300) are disclosed in every report.

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use super::Planning;
use crate::transfer::Platform;

/// Measured stage timings of one host migration, in seconds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct MigrationTiming {
    pub planning: Planning,
    pub parts_seconds: f64,
    pub spans_seconds: f64,
    pub retain_seconds: f64,
    pub derive_seconds: f64,
    pub conversion_seconds: f64,
    pub release_seconds: f64,
}

impl MigrationTiming {
    /// Total measured migration wall time across all recorded stages, in seconds.
    pub fn total_seconds(&self) -> f64 {
        self.planning.seconds
            + self.parts_seconds
            + self.spans_seconds
            + self.retain_seconds
            + self.derive_seconds
            + self.conversion_seconds
            + self.release_seconds
    }
}

/// One additive component in a [`GapReport`], comparing predicted time, measured time, and LP
/// lower bound.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GapRow {
    pub component: String,
    pub predicted_seconds: f64,
    pub measured_seconds: f64,
    pub bound_seconds: f64,
    /// Contribution to `measured_seconds - bound_seconds`.
    pub gap_seconds: f64,
}

/// Three-column migration report (`predicted`, `measured`, `bound`) with an additive gap breakdown
/// ordered largest gap first.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GapReport {
    /// Host hardware platform and whether its model was validated against live measurements.
    pub platform: Option<Platform>,
    pub copied_bytes: u64,
    pub predicted_seconds: f64,
    pub measured_seconds: f64,
    pub bound_seconds: f64,
    /// Additive components whose `gap_seconds` sum to `measured_seconds - bound_seconds`, ordered
    /// descending by `gap_seconds`.
    pub rows: Vec<GapRow>,
}

impl GapReport {
    /// Builds a three-column gap report from a manifest's `(predicted, bound)` and the host's
    /// measured stage timings.
    ///
    /// The breakdown splits `measured - bound` additively across:
    /// - `copy_plan_above_bound` (`predicted - bound`: task fixed cost, whole-row rounding, and
    ///   permutation rounds above the LP optimum);
    /// - `copy_runtime_overhead` (`derive_seconds - predicted`: Storage Server allocation, round
    ///   barrier waits, submission/mapping overhead, and link contention beyond `predicted`);
    /// - every planning sub-stage (`planning.*`), conversion run preparation (`parts`), span
    ///   binding (`spans`), source retention (`retain_sources`), bounded-staging conversions
    ///   (`conversions`), and source release (`release_sources`).
    pub fn from_migration(
        platform: Option<Platform>,
        copied_bytes: u64,
        predicted_seconds: f64,
        bound_seconds: f64,
        timing: MigrationTiming,
    ) -> Self {
        let mut rows = Vec::new();

        // Decompose the copy execution stage into plan-above-bound + runtime-above-predicted so
        // the predicted, measured, bound, and gap columns each sum exactly to the totals.
        if copied_bytes > 0
            || predicted_seconds > 0.0
            || bound_seconds > 0.0
            || timing.derive_seconds > 0.0
        {
            rows.push(GapRow {
                component: "copy_plan_above_bound".to_owned(),
                predicted_seconds,
                measured_seconds: predicted_seconds,
                bound_seconds,
                gap_seconds: predicted_seconds - bound_seconds,
            });
            let runtime_overhead = timing.derive_seconds - predicted_seconds;
            rows.push(GapRow {
                component: "copy_runtime_overhead".to_owned(),
                predicted_seconds: 0.0,
                measured_seconds: runtime_overhead,
                bound_seconds: 0.0,
                gap_seconds: runtime_overhead,
            });
        }

        let mut push_overhead = |name: &str, measured: f64| {
            if measured.abs() > 0.0 {
                rows.push(GapRow {
                    component: name.to_owned(),
                    predicted_seconds: 0.0,
                    measured_seconds: measured,
                    bound_seconds: 0.0,
                    gap_seconds: measured,
                });
            }
        };

        let p = timing.planning;
        let accounted_planning = p.assignment_seconds
            + p.regions_seconds
            + p.sources_seconds
            + p.rounds_seconds
            + p.copies_seconds
            + p.digest_seconds;
        push_overhead("planning.assignment", p.assignment_seconds);
        push_overhead("planning.regions", p.regions_seconds);
        push_overhead("planning.sources", p.sources_seconds);
        push_overhead("planning.rounds", p.rounds_seconds);
        push_overhead("planning.copies", p.copies_seconds);
        push_overhead("planning.digest", p.digest_seconds);
        let planning_residual = p.seconds - accounted_planning;
        if planning_residual.abs() > 1e-9 {
            push_overhead("planning.other", planning_residual);
        }

        push_overhead("parts", timing.parts_seconds);
        push_overhead("spans", timing.spans_seconds);
        push_overhead("retain_sources", timing.retain_seconds);
        push_overhead("conversions", timing.conversion_seconds);
        push_overhead("release_sources", timing.release_seconds);

        // Sort strictly descending by gap (biggest gap first), breaking ties deterministically.
        rows.sort_by(|a, b| {
            b.gap_seconds
                .total_cmp(&a.gap_seconds)
                .then_with(|| a.component.cmp(&b.component))
        });

        Self {
            platform,
            copied_bytes,
            predicted_seconds,
            measured_seconds: timing.total_seconds(),
            bound_seconds,
            rows,
        }
    }

    /// Total measured time minus LP lower bound, in seconds.
    pub fn total_gap_seconds(&self) -> f64 {
        self.measured_seconds - self.bound_seconds
    }

    /// Renders the three-column comparison table (`predicted`, `measured`, `bound`, `gap`) in
    /// milliseconds, ordered largest gap first, including hardware platform validation status.
    pub fn format_table(&self) -> String {
        let mut out = String::new();
        let platform_note = match &self.platform {
            Some(platform) if platform.validated => format!("{} (validated)", platform.name),
            Some(platform) => {
                format!("{} (UNVALIDATED vendor specification)", platform.name)
            }
            None => "generic (no hardware plugin)".to_owned(),
        };
        let _ = writeln!(
            out,
            "platform={platform_note} copied_bytes={}",
            self.copied_bytes
        );
        let _ = writeln!(
            out,
            "{:<24} {:>12} {:>12} {:>12} {:>12}",
            "component", "predicted_ms", "measured_ms", "bound_ms", "gap_ms"
        );
        let _ = writeln!(
            out,
            "{:<24} {:>12.3} {:>12.3} {:>12.3} {:>12.3}",
            "TOTAL",
            self.predicted_seconds * 1e3,
            self.measured_seconds * 1e3,
            self.bound_seconds * 1e3,
            self.total_gap_seconds() * 1e3
        );
        for row in &self.rows {
            let _ = writeln!(
                out,
                "{:<24} {:>12.3} {:>12.3} {:>12.3} {:>12.3}",
                row.component,
                row.predicted_seconds * 1e3,
                row.measured_seconds * 1e3,
                row.bound_seconds * 1e3,
                row.gap_seconds * 1e3
            );
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gap_report_orders_components_largest_gap_first_and_sums_exactly() {
        let timing = MigrationTiming {
            planning: Planning {
                assignment_seconds: 0.021,
                regions_seconds: 0.041,
                sources_seconds: 0.023,
                rounds_seconds: 0.001,
                copies_seconds: 0.006,
                digest_seconds: 0.015,
                seconds: 0.107,
            },
            parts_seconds: 0.450,
            spans_seconds: 0.012,
            retain_seconds: 0.008,
            derive_seconds: 0.730,
            conversion_seconds: 0.320,
            release_seconds: 0.004,
        };
        let report = GapReport::from_migration(
            Some(Platform {
                name: "GB300".to_owned(),
                validated: false,
            }),
            20_000_000_000,
            0.030,
            0.024,
            timing,
        );

        // Biggest gap first: copy_runtime_overhead (0.700 s) > parts (0.450 s) > conversions (0.320 s).
        assert_eq!(report.rows[0].component, "copy_runtime_overhead");
        assert_eq!(report.rows[1].component, "parts");
        assert_eq!(report.rows[2].component, "conversions");
        for pair in report.rows.windows(2) {
            assert!(pair[0].gap_seconds >= pair[1].gap_seconds);
        }

        let gap_sum: f64 = report.rows.iter().map(|row| row.gap_seconds).sum();
        let pred_sum: f64 = report.rows.iter().map(|row| row.predicted_seconds).sum();
        let meas_sum: f64 = report.rows.iter().map(|row| row.measured_seconds).sum();
        let bound_sum: f64 = report.rows.iter().map(|row| row.bound_seconds).sum();
        assert!((gap_sum - report.total_gap_seconds()).abs() < 1e-12);
        assert!((pred_sum - report.predicted_seconds).abs() < 1e-12);
        assert!((meas_sum - report.measured_seconds).abs() < 1e-12);
        assert!((bound_sum - report.bound_seconds).abs() < 1e-12);

        let table = report.format_table();
        assert!(table.contains("GB300 (UNVALIDATED vendor specification)"));
        assert!(table.contains("predicted_ms"));
        assert!(table.contains("measured_ms"));
        assert!(table.contains("bound_ms"));
        assert!(table.contains("TOTAL"));
    }
}
