//! An update as its `log` events of source `update` report it: its stage, its form, what its
//! trial read and why it did not stand, and the update options it reports with it.

pub use hlse_core::updater::{ChangeForm, Stage};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::process::FaultKind;

/// The engines an epoch update moves service between.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineCounts {
    /// The serving epoch's engines.
    pub serving: usize,
    /// The target epoch's engines.
    pub target: usize,
}

/// What an epoch update reports beyond what every update does.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpochSwitchReport {
    /// The engine build the target epoch runs.
    pub build: String,
    pub engines: EngineCounts,
    /// Whether the serving epoch's layout differs, so its device memory moves to the target's.
    pub shrink: bool,
}

/// An update as the operator reads it: the fields of its `log` events of source `update`, one
/// for each phase it enters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UpdateReport {
    pub change: ChangeForm,
    /// The update's number: the revision of the change that started it.
    pub update: u64,
    pub phase: Stage,
    /// The epoch the update's side executes in.
    pub epoch: u64,
    /// Whether the update is rolling back or rolled back.
    pub rollback: bool,
    /// How long the switch took, once it ended, in milliseconds. A `u64`: the report crosses the
    /// hot restart's handoff in MessagePack, which has no 128-bit integers.
    pub switch_ms: Option<u64>,
    /// How long the update has been on trial.
    pub trial_s: Option<f64>,
    /// The seconds left before the deadline rolls the update back.
    pub deadline_s: Option<f64>,
    /// Why the update did not stand, when it did not.
    pub failure: Option<Failure>,
    /// What of the generation the engines' shadow sandboxes could not verify, each with the
    /// reason (an engine whose ranks lie on several hosts runs no sandbox).
    pub uncompared: Vec<String>,
    /// Why the storage claim that ended the update failed: the storage it released stays
    /// retained until the deployment's next claim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub claim_failed: Option<String>,
    /// The generation the update's engines execute.
    pub generation: Option<u64>,
    /// The replicas the update left serving nothing, each naming its engine's launch generation
    /// (or, for a recovery, the replica) and why: an engine that could not be returned to
    /// serving in either form, or a recovery's start that failed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unserved: Vec<String>,
    /// The replicas a rollback left serving the update's target epoch, each naming the launch
    /// generation of its previous engine, which did not start again, why, and the target engines
    /// that serve it: they keep serving the replica rather than leave it serving nothing.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub on_target: Vec<String>,
    /// The storage the update left held because the end of the engines that used it was not
    /// proven, each naming its epoch and why.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub storage_kept: Vec<String>,
    /// The hosts that did not publish the epoch the update committed, each with why.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub publish_failed: Vec<String>,
    /// What an epoch update reports beyond this.
    #[serde(flatten)]
    pub epoch_form: Option<EpochSwitchReport>,
    /// What the trial read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trial: Option<TrialReport>,
    /// The serving epoch's steps against their baseline while the target prepares.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transfers: Option<StepTime>,
    /// How many times the update's engines opened a model to prepare its generation, their
    /// shadow sandboxes' opens included, as their `Prepared` reports state them: none for a
    /// generation of the serving modules with other kernel sources.
    #[serde(default)]
    pub opens: u64,
    /// The rows (real requests of the widest real batch) the engines' shadow
    /// sandboxes calibrated the bounds they admitted the update's generation or epoch target
    /// under on, the fewest any engine states (`crate::replay::calibration_statement`); absent
    /// when no engine calibrated a bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration_rows: Option<u64>,
    /// The rows the batch of the engine that states [`Self::calibration_rows`] replayed once its
    /// real rows were placed to the width the calibration is designed for, each real row counted
    /// once per position it was placed at (`crate::replay::calibration_statement`); present
    /// exactly when `calibration_rows` is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration_placements: Option<u64>,
}

impl UpdateReport {
    /// The sample the engines' shadow sandboxes calibrated the update's bounds on,
    /// `(rows, placements)` ([`calibration_sample`]); `None` when no engine calibrated a bound.
    pub fn calibration(&self) -> Option<(u64, u64)> {
        calibration_sample(self.calibration_rows, self.calibration_placements)
    }
}

/// The calibration sample, `(rows, placements)`, that a statement of `calibration_rows` and
/// `calibration_placements` names: an engine's `Prepared` or `Parked` report, an
/// [`UpdateReport`], a revision's record. `None` when it states no rows. A statement of rows
/// without placements comes from a build that replayed each real row of its batch once, so its
/// placements are its rows.
pub fn calibration_sample(rows: Option<u64>, placements: Option<u64>) -> Option<(u64, u64)> {
    rows.map(|rows| (rows, placements.unwrap_or(rows)))
}

/// Average step time and throughput of one epoch over a span.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Rates {
    /// Microseconds per batch.
    pub step_us: f64,
    /// Tokens per second the forwards computed over the span the reports cover; `None` when
    /// every report of the span is its scheduler's first, whose span is unknown.
    pub tokens_per_second: Option<f64>,
}

/// What a trial read, as the update's report states it: the readings the base publishes as the
/// deployment's series for the controller that judges the trial (`hlse::controller::TRIAL_*`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrialReport {
    /// How long the trial has run.
    pub seconds: f64,
    /// The requests that ended on trial, and those of them that failed.
    pub requests_ended: u64,
    pub requests_failed: u64,
    /// Each replica's baseline and its rates at the latest reading.
    pub replicas: Vec<ReplicaReading>,
}

/// One replica's side of a trial's reading.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ReplicaReading {
    /// The epoch the update serves the replica from.
    pub epoch: u64,
    /// What serving reported before the switch.
    pub baseline: Option<Rates>,
    /// The replica's rates over the trial up to the latest reading.
    pub rates: Option<Rates>,
}

/// The throttles one preparation sent, which its change reports.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Throttles {
    pub halvings: u32,
    pub restorations: u32,
}

/// The serving epoch's steps against their baseline while a successor
/// prepares, as the daemon's control last read them, which the update's report states of the
/// change in progress.
#[derive(Debug, Default, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StepTime {
    /// The largest ratio of a scheduler's step time to its baseline of the
    /// same batch size among the reports of the latest decision that had a
    /// baseline; `None` before any had.
    pub ratio: Option<f64>,
    /// The slowdown tolerated (`update_config.transfer_slowdown`): a step
    /// may take `1 + slowdown` times its baseline.
    pub slowdown: f64,
    /// Whether the transfers' link budgets stand halved.
    pub halved: bool,
    #[serde(flatten)]
    pub throttled: Throttles,
}

/// A configuration a rollback marked unavailable, and why: a target that was
/// rolled back is not tried again until it is applied with `force`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Unavailable {
    /// The digest of what the configuration moves the deployment to: its
    /// build configuration and its module set, revisions included. A revision
    /// installed later is another target.
    pub digest: String,
    /// The epoch that executed it and was rolled back.
    pub epoch: u64,
    pub reason: String,
    /// Seconds since the Unix epoch.
    pub at: f64,
}

/// What made an engine fail or an update not stand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailureKind {
    /// A fault an engine reported, of the kind it stated.
    Fault(FaultKind),
    /// A job of a batch ran past the engine's watchdog.
    Stalled,
    /// A request's logits were not finite.
    NonFiniteLogits,
    /// A schedule faulted and its engine went back to the previous one.
    ScheduleRolledBack,
    /// A main process exited, as its daemon observed it.
    ProcessExit,
    /// The update could not prepare: a serving engine its modules, or a target engine its start.
    PrepareFailed,
    /// An engine rolled the update back by itself.
    RolledBack,
    /// A target process could not be spawned.
    SpawnFailed,
    /// A target's storage could not be claimed.
    ClaimFailed,
    /// An engine runs another build than its epoch's.
    BuildMismatch,
    /// A switched engine executes modules other than the update prepared.
    StaleModules,
    /// The trial was not committed by its deadline.
    Deadline,
    /// The submitter's or the operator's decision.
    Decision,
}

impl FailureKind {
    /// Every kind, each of which has a name of its own: what reading a kind by its name
    /// searches.
    const ALL: [Self; 25] = [
        Self::Fault(FaultKind::Device),
        Self::Fault(FaultKind::Weights),
        Self::Fault(FaultKind::ProcessExit),
        Self::Fault(FaultKind::Scheduler),
        Self::Fault(FaultKind::Operations),
        Self::Fault(FaultKind::Work),
        Self::Fault(FaultKind::Start),
        Self::Fault(FaultKind::Promote),
        Self::Fault(FaultKind::Commit),
        Self::Fault(FaultKind::Rollback),
        Self::Fault(FaultKind::Drain),
        Self::Fault(FaultKind::Release),
        Self::Fault(FaultKind::Unspecified),
        Self::Stalled,
        Self::NonFiniteLogits,
        Self::ScheduleRolledBack,
        Self::ProcessExit,
        Self::PrepareFailed,
        Self::RolledBack,
        Self::SpawnFailed,
        Self::ClaimFailed,
        Self::BuildMismatch,
        Self::StaleModules,
        Self::Deadline,
        Self::Decision,
    ];

    /// The stable short name the update's `log` events state: one per kind, so a
    /// reader reads back the kind the daemon stated. An engine's own report of a process's
    /// exit is `process_exit_fault`, its daemon's observation of one `process_exit`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Fault(fault) => match fault {
                FaultKind::Device => "device_fault",
                FaultKind::Weights => "weights_fault",
                FaultKind::ProcessExit => "process_exit_fault",
                FaultKind::Scheduler => "scheduler_fault",
                FaultKind::Operations => "operations_fault",
                FaultKind::Work => "work_fault",
                FaultKind::Start => "start_fault",
                FaultKind::Promote => "promote_fault",
                FaultKind::Commit => "commit_fault",
                FaultKind::Rollback => "rollback_fault",
                FaultKind::Drain => "drain_fault",
                FaultKind::Release => "release_fault",
                FaultKind::Unspecified => "fault",
            },
            Self::Stalled => "stalled",
            Self::NonFiniteLogits => "non_finite_logits",
            Self::ScheduleRolledBack => "schedule_rolled_back",
            Self::ProcessExit => "process_exit",
            Self::PrepareFailed => "prepare_failed",
            Self::RolledBack => "rolled_back",
            Self::SpawnFailed => "spawn_failed",
            Self::ClaimFailed => "claim_failed",
            Self::BuildMismatch => "build_mismatch",
            Self::StaleModules => "stale_modules",
            Self::Deadline => "deadline",
            Self::Decision => "decision",
        }
    }

    /// The kind named `name` ([`FailureKind::name`]).
    pub fn named(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.name() == name)
    }

    /// Whether the failure leaves the failed process's failure domain unusable, so a standby of
    /// it is promoted in its place: a device whose context holds a sticky error, a process of the
    /// engine that exited, or a job that stalled. The other failures fail the operation or the
    /// update they were observed in, and the processes go on.
    pub fn replaces_domain(self) -> bool {
        matches!(
            self,
            Self::Fault(FaultKind::Device | FaultKind::ProcessExit)
                | Self::ProcessExit
                | Self::Stalled
        )
    }
}

impl std::fmt::Display for FailureKind {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.name())
    }
}

impl Serialize for FailureKind {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.name())
    }
}

impl<'de> Deserialize<'de> for FailureKind {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let name = String::deserialize(deserializer)?;
        Self::named(&name)
            .ok_or_else(|| serde::de::Error::custom(format!("no failure kind is named `{name}`")))
    }
}

/// Why an engine failed or an update did not stand: a fault an engine observed, a stalled job,
/// non-finite logits, a scheduling policy the engine had to roll back, a failed step of the
/// update, the deadline, or a decision of the operator or of a controller (a trial's threshold).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Failure {
    /// What failed.
    pub kind: FailureKind,
    /// The account given with it, for the daemon's record.
    pub reason: String,
    /// The ordinal of the device the failure happened on, on the host of the process that
    /// reported it, when it names one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device: Option<u32>,
}

impl Failure {
    /// A failure of `kind` for `reason`, naming no device.
    pub fn new(kind: FailureKind, reason: String) -> Self {
        Self {
            kind,
            reason,
            device: None,
        }
    }

    /// Converts a structured engine [`crate::process::Fault`] into an admin [`Failure`],
    /// preserving its kind, reason, and device ordinal.
    pub fn of_fault(fault: &crate::process::Fault) -> Self {
        Self {
            kind: FailureKind::Fault(fault.kind()),
            reason: fault.reason.clone(),
            device: fault.device,
        }
    }

    /// The failure an engine's report states, or `None` for a report that
    /// states none: an acknowledgement, a lifecycle state, an ask for room or
    /// of a package's outbound connection, or a failed preparation, which drops
    /// the new generation and leaves the serving one alone.
    pub fn of_report(report: &crate::process::Report) -> Option<Self> {
        use crate::process::report::Kind;
        let kind = report.kind.as_ref()?;
        match kind {
            Kind::Fault(fault) => Some(Self::of_fault(fault)),
            Kind::Stalled(stalled) => Some(Self::new(
                FailureKind::Stalled,
                format!(
                    "the {} job of batch {} ran {} ms",
                    stalled.job, stalled.batch, stalled.elapsed_ms
                ),
            )),
            Kind::NonFiniteLogits(logits) => Some(Self::new(
                FailureKind::NonFiniteLogits,
                format!("non-finite logits for request {}", logits.request),
            )),
            Kind::ScheduleRolledBack(schedule) => Some(Self::new(
                FailureKind::ScheduleRolledBack,
                format!(
                    "the schedule of scheduler {} faulted: {}",
                    schedule.scheduler, schedule.reason
                ),
            )),
            Kind::Parked(_)
            | Kind::Serving(_)
            | Kind::Prepared(_)
            | Kind::Switched(_)
            | Kind::Warming(_)
            | Kind::Committed(_)
            | Kind::RolledBack(_)
            | Kind::Drained(_)
            | Kind::Shrunk(_)
            | Kind::Dial(_)
            | Kind::Send(_)
            | Kind::Receive(_)
            | Kind::Hangup(_)
            | Kind::Listen(_)
            | Kind::Accept(_)
            | Kind::Unlisten(_)
            | Kind::PrepareFailed(_) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every failure kind has a name of its own, which a reader reads back as that kind.
    #[test]
    fn every_failure_kind_reads_back_by_its_name() {
        let mut names = std::collections::BTreeSet::new();
        for kind in FailureKind::ALL {
            let encoded = serde_json::to_value(kind).unwrap();
            assert_eq!(
                serde_json::from_value::<FailureKind>(encoded).unwrap(),
                kind
            );
            names.insert(kind.name());
        }
        assert_eq!(names.len(), FailureKind::ALL.len());
        assert!(serde_json::from_value::<FailureKind>("no_such_kind".into()).is_err());
    }

    /// The reports that fail an update become its failure, with the kind
    /// the engine named; the acknowledgements do not.
    #[test]
    fn the_engines_reports_become_the_updates_failure() {
        use crate::process::report::Kind;

        let fault = crate::process::Report {
            kind: Some(Kind::Fault(crate::process::Fault {
                kind: crate::process::FaultKind::Device.into(),
                reason: "an illegal memory access was encountered".to_owned(),
                device: Some(2),
            })),
        };
        assert_eq!(
            Failure::of_report(&fault),
            Some(Failure {
                kind: FailureKind::Fault(crate::process::FaultKind::Device),
                reason: "an illegal memory access was encountered".to_owned(),
                device: Some(2),
            })
        );

        let stalled = crate::process::Report {
            kind: Some(Kind::Stalled(crate::process::Stalled {
                generation: 4,
                batch: "batch-9".to_owned(),
                job: "copy".to_owned(),
                elapsed_ms: 400,
            })),
        };
        assert_eq!(
            Failure::of_report(&stalled).map(|failure| failure.kind),
            Some(FailureKind::Stalled)
        );

        // The schedule's fault names the scheduler and the fault.
        let rolled_back = crate::process::Report {
            kind: Some(Kind::ScheduleRolledBack(
                crate::process::ScheduleRolledBack {
                    scheduler: 2,
                    reason: "the fuel budget is exhausted".to_owned(),
                },
            )),
        };
        let failure =
            Failure::of_report(&rolled_back).expect("a schedule's rollback fails the update");
        assert_eq!(failure.kind, FailureKind::ScheduleRolledBack);
        assert!(failure.reason.contains("scheduler 2"), "{}", failure.reason);
        assert!(
            failure.reason.contains("the fuel budget is exhausted"),
            "{}",
            failure.reason
        );
        for acknowledged in [
            crate::process::Report {
                kind: Some(Kind::Prepared(crate::process::Prepared {
                    generation: 4,
                    ..Default::default()
                })),
            },
            crate::process::Report {
                kind: Some(Kind::Switched(crate::process::Switched {
                    generation: 4,
                    ..Default::default()
                })),
            },
            crate::process::Report {
                kind: Some(Kind::Committed(crate::process::Committed::default())),
            },
            crate::process::Report {
                kind: Some(Kind::RolledBack(crate::process::RolledBack::default())),
            },
            // A failed preparation drops the new generation and leaves the
            // serving one alone: the update is abandoned by its own report.
            crate::process::Report {
                kind: Some(Kind::PrepareFailed(crate::process::PrepareFailed {
                    reason: "the package has no module for this descriptor".to_owned(),
                    ..Default::default()
                })),
            },
        ] {
            assert_eq!(Failure::of_report(&acknowledged), None);
        }
    }

    /// Core `Stage` preserves exact snake_case wire JSON and `Display` strings on `UpdateReport`.
    #[test]
    fn stage_preserves_snake_case_wire_encoding() {
        for (stage, wire) in [
            (Stage::Preparing, "preparing"),
            (Stage::Switching, "switching"),
            (Stage::Trial, "trial"),
            (Stage::Committed, "committed"),
            (Stage::RolledBack, "rolled_back"),
            (Stage::Abandoned, "abandoned"),
        ] {
            assert_eq!(stage.to_string(), wire);
            assert_eq!(serde_json::to_value(stage).unwrap(), wire);
            assert_eq!(
                serde_json::from_value::<Stage>(serde_json::Value::String(wire.to_owned()))
                    .unwrap(),
                stage
            );
        }
    }
}
